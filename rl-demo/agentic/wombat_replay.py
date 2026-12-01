"""Replay verified episodes through a real wombatd to build wombat-format
SFT data.

The student must learn the exact text wombat shows a model: wombat's
system prompt (with the session's working directory), its 18 tool
schemas, its tool-result formats, all rendered by Ollama's chat template.
Rebuilding that by hand is error-prone, so each verified episode is
replayed through a live wombatd instead:

- ``serve`` runs a stand-in for the model: wombatd's model.base_url points
  here, and each /v1/chat/completions request is answered with the
  episode's next action (a tool call or the final answer), with the
  session's working directory substituted for {WS}. wombatd executes the
  actions with its own tools, so every observation is wombat's own. Each
  request is logged verbatim.
- ``run`` creates one wombatd session per episode (Full Access, a fresh
  workspace per session), waits for it, and checks the workspace with the
  quicksort verifier (exact numbers, recompile, held-out numbers).

build_wombat_dataset.py then renders the logged requests with Ollama's
render-only debug API to get the exact prompts. This stand-in is only for
data building; evaluation uses the real model (eval_wombat.py).

Episode file (JSONL), one per line:
    {"id": ..., "numbers": ..., "actions": [
        {"calls": [{"tool": "bash", "args": {...}}], "text": "", "trained": true},
        ..., {"calls": [], "text": "<final answer>", "trained": true}]}

Usage (from rl-demo/):

    uv run python agentic/wombat_replay.py serve --episodes E.jsonl --log L.jsonl
    uv run python agentic/wombat_replay.py run --episodes E.jsonl \\
        --targets http://127.0.0.1:18084=/tmp/wombat-eval/replay-root --output R.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tasks import final_answer_ok, qsort_prompt, verify_quicksort

WS_RE = re.compile(r"<working_directory>\n(.+?)\n")
_log_lock = threading.Lock()


def substitute(value, ws: str):
    if isinstance(value, str):
        return value.replace("{WS}", ws)
    if isinstance(value, dict):
        return {k: substitute(v, ws) for k, v in value.items()}
    return value


class ReplayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    episodes: dict = {}   # task prompt -> episode
    log_path = ""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if not self.path.endswith("/chat/completions"):
            self.send_error(404)
            return
        msgs = body.get("messages", [])
        step = sum(1 for m in msgs if m["role"] == "assistant")
        ws_match = WS_RE.search(msgs[0].get("content", "")) if msgs else None
        # The session's workspace is <prefix>/<episode id>, so the working
        # directory in wombat's system prompt names the episode.
        episode = self.episodes.get(os.path.basename(ws_match.group(1))) if ws_match else None
        prompt = next((m["content"] for m in msgs if m["role"] == "user"), "")
        if (episode is None or step >= len(episode["actions"])
                or prompt != qsort_prompt(episode["numbers"])):
            self.send_error(400, "no episode/step for this request")
            return
        ws = ws_match.group(1)
        action = episode["actions"][step]
        calls = [{"tool": c["tool"], "args": substitute(c["args"], ws)} for c in action.get("calls", [])]
        text = substitute(action.get("text", ""), ws)
        if calls:
            delta = {"role": "assistant", "content": text or None, "tool_calls": [
                {"index": i, "id": f"call_{episode['id']}_{step}_{i}", "type": "function",
                 "function": {"name": c["tool"], "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                for i, c in enumerate(calls)]}
            finish = "tool_calls"
        else:
            delta = {"role": "assistant", "content": text}
            finish = "stop"
        call_id = f"{episode['id']}_{step}"
        with _log_lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"episode": episode["id"], "step": step, "ws": ws, "request": body,
                                "action": {"calls": calls, "text": text, "trained": action.get("trained", True)}},
                               ensure_ascii=False) + "\n")
        base = {"id": f"chatcmpl-{call_id}", "created": int(time.time()), "model": body.get("model", "")}
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in (
                {**base, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                {**base, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage},
            ):
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            message = {k: v for k, v in delta.items()}
            if message.get("tool_calls"):
                for c in message["tool_calls"]:
                    c.pop("index", None)
            payload = {**base, "object": "chat.completion",
                       "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}
            data = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def log_message(self, fmt, *args):
        return


def load_episodes(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def cmd_serve(args) -> None:
    episodes = load_episodes(args.episodes)
    ReplayHandler.episodes = {e["id"]: e for e in episodes}
    if len(ReplayHandler.episodes) != len(episodes):
        raise SystemExit("duplicate episode id")
    ReplayHandler.log_path = args.log
    server = ThreadingHTTPServer(("127.0.0.1", args.port), ReplayHandler)
    print(f"replay model on 127.0.0.1:{args.port} for {len(episodes)} episodes, log {args.log}", flush=True)
    server.serve_forever()


def api(base: str, method: str, path: str, body=None):
    req = urllib.request.Request(base + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else {}


def run_session(base: str, prompt: str, model: str, workspace: str, timeout: float, root: str) -> dict:
    # wombatd does not create a session's workspace directory, and a bash
    # call whose exec_dir is missing fails before running. The teacher's
    # workspace existed, so create it first, for every arm alike.
    os.makedirs(os.path.join(root, workspace), exist_ok=False)
    info = api(base, "POST", "/api/sessions", {"prompt": prompt, "model": model,
                                               "permission": "full", "workspace": workspace})
    sid = info["id"]
    deadline = time.time() + timeout
    timed_out = False
    while True:
        info = api(base, "GET", f"/api/sessions/{sid}")
        # Any state but running is at rest (pkg/daemon State): idle (it
        # answered), failed (the turn errored, e.g. ran out of iterations),
        # waiting/approving/awaiting (it stopped for a person or an outside
        # result, which never comes in an unattended run). The episode ends
        # there and the workspace is judged as it is.
        if info.get("state") != "running" and (info.get("turns") or 0) >= 1:
            break
        if time.time() > deadline:
            timed_out = True
            break
        time.sleep(1)
    messages = api(base, "GET", f"/api/sessions/{sid}/messages").get("messages", [])
    if timed_out:
        api(base, "DELETE", f"/api/sessions/{sid}")  # stop a session that ran past the timeout
    answer = ""
    for m in reversed(messages):
        if m["role"] == "assistant":
            answer = "".join(b.get("text", "") for b in m.get("content", []) if b.get("type") == "text")
            break
    return {"session_id": sid, "state": "timeout" if timed_out else info.get("state"),
            "outcome": info.get("outcome"), "messages": messages, "answer": answer}


def cmd_run(args) -> None:
    episodes = load_episodes(args.episodes)
    # Several wombatd instances (each "URL=ROOT") and sub-paths, so the
    # working directories in the training data vary and the student
    # learns to copy the one in the system prompt instead of memorizing.
    targets = [t.split("=", 1) for t in args.targets.split(",")]
    prefixes = args.prefixes.split(",")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out:
        for i, e in enumerate(episodes):
            url, root = targets[i % len(targets)]
            workspace = f"{prefixes[i % len(prefixes)]}/{e['id']}"
            r = run_session(url, qsort_prompt(e["numbers"]), args.model, workspace, args.timeout, root)
            ws_path = os.path.join(root, workspace)
            d = verify_quicksort(ws_path, expected_numbers=e["numbers"])
            files_pass = bool(d.get("main_pass") and d.get("heldout_pass") and d.get("input_matches"))
            ok = files_pass and final_answer_ok(r["answer"], e["numbers"])
            out.write(json.dumps({"id": e["id"], "workspace": workspace, "verified": ok, "details": d,
                                  "state": r["state"], "session_id": r["session_id"]}) + "\n")
            out.flush()
            print(f"{e['id']}: verified={ok} state={r['state']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Replay verified episodes through wombatd.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--episodes", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--port", type=int, default=11600)
    r = sub.add_parser("run")
    r.add_argument("--episodes", required=True)
    r.add_argument("--targets", required=True, help="comma-separated URL=ROOT (wombatd and its tools.working_dir)")
    r.add_argument("--model", default="replay")
    r.add_argument("--prefixes", default="replay", help="comma-separated workspace sub-paths under each root")
    r.add_argument("--timeout", type=float, default=120)
    r.add_argument("--output", required=True)
    args = p.parse_args()
    {"serve": cmd_serve, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()

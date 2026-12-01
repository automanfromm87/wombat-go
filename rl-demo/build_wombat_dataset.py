"""Build the wombat-format SFT dataset: verified episodes replayed
through a real wombatd and rendered by Ollama exactly as the student
will see them.

Steps (from rl-demo/):

    # 1. Episodes as wombat actions: the teacher's own wombat calls
    #    (absolute workspace paths become {WS}) plus, optionally, DAgger
    #    recovery episodes mapped to wombat's tools (run_command -> bash
    #    with exec_dir, read_file -> view_file, relative -> {WS}/ paths).
    uv run python build_wombat_dataset.py episodes --output outputs/wombat/episodes.jsonl \\
        [--dagger outputs/dagger/episodes.jsonl]
    # 2. Replay them (agentic/wombat_replay.py serve + run, see README).
    # 3. Render every logged request with Ollama's render-only API for the
    #    serving model, add the action as the training target, check it.
    uv run python build_wombat_dataset.py build --log outputs/wombat/replay-requests.jsonl \\
        --results outputs/wombat/replay-results.jsonl --output outputs/sft-wombat-v3.jsonl

Each episode becomes one pre-tokenized example. Prompt text comes from
Ollama itself (/v1/chat/completions with _debug_render_only on the
request wombat actually sent), so system prompt, the 18 tool schemas,
tool results and the generation header are byte-for-byte what the model
sees in wombat. Only actions marked trained (all teacher turns; in DAgger
episodes, the teacher's turns after the takeover) get labels. build
asserts that every later prompt starts with the earlier prompt plus the
action as trained, so what the student generates is exactly what wombat
shows it on the next turn; where wombat itself breaks that (its budget
notice from iteration 8 on), the episode is split into segments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentic"))

from transformers import AutoTokenizer

from chat_format import ChatFormat
from tasks import TRAIN_VARIANTS, qsort_prompt

SERVING_MODEL = "wombat-qsort-base-v3:1.7b"  # same embedded template as every served arm
OLLAMA = "http://127.0.0.1:11434"


def teacher_actions(rec: dict) -> list[dict]:
    root = None
    for m in rec["messages"]:
        for b in m.get("content", []):
            if b.get("type") == "tool_use" and b.get("name") == "bash" and (b.get("input") or {}).get("exec_dir"):
                root = b["input"]["exec_dir"].rstrip("/")
                break
        if root:
            break
    if not root:
        raise ValueError("teacher episode without a bash exec_dir")
    actions = []
    for m in rec["messages"][1:]:
        if m["role"] != "assistant":
            continue
        text = "".join(b.get("text", "") for b in m["content"] if b.get("type") == "text").strip()
        calls = [{"tool": b["name"],
                  "args": {k: (v.replace(root, "{WS}") if isinstance(v, str) else v)
                           for k, v in (b.get("input") or {}).items()}}
                 for b in m["content"] if b.get("type") == "tool_use"]
        actions.append({"calls": calls, "text": text, "trained": True})
    return actions


def dagger_actions(ep: dict) -> list[dict]:
    actions = []
    for t in ep["turns"]:
        calls = []
        for c in t["calls"]:
            a = c.get("args") or {}
            if c["tool"] == "run_command":
                calls.append({"tool": "bash", "args": {"command": a.get("command", ""), "exec_dir": "{WS}"}})
            elif c["tool"] == "read_file":
                calls.append({"tool": "view_file", "args": {"path": "{WS}/" + a.get("path", "")}})
            elif c["tool"] == "write_file":
                calls.append({"tool": "write_file",
                              "args": {"content": a.get("content", ""), "path": "{WS}/" + a.get("path", "")}})
            else:
                calls.append({"tool": c["tool"], "args": a})  # an invalid student call stays invalid
        actions.append({"calls": calls, "text": t["text"], "trained": t["trained"]})
    return actions


def cmd_episodes(args) -> None:
    train_inputs = {n for n, _ in TRAIN_VARIANTS}
    episodes = []
    for line in open(args.teacher, encoding="utf-8"):
        rec = json.loads(line)
        if rec.get("task") != "quicksort":
            continue
        numbers = rec["prompt"].split("separated by whitespace: ")[1].split(". Commands run")[0]
        assert qsort_prompt(numbers) == rec["prompt"] and numbers in train_inputs
        episodes.append({"id": f"t{len(episodes):02d}", "numbers": numbers, "actions": teacher_actions(rec)})
    if args.dagger and os.path.exists(args.dagger):
        for i, line in enumerate(open(args.dagger, encoding="utf-8")):
            ep = json.loads(line)
            assert ep["numbers"] in train_inputs
            episodes.append({"id": f"d{i:02d}", "numbers": ep["numbers"], "actions": dagger_actions(ep)})
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for e in episodes:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{len(episodes)} episodes -> {args.output}")


def render(request: dict) -> str:
    body = dict(request, model=SERVING_MODEL, stream=False, _debug_render_only=True)
    body.pop("stream_options", None)
    req = urllib.request.Request(OLLAMA + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)["_debug_info"]["rendered_template"]


def cmd_build(args) -> None:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    fmt = ChatFormat(tok)
    verified = {json.loads(l)["id"] for l in open(args.results) if json.loads(l)["verified"]}
    by_episode: dict[str, list] = {}
    for line in open(args.log, encoding="utf-8"):
        e = json.loads(line)
        by_episode.setdefault(e["episode"], []).append(e)
    examples, skipped, splits = [], [], 0
    for eid in sorted(by_episode):
        if eid not in verified:
            skipped.append(eid)
            continue
        steps = sorted(by_episode[eid], key=lambda e: e["step"])
        assert [s["step"] for s in steps] == list(range(len(steps))), f"{eid}: missing steps"
        prompts = [render(s["request"]) for s in steps]
        completions = []
        for s in steps:
            a = s["action"]
            calls = [{"type": "function", "function": {"name": c["tool"], "arguments": c["args"]}} for c in a["calls"]]
            completions.append(tok.decode(fmt.assistant_ids(a["text"], calls)))
        # Normally each prompt extends the previous one plus the action.
        # wombat breaks that from iteration 8 of 12 on: it appends a
        # <budget_status> notice to the newest tool result of each request
        # without storing it. So an episode is cut where a prompt does not
        # extend the previous one, and each segment is trained on exactly
        # the text wombat sent for its steps.
        segments, start = [], 0
        for i in range(len(steps)):
            if i == len(steps) - 1 or not prompts[i + 1].startswith(prompts[i] + completions[i]):
                segments.append((start, i))
                start = i + 1
        splits += len(segments) - 1
        for first, last in segments:
            full = prompts[last] + completions[last]
            spans = []
            for i in range(first, last + 1):
                assert full.startswith(prompts[i] + completions[i]), f"{eid} step {i}: not a prefix"
                if steps[i]["action"]["trained"]:
                    spans.append((len(prompts[i]), len(prompts[i]) + len(completions[i])))
            if not spans:
                continue  # only the student's own (context) steps in this segment
            enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
            ids, labels = enc["input_ids"], []
            for tid, (a, b) in zip(ids, enc["offset_mapping"]):
                inside = any(s <= a and b <= e for s, e in spans)
                straddle = any((a < s < b) or (a < e < b) for s, e in spans)
                assert not straddle, f"{eid}: a token straddles a trained span boundary"
                labels.append(tid if inside else -100)
            trained_text = [full[s:e] for s, e in spans]
            assert all(t.endswith("<|im_end|>") and "<|im_start|>" not in t for t in trained_text)
            assert all(full[:s].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") for s, _ in spans)
            examples.append({"input_ids": ids, "labels": labels, "id": f"{eid}:{first}-{last}",
                             "trained_turns": len(spans)})
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    if examples:
        with open(args.preview, "w", encoding="utf-8") as f:
            ex = examples[0]
            f.write(tok.decode(ex["input_ids"]))
    lengths = [len(e["input_ids"]) for e in examples]
    print(json.dumps({"examples": len(examples), "skipped_unverified": skipped,
                      "budget_notice_splits": splits,
                      "tokens_max": max(lengths, default=0),
                      "tokens_mean": round(sum(lengths) / len(lengths), 1) if lengths else 0,
                      "trained_tokens": sum(sum(1 for t in e["labels"] if t != -100) for e in examples)}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Build the wombat-format SFT dataset.")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episodes")
    e.add_argument("--teacher", default="outputs/teacher/verified.jsonl")
    e.add_argument("--dagger", default="")
    e.add_argument("--output", default="outputs/wombat/episodes.jsonl")
    b = sub.add_parser("build")
    b.add_argument("--log", default="outputs/wombat/replay-requests.jsonl")
    b.add_argument("--results", default="outputs/wombat/replay-results.jsonl")
    b.add_argument("--output", default="outputs/sft-wombat-v3.jsonl")
    b.add_argument("--preview", default="outputs/sft-wombat-v3-preview.txt")
    args = p.parse_args()
    {"episodes": cmd_episodes, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()

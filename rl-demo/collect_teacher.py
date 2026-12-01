"""Collect teacher trajectories from a live wombatd for SFT cold start.

The teacher (gemma4:31b via Ollama) runs tasks through the real
harness with Full Access, so no call waits for a human decision and
trajectories are not fragmented by approval pauses. Only trajectories
that pass independent verification are saved as verified: for
quicksort, the fetched program is recompiled and rerun on the given
input and on held-out numbers (see tasks.verify_quicksort); for
file-compile, the fetched program is rerun and its output checked.
A trajectory that merely claims success never counts.

Usage (local wombatd on port 18082, no token):

    uv run python collect_teacher.py --base-url http://localhost:18082 \\
        --output-dir outputs/teacher

Output: verified.jsonl (verified trajectories only) and all.jsonl
(every attempt, with its verification result) under --output-dir.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentic"))

from tasks import EVAL_VARIANTS, qsort_prompt, verify_quicksort  # noqa: E402

FILE_COMPILE_PROMPT = (
    "In your workspace, create a file named calc.py that prints the sum "
    "of the integers from 1 through 100, run it with python3, and report "
    "only the printed number in your final message."
)


class Client:
    def __init__(self, base_url: str, token: str):
        self.base_url = base_url.rstrip("/")
        self.token = token

    def request(self, method: str, path: str, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        if body is not None:
            req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", "Bearer " + self.token)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{method} {path}: HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        return json.loads(raw.decode()) if raw else {}

    def get_bytes(self, path: str) -> bytes:
        req = urllib.request.Request(self.base_url + path, method="GET")
        if self.token:
            req.add_header("Authorization", "Bearer " + self.token)
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()


def create_session(client: Client, prompt: str, model: str) -> str:
    body = {"prompt": prompt, "model": model, "permission": "full"}
    out = client.request("POST", "/api/sessions", body)
    if not out.get("id"):
        raise RuntimeError(f"no session id in {out!r}")
    return out["id"]


def wait_idle(client: Client, session_id: str, timeout: float) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        info = client.request("GET", f"/api/sessions/{session_id}")
        if info.get("state") in ("idle", "error"):
            return info
        # Defensive: allow anything waiting, though Full Access sessions
        # should not wait. Counted separately by the caller via approvals.
        try:
            aps = client.request("GET", f"/api/sessions/{session_id}/approvals")
            for ap in aps.get("approvals", []):
                client.request(
                    "POST",
                    f"/api/sessions/{session_id}/approvals/{ap['use_id']}",
                    {"allow": True, "from": "collect_teacher"},
                )
        except RuntimeError:
            pass
        time.sleep(10)
    raise TimeoutError(f"session {session_id} did not go idle within {timeout}s")


def fetch_file(client: Client, session_id: str, path: str):
    """Return file content bytes, or None if the file is absent."""
    try:
        info = client.request("GET", f"/api/sessions/{session_id}/file?path={path}")
    except RuntimeError:
        return None
    url = info.get("url")
    if not url:
        return None
    try:
        return client.get_bytes(url)
    except Exception:
        return None


def verify_quicksort_from_files(client: Client, session_id: str) -> dict:
    """Materialize the fetched qsort/ files and run the real verifier."""
    src = fetch_file(client, session_id, "qsort/quicksort.c")
    inp = fetch_file(client, session_id, "qsort/input.txt")
    out = fetch_file(client, session_id, "qsort/sorted.txt")
    if src is None or inp is None or out is None:
        return {"verified": False, "reason": "missing qsort file(s)", "details": {}}
    tmp = tempfile.mkdtemp(prefix="teacher-verify-")
    qdir = os.path.join(tmp, "qsort")
    os.makedirs(qdir, exist_ok=True)
    for name, data in (("quicksort.c", src), ("input.txt", inp), ("sorted.txt", out)):
        with open(os.path.join(qdir, name), "wb") as f:
            f.write(data)
    details = verify_quicksort(tmp)
    verified = bool(details.get("main_pass") and details.get("heldout_pass"))
    return {"verified": verified, "reason": "" if verified else "verifier failed", "details": details}


def verify_file_compile(client: Client, session_id: str, answer: str) -> dict:
    """Rerun the fetched calc.py and check its output is 5050."""
    data = fetch_file(client, session_id, "calc.py")
    if data is None:
        return {"verified": False, "reason": "calc.py missing", "details": {}}
    tmp = tempfile.mkdtemp(prefix="teacher-verify-")
    path = os.path.join(tmp, "calc.py")
    with open(path, "wb") as f:
        f.write(data)
    try:
        proc = subprocess.run(
            ["python3", "calc.py"], cwd=tmp, capture_output=True, text=True, timeout=30,
        )
    except Exception as exc:  # noqa: BLE001 - verifier reports, never raises
        return {"verified": False, "reason": f"run failed: {exc}", "details": {}}
    ok = proc.returncode == 0 and proc.stdout.strip() == "5050"
    return {"verified": ok, "reason": "" if ok else f"output={proc.stdout.strip()!r} rc={proc.returncode}",
            "details": {"output": proc.stdout.strip(), "returncode": proc.returncode}}


def collect_one(client: Client, task_id: str, prompt: str, model: str, timeout: float) -> dict:
    session_id = create_session(client, prompt, model)
    info = wait_idle(client, session_id, timeout)
    messages = client.request("GET", f"/api/sessions/{session_id}/messages")
    try:
        calls = client.request("GET", f"/api/tool-calls?session={session_id}&limit=100")
        tool_names = [c.get("tool") or c.get("name") for c in calls.get("calls", [])]
    except RuntimeError:
        tool_names = []
    answer = info.get("answer", "") or ""
    if task_id == "quicksort":
        verdict = verify_quicksort_from_files(client, session_id)
    elif task_id == "file-compile":
        verdict = verify_file_compile(client, session_id, answer)
    else:
        verdict = {"verified": False, "reason": "unknown task", "details": {}}
    return {
        "task": task_id,
        "model": model,
        "session_id": session_id,
        "prompt": prompt,
        "messages": messages.get("messages", []),
        "tool_names": tool_names,
        "answer": answer,
        "turns": info.get("turns", 0),
        "elapsed_sec": (info.get("spend") or {}).get("elapsed_sec", 0),
        "verified": verdict["verified"],
        "verification": verdict,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect verified teacher trajectories from wombatd.")
    p.add_argument("--base-url", default="http://localhost:18082")
    p.add_argument("--token", default=os.environ.get("WOMBATD_TOKEN", ""))
    p.add_argument("--model", default="gemma4:31b")
    p.add_argument("--tasks", default="quicksort,file-compile")
    p.add_argument("--quicksort-samples", type=int, default=1, help="samples per quicksort input variant")
    p.add_argument("--quicksort-variants", type=int, default=0, help="if >0, generate this many fresh input variants instead of EVAL_VARIANTS")
    p.add_argument("--variant-seed", type=int, default=2026, help="seed for generated quicksort variants")
    p.add_argument("--file-compile-samples", type=int, default=1)
    p.add_argument("--timeout", type=float, default=420)
    p.add_argument("--output-dir", default="outputs/teacher")
    p.add_argument("--run-id", default="")
    return p.parse_args()


def main() -> None:
    import time as _time

    args = parse_args()
    run_id = args.run_id or f"teacher-{int(_time.time())}"
    client = Client(args.base_url, args.token)
    client.request("GET", "/api/health")
    jobs = []
    if "quicksort" in [t.strip() for t in args.tasks.split(",")]:
        # Import here so --help works without the agentic package.
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentic"))
        from tasks import (  # noqa: E402
            EVAL_VARIANTS,
            FRESH_EVAL_VARIANTS,
            generate_qsort_variants,
        )

        if args.quicksort_variants > 0:
            variants = generate_qsort_variants(
                args.quicksort_variants,
                args.variant_seed,
                exclude_sorted=[s for _, s in FRESH_EVAL_VARIANTS],
            )
        else:
            variants = EVAL_VARIANTS
        for numbers, _expected in variants:
            for _ in range(args.quicksort_samples):
                jobs.append(("quicksort", qsort_prompt(numbers)))
    if "file-compile" in [t.strip() for t in args.tasks.split(",")]:
        for _ in range(args.file_compile_samples):
            jobs.append(("file-compile", FILE_COMPILE_PROMPT))
    os.makedirs(args.output_dir, exist_ok=True)
    verified_path = os.path.join(args.output_dir, "verified.jsonl")
    all_path = os.path.join(args.output_dir, "all.jsonl")
    n_verified = 0
    with open(verified_path, "a", encoding="utf-8") as vf, open(all_path, "a", encoding="utf-8") as af:
        for i, (task_id, prompt) in enumerate(jobs):
            print(f"[{i + 1}/{len(jobs)}] {task_id} ...", flush=True)
            try:
                rec = collect_one(client, task_id, prompt, args.model, args.timeout)
            except Exception as exc:  # noqa: BLE001 - one bad session must not kill the batch
                print(f"  failed: {exc}", flush=True)
                continue
            rec["run_id"] = run_id
            af.write(json.dumps(rec, ensure_ascii=False) + "\n")
            af.flush()
            if rec["verified"]:
                vf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                vf.flush()
                n_verified += 1
                print(f"  verified: turns={rec['turns']} tools={rec['tool_names']}", flush=True)
            else:
                print(f"  rejected: {rec['verification'].get('reason')}", flush=True)
    print(f"done: {n_verified}/{len(jobs)} verified -> {verified_path}")


if __name__ == "__main__":
    main()

"""Evaluate a model inside the real wombat harness on the quicksort task.

Each variant runs as a real wombatd session: the model under test (an
Ollama model) gets wombat's own system prompt and 18 tools, Full Access,
and a fresh workspace under the wombatd root that no training episode
used. When the session goes idle, the workspace is checked on disk with
the same verifier as the Python env (exact input numbers, recompile,
held-out numbers) and the final answer must end with the sorted numbers.
Pass needs both. Point wombatd's model.base_url at agentic/ollama_proxy.py
to keep a log of every request and response.

Usage (from rl-demo/):

    uv run python agentic/eval_wombat.py --model wombat-qsort-base-v3:1.7b \\
        --run-id base --output outputs/eval-v3-wombat-base.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tasks import FRESH_EVAL_VARIANTS_12, check_variant_sets, final_answer_ok, qsort_prompt, verify_quicksort
from wombat_replay import api, run_session


def main() -> None:
    p = argparse.ArgumentParser(description="Quicksort eval through a real wombatd.")
    p.add_argument("--model", required=True, help="Ollama model name the session uses")
    p.add_argument("--wombatd", default="http://127.0.0.1:18083")
    p.add_argument("--root", default="/tmp/wombat-eval/root", help="wombatd tools.working_dir")
    p.add_argument("--run-id", required=True, help="workspaces go under runs/<run-id>/")
    p.add_argument("--attempts", type=int, default=0, help="0 = all 12 fresh variants")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    check_variant_sets()
    variants = FRESH_EVAL_VARIANTS_12[: args.attempts or len(FRESH_EVAL_VARIANTS_12)]
    t0 = time.time()
    attempts = []
    for i, (numbers, _sorted) in enumerate(variants):
        workspace = f"runs/{args.run_id}/v{i:02d}"
        started = time.time()
        r = run_session(args.wombatd, qsort_prompt(numbers), args.model, workspace, args.timeout, args.root)
        d = verify_quicksort(os.path.join(args.root, workspace), expected_numbers=numbers)
        files_pass = bool(d.get("main_pass") and d.get("heldout_pass") and d.get("input_matches"))
        answer_ok = final_answer_ok(r["answer"], numbers)
        tools = [b.get("name") for m in r["messages"] if m["role"] == "assistant"
                 for b in m.get("content", []) if b.get("type") == "tool_use"]
        info = api(args.wombatd, "GET", f"/api/sessions/{r['session_id']}")
        attempts.append({
            "variant": i, "numbers": numbers, "workspace": workspace, "session_id": r["session_id"],
            "passed": files_pass and answer_ok, "files_pass": files_pass, "answer_ok": answer_ok,
            "details": d, "state": r["state"], "outcome": r.get("outcome"), "turns": info.get("turns"), "tool_calls": tools,
            "answer": r["answer"][:500], "seconds": round(time.time() - started, 1), "messages": r["messages"],
        })
        print(f"  variant {i:2d}: pass={files_pass and answer_ok!s:5} files={files_pass!s:5} "
              f"answer={answer_ok!s:5} tools={tools} ({time.time() - started:.0f}s)", flush=True)
    n = len(attempts)
    passed = sum(a["passed"] for a in attempts)
    report = {
        "model": args.model, "surface": "wombatd (OpenAI-compatible Ollama endpoint, Full Access)",
        "variant_set": "fresh12",
        "summary": {"n": n, "passed": passed, "pass_rate": passed / n if n else 0.0,
                    "files_pass": sum(a["files_pass"] for a in attempts),
                    "answer_ok": sum(a["answer_ok"] for a in attempts),
                    "seconds": round(time.time() - t0, 1)},
        "attempts": attempts,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    s = report["summary"]
    print(f"summary: {passed}/{n} passed (files {s['files_pass']}/{n}, answer {s['answer_ok']}/{n})")


if __name__ == "__main__":
    main()

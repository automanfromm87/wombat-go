"""DAgger-style recovery data: the student acts, the teacher corrects.

The SFT data comes from a teacher that never made a mistake (0 errors in
138 tool calls), so the SFT student has never seen how to recover: once
its own code fails to compile or lands in the wrong directory, it
repeats the same command until it runs out of turns. DAgger fixes this
by labelling the states the student actually reaches:

1. ``student``: run the SFT student on TRAINING variants only (never
   the fresh eval set) and record each rollout's generated token ids.
2. ``teacher``: for each failed rollout, find the takeover turn (the
   turn right after the first error the student saw, or the turn where
   it gave a wrong final answer), replay the student's turns up to it in
   a fresh HarnessEnv, then let the teacher (gemma4:31b on the local
   Ollama, offered the same three tools) continue until it answers.
   Keep the episode only if the verifier passes with the variant's exact
   numbers and the final answer is right.

Each kept episode is one SFT example in the shared token format:
the student's turns are context only (labels -100) and the teacher's
turns are the training target, so the student learns what to do after
its own mistakes. The token ids are rebuilt by chat_format.rollout and
compared with the ids assembled here, like build_sft_dataset.py does.

Usage (from rl-demo/):

    uv run python agentic/dagger.py student --adapter outputs/sft-v3 \\
        --shard 0/2 --output outputs/dagger/student-0.jsonl
    uv run python agentic/dagger.py teacher \\
        --rollouts 'outputs/dagger/student-*.jsonl' --output outputs/dagger/episodes.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.request

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chat_format import SYSTEM, TOOL_NAMES, ChatFormat, call_tool, rollout
from env import HarnessEnv
from tasks import TRAIN_VARIANTS, final_answer_ok, qsort_task

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"


def is_error(content: str) -> bool:
    """True when a tool result reports a failure."""
    content = str(content)
    if content.startswith("Error:") or content.startswith("{'error'"):
        return True
    m = re.match(r"exit=(\d+)", content)
    return bool(m and m.group(1) != "0")


def takeover_turn(transcript: list[dict], ended: str) -> int:
    """Index of the first student turn the teacher should replace."""
    turn = 0
    for m in transcript:
        if m["role"] == "assistant":
            turn += 1
        elif is_error(m["content"]):
            return turn  # the student turn right after the first error
    return max(turn - 1, 0)  # no error seen: replace the last turn (wrong answer / bad call)


def verdict(env: HarnessEnv, final_answer: str, numbers: str) -> dict:
    env.get_reward()
    d = env._verify_details()
    files_pass = bool(d.get("main_pass") and d.get("heldout_pass") and d.get("input_matches"))
    return {"files_pass": files_pass, "answer_ok": final_answer_ok(final_answer, numbers), "details": d}


# --------------------------------------------------------------------- student

def cmd_student(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from eval_agentic import make_generate

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    fmt = ChatFormat(tok)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    base_generate = make_generate(model, fmt, device, args.temperature, args.max_new_tokens)
    k, n = (int(x) for x in args.shard.split("/"))
    n_variants = min(args.max_variants or len(TRAIN_VARIANTS), len(TRAIN_VARIANTS))
    jobs = [(vi, s) for vi in range(n_variants) for s in range(args.samples)]
    jobs = jobs[k::n]
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out:
        for vi, s in jobs:
            numbers = TRAIN_VARIANTS[vi][0]
            turns = []

            def generate(ids):
                new = base_generate(ids)
                turns.append(new)
                return new

            torch.manual_seed(args.seed + 1000 * s + vi)
            task = qsort_task(numbers)
            env = HarnessEnv(task)
            env.reset()
            try:
                ep = rollout(fmt, env, task.prompt, generate, max_turns=args.max_turns)
                v = verdict(env, ep["final_answer"], numbers)
            finally:
                env._close()
            # keep each turn only up to its first EOS, as rollout did
            turns = [t[: next((i + 1 for i, x in enumerate(t) if x in fmt.eos_ids), len(t))] for t in turns]
            rec = {"variant": vi, "sample": s, "numbers": numbers, "turn_ids": turns,
                   "transcript": ep["transcript"], "ended": ep["ended"], **v,
                   "passed": v["files_pass"] and v["answer_ok"]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"variant {vi:2d} sample {s}: passed={rec['passed']} ended={ep['ended']} "
                  f"tools={ep['tool_names']}", flush=True)


# --------------------------------------------------------------------- teacher

def ask_teacher(messages: list[dict], tools: list[dict], model: str) -> dict:
    body = {"model": model, "messages": messages, "tools": tools, "stream": False, "think": False,
            "options": {"temperature": 0.2, "num_predict": 3000}}
    req = urllib.request.Request(OLLAMA_CHAT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.load(resp)["message"]


def cmd_teacher(args) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    fmt = ChatFormat(tok)
    rollouts = [json.loads(line) for path in sorted(glob.glob(args.rollouts)) for line in open(path)]
    failed = [r for r in rollouts if not r["passed"]]
    print(f"rollouts={len(rollouts)} failed={len(failed)}", flush=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    kept = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for r in failed:
            numbers = r["numbers"]
            k = takeover_turn(r["transcript"], r["ended"])
            task = qsort_task(numbers)
            env = HarnessEnv(task)
            env.reset()
            ids = fmt.prompt_ids(task.prompt)
            labels = [-100] * len(ids)
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task.prompt}]
            per_turn_ids, final_answer, reason, teacher_turns = [], "", "", 0
            turns_struct = []  # per turn: calls, text, trained (for the wombat replay)
            t0 = time.time()
            try:
                turn = 0
                while turn < k + args.max_teacher_turns:
                    if turn < k:  # the student's own turn, replayed as context
                        new = r["turn_ids"][turn]
                        trained = False
                    else:         # the teacher's turn, the training target
                        msg = ask_teacher(messages, fmt.tools, args.teacher)
                        calls = [{"type": "function", "function": {"name": c["function"]["name"],
                                                                   "arguments": c["function"].get("arguments") or {}}}
                                 for c in (msg.get("tool_calls") or [])]
                        new = fmt.assistant_ids((msg.get("content") or "").strip(), calls)
                        trained = True
                        teacher_turns += 1
                    parsed = fmt.parse(new, prefix=ids)
                    per_turn_ids.append(new)
                    turns_struct.append({
                        "calls": [{"tool": c["function"]["name"], "args": c["function"].get("arguments") or {}}
                                  for c in (parsed.get("tool_calls") or [])],
                        "text": (parsed.get("content") or "").strip(), "trained": trained})
                    ids, labels = ids + new, labels + (new if trained else [-100] * len(new))
                    calls = parsed.get("tool_calls") or []
                    if not calls:
                        if not trained:
                            reason = "student answered before the takeover turn"
                        final_answer = parsed.get("content") or ""
                        break
                    messages.append({"role": "assistant", "content": parsed.get("content") or "",
                                     "tool_calls": [{"function": c["function"]} for c in calls]})
                    tool_messages = []
                    for c in calls:
                        name, a = c["function"]["name"], c["function"].get("arguments") or {}
                        content = call_tool(env, name, a)
                        if trained and (name not in TOOL_NAMES or content.startswith("{'error'")):
                            reason = f"teacher made an invalid call: {name}"
                        tool_messages.append({"role": "tool", "name": name, "content": content})
                        messages.append({"role": "tool", "content": content, "tool_name": name})
                    suffix = fmt.tool_suffix_ids(tool_messages)
                    ids, labels = ids + suffix, labels + [-100] * len(suffix)
                    turn += 1
                else:
                    reason = reason or "teacher did not finish within its turn budget"
                v = verdict(env, final_answer, numbers)
            finally:
                env._close()
            ok = not reason and v["files_pass"] and v["answer_ok"] and teacher_turns > 0
            if ok:
                # The ids assembled here must be exactly what the shared
                # rollout loop builds for the same turns.
                script = iter(per_turn_ids)
                check_env = HarnessEnv(qsort_task(numbers))
                check_env.reset()
                try:
                    ep = rollout(fmt, check_env, task.prompt, lambda _ids: next(script), max_turns=len(per_turn_ids))
                finally:
                    check_env._close()
                assert ep["ids"] == ids, "DAgger episode differs from the shared rollout format"
                out.write(json.dumps({"input_ids": ids, "labels": labels, "numbers": numbers,
                                      "takeover_turn": k, "teacher_turns": teacher_turns, "turns": turns_struct,
                                      "source": f"dagger:v{r['variant']}s{r['sample']}"}) + "\n")
                out.flush()
                kept += 1
            print(f"variant {r['variant']:2d} sample {r['sample']}: takeover at turn {k}, "
                  f"teacher turns {teacher_turns}, kept={ok} {reason or ''} "
                  f"files={v['files_pass']} answer={v['answer_ok']} ({time.time() - t0:.0f}s)", flush=True)
    print(f"kept {kept}/{len(failed)} recovery episodes -> {args.output}")


def main() -> None:
    p = argparse.ArgumentParser(description="DAgger-style recovery data for the quicksort task.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("student", help="run the student on training variants")
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--adapter", default=None)
    s.add_argument("--samples", type=int, default=2, help="rollouts per training variant")
    s.add_argument("--max-variants", type=int, default=0, help="only the first N training variants (0 = all)")
    s.add_argument("--shard", default="0/1", help="k/n: run every n-th job starting at k")
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--max-turns", type=int, default=8)
    s.add_argument("--max-new-tokens", type=int, default=1024)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--output", required=True)
    t = sub.add_parser("teacher", help="teacher continues the student's failed rollouts")
    t.add_argument("--rollouts", required=True, help="glob of student rollout files")
    t.add_argument("--teacher", default="gemma4:31b")
    t.add_argument("--max-teacher-turns", type=int, default=8)
    t.add_argument("--output", required=True)
    args = p.parse_args()
    {"student": cmd_student, "teacher": cmd_teacher}[args.cmd](args)


if __name__ == "__main__":
    main()

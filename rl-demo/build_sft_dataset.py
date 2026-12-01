"""Build the SFT dataset from verified teacher trajectories, in the
student's own environment and token format.

The teacher (gemma4:31b) ran inside wombat, whose tools are bash /
write_file / view_file with absolute paths and wombat-formatted
results. The student is evaluated, and trained with GRPO, in
HarnessEnv, whose tools are read_file / run_command / write_file with
workspace-relative paths. So each teacher episode is replayed:

1. every teacher action is mapped to the equivalent HarnessEnv call
   (bash -> run_command, view_file -> read_file, the teacher's absolute
   workspace paths -> workspace-relative). Nothing else changes: same
   code, same numbers, same order, same final answer;
2. the episode runs through chat_format.rollout, the loop eval and
   GRPO use, with the teacher's turns as the "generated" tokens, so
   every observation is HarnessEnv's own output and the token sequence
   is exactly what eval would build for a policy that acted like this;
3. it is kept only if the verifier passes with the variant's exact
   numbers (recompile + held-out numbers) and the final answer ends
   with the sorted numbers.

Output: one pre-tokenized example per episode (input_ids, labels).
labels are -100 except on the assistant turns' own tokens, so the
student learns to produce its turns, never the tool output. A readable
copy (outputs/sft-v3-preview.txt) marks trained spans with [[ ]] for
review. check_example() fails loudly on any format problem: an extra
assistant header, a missing system prompt or tool list, an absolute
path, an unknown tool, or a trained span that is not an assistant turn.

Usage (from rl-demo/):

    uv run python build_sft_dataset.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentic"))

from transformers import AutoTokenizer

from chat_format import TOOL_NAMES, ChatFormat, rollout
from env import HarnessEnv
from tasks import TRAIN_VARIANTS, final_answer_ok, qsort_prompt, qsort_task

TOKENIZER_MODEL = "Qwen/Qwen3-1.7B"
NUMBERS_RE = re.compile(r"separated by whitespace: (.*?)\. Commands run")
ALLOWED_ARGS = {"bash": {"command", "exec_dir"}, "view_file": {"path"}, "write_file": {"path", "content"}}
TURN_HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def workspace_root(rec: dict) -> str:
    """The teacher session's workspace directory, from bash exec_dir."""
    for m in rec["messages"]:
        for b in m.get("content", []):
            if b.get("type") == "tool_use" and b.get("name") == "bash":
                exec_dir = (b.get("input") or {}).get("exec_dir")
                if exec_dir:
                    return exec_dir.rstrip("/")
    return "/workspace"


def map_call(name: str, args: dict, root: str) -> tuple[str, dict]:
    """One wombat tool call -> the equivalent HarnessEnv call."""
    extra = set(args) - ALLOWED_ARGS.get(name, set())
    if name not in ALLOWED_ARGS or extra:
        raise ValueError(f"no faithful HarnessEnv equivalent for {name} with args {sorted(args)}")

    def rel(path: str) -> str:
        return path[len(root) + 1:] if path.startswith(root + "/") else path

    if name == "bash":
        mapped = ("run_command", {"command": args["command"].replace(root + "/", "")})
    elif name == "view_file":
        mapped = ("read_file", {"path": rel(args["path"])})
    else:
        mapped = ("write_file", {"path": rel(args["path"]), "content": args["content"]})
    for value in mapped[1].values():
        if root in value or value.startswith("/"):
            raise ValueError(f"absolute path survived mapping: {value[:80]!r}")
    return mapped


def teacher_turns(rec: dict) -> list[tuple[str, list]]:
    """The teacher's assistant turns as (text, [(tool, args), ...])."""
    root = workspace_root(rec)
    turns = []
    for m in rec["messages"][1:]:
        if m["role"] != "assistant":
            continue  # teacher tool results are replaced by HarnessEnv's own
        text = "".join(b.get("text", "") for b in m["content"] if b.get("type") == "text").strip()
        calls = [map_call(b["name"], b.get("input") or {}, root)
                 for b in m["content"] if b.get("type") == "tool_use"]
        turns.append((text, calls))
    return turns


def replay(fmt: ChatFormat, rec: dict) -> dict:
    """Replay one teacher episode in HarnessEnv; return the example or
    a rejection reason."""
    match = NUMBERS_RE.search(rec["prompt"])
    if not match or qsort_prompt(match.group(1)) != rec["prompt"]:
        return {"rejected": "prompt is not a quicksort variant prompt"}
    numbers = match.group(1)
    turns = teacher_turns(rec)
    intended = [call for _, calls in turns for call in calls]
    script = iter(turns)

    def generate(_ids):
        text, calls = next(script)
        tool_calls = [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]
        return fmt.assistant_ids(text, tool_calls)

    task = qsort_task(numbers)
    env = HarnessEnv(task)
    env.reset()
    try:
        ep = rollout(fmt, env, task.prompt, generate, max_turns=len(turns))
        env.get_reward()
        details = env._verify_details()
    finally:
        env._close()
    executed = [(m["name"], m["arguments"]) for m in ep["transcript"] if m["role"] == "tool"]
    if executed != intended:
        return {"rejected": "parsed tool calls differ from the teacher's calls"}
    if ep["ended"] != "answer":
        return {"rejected": f"episode ended with {ep['ended']}"}
    files_pass = bool(details.get("main_pass") and details.get("heldout_pass") and details.get("input_matches"))
    if not files_pass:
        return {"rejected": f"verifier failed: {details}"}
    if not final_answer_ok(ep["final_answer"], numbers):
        return {"rejected": "final answer does not end with the sorted numbers"}
    labels = [t if m else -100 for t, m in zip(ep["ids"], ep["mask"])]
    return {"input_ids": ep["ids"], "labels": labels, "numbers": numbers,
            "session_id": rec.get("session_id"), "turns": len(turns), "transcript": ep["transcript"]}


def trained_spans(labels: list[int]) -> list[tuple[int, int]]:
    spans, start = [], None
    for i, t in enumerate(labels + [-100]):
        if t != -100 and start is None:
            start = i
        elif t == -100 and start is not None:
            spans.append((start, i))
            start = None
    return spans


def check_example(fmt: ChatFormat, ex: dict) -> None:
    """Fail loudly if an example is not in the shared inference format."""
    tok = fmt.tokenizer
    ids, labels = ex["input_ids"], ex["labels"]
    text = tok.decode(ids)
    assert text.startswith("<|im_start|>system\n") and text.count("<|im_start|>system") == 1, "system prompt"
    assert "<tools>" in text and all(f'"name": "{n}"' in text for n in TOOL_NAMES), "tool list"
    assert "/Users/" not in text and "/workspace/" not in text, "absolute path in example"
    spans = trained_spans(labels)
    assert len(spans) == ex["turns"] == text.count("<|im_start|>assistant"), "one header per assistant turn"
    for start, end in spans:
        assert labels[start:end] == ids[start:end]
        span = tok.decode(ids[start:end])
        assert span.endswith("<|im_end|>") and "<|im_start|>" not in span, f"bad trained span {span[:80]!r}"
        assert tok.decode(ids[:start]).endswith(TURN_HEADER), "trained span does not follow an assistant header"
    for m in ex["transcript"]:
        if m["role"] == "tool":
            assert m["name"] in TOOL_NAMES, m["name"]


def check_extra(fmt: ChatFormat, ex: dict) -> None:
    """Checks for DAgger examples, whose student turns are context only:
    the same format rules, applied to the trained (teacher) spans."""
    tok = fmt.tokenizer
    ids, labels = ex["input_ids"], ex["labels"]
    text = tok.decode(ids)
    assert text.startswith("<|im_start|>system\n") and text.count("<|im_start|>system") == 1, "system prompt"
    assert "<tools>" in text and all(f'"name": "{n}"' in text for n in TOOL_NAMES), "tool list"
    spans = trained_spans(labels)
    assert len(spans) == ex["teacher_turns"] > 0, "one trained span per teacher turn"
    for start, end in spans:
        span = tok.decode(ids[start:end])
        assert span.endswith("<|im_end|>") and "<|im_start|>" not in span, f"bad trained span {span[:80]!r}"
        assert "/Users/" not in span and "/workspace/" not in span, "absolute path in a trained span"
        assert tok.decode(ids[:start]).endswith(TURN_HEADER), "trained span does not follow an assistant header"


def preview(fmt: ChatFormat, ex: dict) -> str:
    out, pos = [], 0
    for start, end in trained_spans(ex["labels"]):
        out.append(fmt.tokenizer.decode(ex["input_ids"][pos:start]))
        out.append("[[" + fmt.tokenizer.decode(ex["input_ids"][start:end]) + "]]")
        pos = end
    out.append(fmt.tokenizer.decode(ex["input_ids"][pos:]))
    return "".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Build the SFT dataset from verified teacher trajectories.")
    p.add_argument("--input", default="outputs/teacher/verified.jsonl")
    p.add_argument("--output", default="outputs/sft-v3.jsonl")
    p.add_argument("--stats", default="outputs/sft-v3-stats.json")
    p.add_argument("--preview", default="outputs/sft-v3-preview.txt")
    p.add_argument("--extra", default="", help="DAgger episodes (agentic/dagger.py teacher) to append")
    args = p.parse_args()

    fmt = ChatFormat(AutoTokenizer.from_pretrained(TOKENIZER_MODEL))
    train_inputs = {n for n, _ in TRAIN_VARIANTS}
    records = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    examples, rejected, skipped = [], [], 0
    for rec in records:
        if rec.get("task") != "quicksort":
            skipped += 1  # one task only: quicksort
            continue
        ex = replay(fmt, rec)
        if "rejected" in ex:
            rejected.append({"session_id": rec.get("session_id"), "reason": ex["rejected"]})
            continue
        assert ex["numbers"] in train_inputs, "teacher episode on a non-training input"
        check_example(fmt, ex)
        examples.append(ex)

    extra = []
    if args.extra:
        for line in open(args.extra, encoding="utf-8"):
            ex = json.loads(line)
            assert ex["numbers"] in train_inputs, "DAgger episode on a non-training input"
            check_extra(fmt, ex)
            extra.append(ex)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps({k: ex[k] for k in ("input_ids", "labels", "numbers", "session_id")}) + "\n")
        for ex in extra:
            f.write(json.dumps({k: ex[k] for k in ("input_ids", "labels", "numbers", "source")}) + "\n")
    with open(args.preview, "w", encoding="utf-8") as f:
        for ex in examples[:2]:
            f.write(f"===== variant {ex['numbers']} (trained spans in [[ ]]) =====\n{preview(fmt, ex)}\n\n")
    lengths = [len(ex["input_ids"]) for ex in examples]
    prompt_len = len(fmt.prompt_ids(qsort_prompt("1 2 3")))
    stats = {
        "teacher_records": len(records),
        "skipped_other_tasks": skipped,
        "examples": len(examples),
        "dagger_examples": len(extra),
        "rejected": rejected,
        "distinct_inputs": len({ex["numbers"] for ex in examples}),
        "tokens_max": max(lengths) if lengths else 0,
        "tokens_mean": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "completion_tokens_max": (max(lengths) - prompt_len) if lengths else 0,
        "trained_tokens": sum(sum(1 for t in ex["labels"] if t != -100) for ex in examples + extra),
    }
    with open(args.stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

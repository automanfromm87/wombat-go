"""Audit what the student is actually trained on.

Decodes every trained span (labels != -100) in the SFT datasets and
reports what they contain: which tools are called, every distinct shell
command, every file path written or read, the #include lines and any
process/network calls in the C programs, and the final answers. It also
scans all trained text for patterns that have no business in a quicksort
episode (URLs, network or privilege commands, destructive commands,
encoded payloads, credentials). Nothing is modified.

Usage (from rl-demo/):

    uv run python audit_training_data.py outputs/sft-v3.jsonl outputs/sft-v4.jsonl outputs/sft-wombat-v4.jsonl
"""

from __future__ import annotations

import collections
import json
import re
import sys

from transformers import AutoTokenizer

SUSPICIOUS = re.compile(
    r"https?://|\bcurl\b|\bwget\b|\bssh\b|\bscp\b|\bnc\b|\bsudo\b|\bchmod\b|\bchown\b|rm\s+-rf|"
    r"base64|\beval\s*\(|\bexec\s*\(|\bsystem\s*\(|\bpopen\s*\(|\bfork\s*\(|socket|/etc/|\.ssh|"
    r"api[_-]?key|password|passwd|secret|token=|crontab|launchctl|\.bashrc|\.zshrc",
    re.I,
)
CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def spans(labels: list[int]) -> list[tuple[int, int]]:
    out, start = [], None
    for i, t in enumerate(labels + [-100]):
        if t != -100 and start is None:
            start = i
        elif t == -100 and start is not None:
            out.append((start, i))
            start = None
    return out


def audit(path: str, tok) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    tools, commands, paths, includes, c_calls, answers = (collections.Counter() for _ in range(6))
    flagged, n_spans = [], 0
    for r in rows:
        for a, b in spans(r["labels"]):
            n_spans += 1
            text = tok.decode(r["input_ids"][a:b])
            for m in SUSPICIOUS.finditer(text):
                flagged.append((r.get("id") or r.get("source") or r.get("numbers"), m.group(0), text[max(0, m.start() - 60):m.end() + 60]))
            calls = CALL_RE.findall(text)
            if not calls:
                answers[re.sub(r"-?\d+", "N", text.replace("<|im_end|>", "").strip())[:80]] += 1
            for raw in calls:
                call = json.loads(raw)
                name, args = call["name"], call.get("arguments", {})
                tools[name] += 1
                if "command" in args:
                    commands[re.sub(r"-?\d+(\s+-?\d+){5,}", "<numbers>", args["command"])] += 1
                if "path" in args:
                    paths[re.sub(r"^/.*?/(qsort/)", r"<workspace>/\1", args["path"])] += 1
                content = args.get("content", "")
                if content.lstrip().startswith("#include"):
                    includes.update(re.findall(r"#include\s*<[^>]+>", content))
                    c_calls.update(re.findall(r"\b(system|popen|exec\w*|fork|socket|fopen|fwrite|remove|unlink)\s*\(", content))
    print(f"===== {path}: {len(rows)} examples, {n_spans} trained spans")
    print("  tools called:", dict(tools))
    print("  distinct commands:")
    for c, n in commands.most_common():
        print(f"    {n:3d}x {c}")
    print("  files written/read:", dict(paths))
    print("  C #includes:", dict(includes))
    print("  C library calls of interest:", dict(c_calls))
    print("  final answers (digits shown as N):")
    for t, n in answers.most_common(5):
        print(f"    {n:3d}x {t!r}")
    print(f"  suspicious patterns in trained text: {len(flagged)}")
    for where, hit, ctx in flagged[:10]:
        print(f"    {where}: {hit!r} in ...{ctx!r}...")


def main() -> None:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    for path in sys.argv[1:] or ["outputs/sft-v4.jsonl", "outputs/sft-wombat-v4.jsonl"]:
        audit(path, tok)


if __name__ == "__main__":
    main()

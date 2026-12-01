"""Rollout evaluation for the agentic quicksort task (Python env).

Loads the policy weights directly and drives HarnessEnv through
chat_format.rollout, the same episode loop and token format that
build_sft_dataset.py and GRPO use, so the model is evaluated in exactly
the format it is trained on. Each attempt is a fresh workspace and one
input variant.

An attempt passes only if all of these hold:
- qsort/input.txt holds exactly the variant's numbers (input_matches);
- the verifier recompiles qsort/quicksort.c and it sorts that input and
  the held-out numbers (main_pass, heldout_pass), without libc qsort();
- the final message ends with the sorted numbers (answer_ok).
files_pass is the same without the final-answer check.

Usage (from rl-demo/):

    # Baseline on the 12 fresh variants:
    uv run python agentic/eval_agentic.py --variant-set fresh12 \\
        --output outputs/eval-v3-fresh12-base.json
    # SFT adapter:
    uv run python agentic/eval_agentic.py --variant-set fresh12 \\
        --adapter outputs/sft-v3 --output outputs/eval-v3-fresh12-sft.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat_format import ChatFormat, rollout
from env import HarnessEnv
from tasks import (
    EVAL_VARIANTS,
    FRESH_EVAL_VARIANTS,
    FRESH_EVAL_VARIANTS_12,
    TRAIN_VARIANTS,
    check_variant_sets,
    final_answer_ok,
    qsort_task,
)

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
VARIANT_SETS = {
    "fresh12": FRESH_EVAL_VARIANTS_12,  # never used in training or collection
    "fresh": FRESH_EVAL_VARIANTS,       # first four of fresh12
    "eval": EVAL_VARIANTS,              # used for teacher collection: not fresh
    "train": TRAIN_VARIANTS,            # all 28 training inputs
}


def make_generate(model, fmt: ChatFormat, device, temperature: float, max_new_tokens: int):
    """One assistant turn from the model, stopping at <|im_end|>."""

    @torch.no_grad()
    def generate(ids):
        input_ids = torch.tensor([ids], device=device)
        sample = temperature > 0
        out = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=sample,
            temperature=temperature if sample else None,
            top_p=0.95 if sample else None,
            eos_token_id=fmt.eos_ids,
            pad_token_id=fmt.tokenizer.pad_token_id,
        )
        return out[0, len(ids):].tolist()

    return generate


def run_attempt(fmt: ChatFormat, generate, numbers: str, max_turns: int) -> dict:
    task = qsort_task(numbers)
    env = HarnessEnv(task)
    env.reset()
    try:
        ep = rollout(fmt, env, task.prompt, generate, max_turns=max_turns)
        reward = env.get_reward()
        details = env._verify_details()
    finally:
        env._close()
    files_pass = bool(details.get("main_pass") and details.get("heldout_pass") and details.get("input_matches"))
    answer_ok = final_answer_ok(ep["final_answer"], numbers)
    return {
        "numbers": numbers,
        "passed": files_pass and answer_ok,
        "files_pass": files_pass,
        "answer_ok": answer_ok,
        "details": details,
        "reward": reward,
        "turns": sum(1 for m in ep["transcript"] if m["role"] == "assistant"),
        "tool_calls": ep["tool_names"],
        "ended": ep["ended"],
        "final_answer": ep["final_answer"][:500],
        "transcript": [
            {k: (v[:1500] if isinstance(v, str) else v) for k, v in m.items()} for m in ep["transcript"]
        ],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rollout eval for the quicksort task.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or merged checkpoint dir")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir to load on top of --model")
    p.add_argument("--variant-set", default="fresh12", choices=sorted(VARIANT_SETS))
    p.add_argument("--attempts", type=int, default=0, help="number of variants to run (0 = all in the set)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=1024, help="per assistant turn")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    check_variant_sets()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    variants = VARIANT_SETS[args.variant_set]
    n = args.attempts or len(variants)
    print(f"device={device} model={args.model} adapter={args.adapter} set={args.variant_set} n={n}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    fmt = ChatFormat(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, attn_implementation="sdpa",
    ).to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    generate = make_generate(model, fmt, device, args.temperature, args.max_new_tokens)

    attempts = []
    for i in range(n):
        numbers, _sorted = variants[i % len(variants)]
        torch.manual_seed(args.seed + i)
        result = run_attempt(fmt, generate, numbers, args.max_turns)
        result["variant"] = i
        attempts.append(result)
        print(f"  variant {i:2d}: pass={result['passed']!s:5} files={result['files_pass']!s:5} "
              f"answer={result['answer_ok']!s:5} reward={result['reward']:.2f} "
              f"ended={result['ended']} tools={result['tool_calls']}", flush=True)
    passed = sum(a["passed"] for a in attempts)
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "task": "quicksort",
        "variant_set": args.variant_set,
        "settings": {"temperature": args.temperature, "top_p": 0.95, "max_turns": args.max_turns,
                     "max_new_tokens": args.max_new_tokens, "seed": args.seed},
        "summary": {
            "n": n,
            "passed": passed,
            "pass_rate": passed / n if n else 0.0,
            "files_pass": sum(a["files_pass"] for a in attempts),
            "answer_ok": sum(a["answer_ok"] for a in attempts),
            "mean_reward": sum(a["reward"] for a in attempts) / n if n else 0.0,
            "seconds": round(time.time() - t0, 1),
        },
        "attempts": attempts,
    }
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"wrote {args.output}")
    s = report["summary"]
    print(f"summary: {s['passed']}/{n} passed (files {s['files_pass']}/{n}, answer {s['answer_ok']}/{n}), "
          f"mean reward {s['mean_reward']:.2f}")


if __name__ == "__main__":
    main()

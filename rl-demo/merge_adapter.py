"""Merge a LoRA adapter into its base model (or snapshot the base).

Usage (from rl-demo/):

    # Trained arm: base + agentic LoRA adapter.
    uv run python merge_adapter.py --adapter outputs/agentic-run1 \\
        --output outputs/merged-agentic
    # Baseline arm: base weights only, same save path and dtype, so the
    # only difference between the two arms is the trained weights.
    uv run python merge_adapter.py --output outputs/merged-base

The merged directory is a plain Hugging Face checkpoint (safetensors
+ tokenizer), ready for GGUF conversion. Nothing here trains: the
adapter must already exist (see train_agentic.py).

--serving-template stores agentic/chat_format.serving_template as the
tokenizer's chat template, so the GGUF converter embeds it and Ollama
renders wombat's requests in the exact format the model was trained on
(see agentic/README.md). Use it for every arm, base included, so the
arms differ only in their weights.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE = "Qwen/Qwen3-1.7B"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge a LoRA adapter into base weights.")
    p.add_argument("--base", default=DEFAULT_BASE)
    p.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for base-only snapshot")
    p.add_argument("--output", required=True)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--serving-template", action="store_true",
                   help="embed chat_format.serving_template as the chat template")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    print(f"base={args.base} adapter={args.adapter} dtype={args.dtype} output={args.output}")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    if args.serving_template:
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentic"))
        from chat_format import serving_template

        tokenizer.chat_template = serving_template(tokenizer)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"saved merged checkpoint to {args.output}")


if __name__ == "__main__":
    main()

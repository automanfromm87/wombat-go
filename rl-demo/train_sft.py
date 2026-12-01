"""SFT cold start from verified teacher trajectories.

Training data: pre-tokenized episodes from build_sft_dataset.py, one
per teacher trajectory, each with input_ids and labels. The token
sequence is the shared chat format (agentic/chat_format.py) that eval
and GRPO use, and labels are -100 everywhere except the assistant
turns' own tokens, so the student learns to produce its turns
(including tool calls) and never to predict tool outputs. SFTTrainer
uses a provided labels column as is.

Usage (from rl-demo/):

    uv run python train_sft.py --output-dir outputs/sft-v3

Smoke test (2 steps, to verify the loss is finite and the adapter
saves): --max-steps 2 --output-dir outputs/sft-smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SFT cold start from teacher trajectories.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dataset", default="outputs/sft-v3.jsonl")
    p.add_argument("--output-dir", default="outputs/sft-v3")
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--num-epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--per-device-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    # 2048 fits the Python-env episodes (max 1580 tokens); wombat-format
    # episodes carry wombat's 18 tool schemas and need about 4800.
    p.add_argument("--max-length", type=int, default=2048)
    # Recompute activations in the backward pass instead of keeping them:
    # much less memory for the ~5k-token wombat episodes, ~30% slower.
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={device} model={args.model} dataset={args.dataset}")
    t0 = time.time()

    # In-memory dataset: no datasets-cache files are written.
    with open(args.dataset, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ds = Dataset.from_list([{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows])
    longest = max(len(r["input_ids"]) for r in rows)
    if longest > args.max_length:
        raise SystemExit(f"an example has {longest} tokens > --max-length {args.max_length}; it would be truncated")
    print(f"examples: {len(ds)}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    config = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=1,
        logging_steps=1,
        save_strategy="no",
        bf16=False,
        fp16=False,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        seed=args.seed,
        data_seed=args.seed,
        report_to=[],
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "training_log.jsonl"), "w") as f:
        for entry in trainer.state.log_history:
            f.write(json.dumps(entry, default=str) + "\n")
    with open(os.path.join(args.output_dir, "run_info.json"), "w") as f:
        json.dump(
            {"model": args.model, "dataset": args.dataset, "device": device,
             "seconds": round(time.time() - t0, 1)},
            f, indent=2,
        )
    print(f"saved adapter to {args.output_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

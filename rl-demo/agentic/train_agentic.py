"""Agentic GRPO: the policy acts through the harness environment.

This run samples multi-turn rollouts: the model calls the
environment's tools (read_file, write_file, run_command), reads the
observations, and is rewarded from the workspace state after the
rollout (tests passing + protected files untouched). That is the
harness-in-the-loop loop: sampling, reward and update all revolve
around tool interaction, not a single-completion answer.

Wiring: TRL 1.19's experimental ``environment_factory``. The dataset
carries an ``environment`` column routing each row to its task; each
environment instance exposes its methods as tools, implements
``reset`` (fresh workspace) and ``get_reward`` (verifiers), and
``final_answer_reward`` scores the final message the workspace cannot
show.

This is still a small demo, not production RL: one process, MPS,
LoRA, no vLLM, thinking off, KL off by default. The Go wombat harness
is mirrored here in Python (same task shape, same verifier idea) so
the policy weights can be trained in this process; serving a trained
checkpoint through wombatd itself needs a merge + Ollama reload per
iteration, which is documented in README.md, not done here.

Usage (from rl-demo/):

    uv run python agentic/train_agentic.py --tasks fix-window --max-steps 1
    uv run python agentic/train_agentic.py --tasks all --max-steps 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from chat_format import CHAT_TEMPLATE_KWARGS, ChatFormat, self_check
from env import HarnessEnv
from tasks import TRAIN_VARIANTS, all_tasks, final_answer_ok, get_task, qsort_task

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
NUMBERS_RE = re.compile(r"separated by whitespace: (.*?)\. Commands run")


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def final_answer_reward(prompts, completions, **kwargs):
    """1.0 when the rollout's final message ends with the sorted numbers
    (the task's last instruction, the same rule eval uses), else 0.0;
    None (ignored by TRL) for tasks other than quicksort.

    The environment reward only sees the workspace. Without this term,
    16 GRPO steps learned to skip reading qsort/sorted.txt (saving the
    0.01 step penalty) and with it the sorted answer: files 21/24, final
    answer 0/24 at T=1.0, against 17/24 for the SFT model."""
    rewards = []
    for prompt, completion in zip(prompts, completions):
        user = next((_text(m.get("content")) for m in prompt if m.get("role") == "user"), "")
        match = NUMBERS_RE.search(user)
        if not match:
            rewards.append(None)
            continue
        final = ""
        for m in reversed(completion or []):
            if m.get("role") == "assistant":
                final = "" if m.get("tool_calls") else _text(m.get("content"))
                break
        rewards.append(1.0 if final_answer_ok(final, match.group(1)) else 0.0)
    return rewards


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Agentic GRPO demo (harness in the loop).")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output-dir", default="outputs/agentic-run1")
    p.add_argument("--tasks", default="all",
                   help="'all', 'quicksort-train' (one row per training variant), or comma-separated task ids")
    p.add_argument("--repeat", type=int, default=1, help="repeat each task row this many times")
    p.add_argument("--max-steps", type=int, default=4)
    p.add_argument("--num-generations", type=int, default=2)
    p.add_argument("--per-device-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    # 1024, not 192: TRL counts tool-result tokens against this
    # budget, so a small cap makes every rollout "overlong" after the
    # first tool call and the loop rolls back and exits (seen in the
    # first smoke run: reads only, reward 0.38, one turn).
    # 2048: the teacher's whole quicksort episode is 857 completion
    # tokens (tool results included), so 1024 cut off many rollouts.
    p.add_argument("--max-completion-length", type=int, default=2048)
    p.add_argument("--max-tool-iterations", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    # KL to the starting policy (the SFT model when --model is the merged
    # SFT checkpoint); with LoRA, TRL computes it with the adapter off.
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--gradient-checkpointing", action="store_true",
                   help="recompute activations in backward: less memory, slower")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_dataset(task_ids, repeat):
    chosen = []
    for tid in task_ids:
        if tid == "all":
            chosen += all_tasks()
        elif tid == "quicksort-train":
            # One environment per training variant, so the verifier checks
            # each rollout against the numbers its own prompt asked for.
            chosen += [qsort_task(numbers, task_id=f"quicksort-{i:02d}")
                       for i, (numbers, _) in enumerate(TRAIN_VARIANTS)]
        else:
            chosen.append(get_task(tid))
    rows = []
    for task in chosen:
        for _ in range(repeat):
            # Same system prompt and message layout as eval and SFT
            # (chat_format); TRL renders it with the env's tools.
            rows.append({"prompt": ChatFormat.prompt_messages(task.prompt), "environment": task.id})
    return rows, chosen


def main() -> None:
    args = parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={device} model={args.model} tasks={args.tasks} steps={args.max_steps}")
    t0 = time.time()

    task_ids = ["all"] if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    rows, chosen = build_dataset(task_ids, args.repeat)
    train_ds = Dataset.from_list(rows)
    print(f"dataset rows: {len(train_ds)} tasks: {[t.id for t in chosen]}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Fail before training if TRL would build different tokens from the
    # format SFT and eval use.
    self_check(tokenizer)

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
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    factories = {
        task.id: (lambda t=task: HarnessEnv(t)) for task in chosen
    }

    config = GRPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_tool_calling_iterations=args.max_tool_iterations,
        temperature=args.temperature,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        logging_steps=1,
        save_steps=args.max_steps,
        save_total_limit=1,
        bf16=False,
        fp16=False,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        use_vllm=False,
        chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS),
        loss_type="dapo",
        beta=args.beta,
        seed=args.seed,
        data_seed=args.seed,
        log_completions=True,
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = GRPOTrainer(
        model=model,
        # The environment's get_reward (workspace state) is added by TRL;
        # final_answer_reward adds the part of the task the workspace
        # cannot show. Both weigh 1.0.
        reward_funcs=[final_answer_reward],
        args=config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        environment_factory=factories,
    )
    trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "training_log.jsonl"), "w") as f:
        for entry in trainer.state.log_history:
            f.write(json.dumps(entry, default=str) + "\n")
    with open(os.path.join(args.output_dir, "run_info.json"), "w") as f:
        json.dump(
            {
                "model": args.model,
                "device": device,
                "tasks": [t.id for t in chosen],
                "max_steps": args.max_steps,
                "num_generations": args.num_generations,
                "learning_rate": args.learning_rate,
                "beta": args.beta,
                "max_completion_length": args.max_completion_length,
                "seconds": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )
    print(f"saved adapter to {args.output_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

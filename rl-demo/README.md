# rl-demo: agentic GRPO on a Mac

The only training loop in this directory is the harness-in-the-loop
one in `agentic/` (see `agentic/README.md`): a Python mirror of
wombat's task shape, TRL GRPO with `environment_factory`, tools,
workspace state and verifier rewards. The earlier GSM8K math demo
(`train_grpo.py`, `eval.py`, `data.py`, `rewards.py` and its outputs)
has been removed.

## What lives here

- `agentic/` — tasks, the `HarnessEnv` tool environment, the GRPO
  training entry point, Modelfiles and its README.
- `merge_adapter.py` — merge a LoRA adapter into base weights (or
  snapshot the base), for the Ollama bridge. See
  `agentic/README.md` for the bridge steps.
- `tools/convert_hf_to_gguf.py` — vendored llama.cpp converter used
  by the bridge.
- `outputs/` — gitignored artifacts: agentic adapters, merged
  checkpoints and GGUF files, harness eval reports.
- `cmd/eval-e2e` (repo root, Go) — the separate harness evaluation
  runner that talks to a live wombatd; it is not part of this
  directory.

## Setup

The environment lives in this directory (`.venv`), never in `/tmp`:

```bash
cd rl-demo
uv sync
```

Tested versions: torch 2.15.0, transformers 5.24.1, trl 1.19.0,
Python 3.12, macOS arm64, MPS available. `uv sync` resolves the
`pyproject.toml` constraints; if it picks newer majors, re-check the
TRL `GRPOConfig` field names before training.

"""One chat format for SFT data, evaluation and GRPO.

SFT v1/v2 trained on text the model never sees when it runs: every
example had a doubled ``<|im_start|>assistant`` header, no system
prompt, no tool list, and the teacher's absolute paths. To keep that
from happening again, everything that turns an episode into tokens
goes through this module, and ``self_check`` compares it with TRL's own
code paths.

The format is TRL's multi-turn rollout format (TRL 1.19,
``GRPOTrainer`` with ``environment_factory``):

- prompt: system + tool schemas + user, rendered once with
  ``add_generation_prompt=True`` and ``enable_thinking=False``, with
  the prefix-preserving training chat template TRL uses for Qwen3;
- each assistant turn: the generated tokens up to and including
  ``<|im_end|>``;
- each batch of tool results: the suffix TRL's
  ``_get_tool_suffix_ids`` computes (tool responses plus the next
  assistant header).

Earlier turns are never re-rendered, so what the model generated is
exactly what it sees in later turns, in SFT, eval and GRPO alike.
``rollout`` is the single episode loop: eval drives it with model
sampling, and build_sft_dataset.py drives it with the teacher's
tokens, so every training example is literally what eval would build.
"""

from __future__ import annotations

import inspect
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers.utils import get_json_schema
from trl.chat_template_utils import (
    add_response_schema,
    get_training_chat_template,
    is_chat_template_prefix_preserving,
    parse_response,
)

from env import HarnessEnv
from tasks import qsort_task

SYSTEM = (
    "You are a coding agent working in a workspace. "
    "Use the provided tools to read files, edit them, and run commands. "
    "Work step by step and check your work by running the tests. "
    "When you are done, reply with plain text and no tool call, "
    "summarizing what you changed."
)
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
TOOL_NAMES = ("read_file", "run_command", "write_file")


def tool_methods(env: HarnessEnv) -> list:
    """The environment's tools exactly as TRL collects them: public
    methods other than reset/get_reward, in inspect.getmembers order."""
    methods = []
    for name, _ in inspect.getmembers(type(env), predicate=inspect.isfunction):
        if name in ("reset", "get_reward") or name.startswith("_"):
            continue
        methods.append(getattr(env, name))
    return methods


def tool_schemas() -> list[dict]:
    """JSON schemas for the tools, from the same get_json_schema call
    apply_chat_template applies when TRL passes the bound methods."""
    env = HarnessEnv(qsort_task("1 2 3"))  # no workspace until reset()
    return [get_json_schema(m) for m in tool_methods(env)]


class ChatFormat:
    """Token-level chat format shared by SFT, eval and GRPO."""

    def __init__(self, tokenizer):
        # GRPOTrainer patches a response schema onto the tokenizer so
        # parse_response can read tool calls; do the same.
        self.tokenizer = add_response_schema(tokenizer)
        self.tools = tool_schemas()
        # Same rule as GRPOTrainer: with tools, a template that is not
        # prefix-preserving is replaced by TRL's training template.
        self.template = (
            None if is_chat_template_prefix_preserving(self.tokenizer)
            else get_training_chat_template(self.tokenizer)
        )
        self.im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos = {self.im_end_id, self.tokenizer.convert_tokens_to_ids("<|endoftext|>")}
        if self.tokenizer.eos_token_id is not None:
            eos.add(self.tokenizer.eos_token_id)
        self.eos_ids = sorted(eos)

    def _render(self, messages, **kwargs) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, chat_template=self.template,
            **CHAT_TEMPLATE_KWARGS, **kwargs,
        )
        return list(ids)

    @staticmethod
    def prompt_messages(task_prompt: str) -> list[dict]:
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt}]

    def prompt_ids(self, task_prompt: str) -> list[int]:
        """System + tool schemas + user, ending with the assistant header."""
        return self._render(self.prompt_messages(task_prompt), tools=self.tools, add_generation_prompt=True)

    def assistant_ids(self, content: str, tool_calls: list | None = None) -> list[int]:
        """Tokens a policy generates for one assistant turn, ending with
        <|im_end|>: a dummy conversation rendered with and without the
        turn, minus the shared prefix (the trick TRL uses for suffixes)."""
        dummy = [{"role": "user", "content": "dummy"}]
        msg = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        prefix = self._render(dummy, add_generation_prompt=True)
        full = self._render(dummy + [msg])
        if full[: len(prefix)] != prefix:
            raise ValueError("assistant turn does not extend the generation prompt")
        ids = full[len(prefix):]
        while ids and ids[-1] != self.im_end_id:
            if self.tokenizer.decode(ids[-1:]).strip():
                raise ValueError("assistant turn does not end with <|im_end|>")
            ids = ids[:-1]  # whitespace the template renders after <|im_end|>
        if not ids or self.im_start_id in ids:
            raise ValueError("assistant turn is empty or contains <|im_start|>")
        return ids

    def tool_suffix_ids(self, tool_messages: list[dict]) -> list[int]:
        """Tool results plus the next assistant header. Mirrors
        GRPOTrainer._get_tool_suffix_ids; self_check compares the two."""
        dummy_calls = [{"type": "function", "function": {"name": tool_messages[0]["name"], "arguments": {}}}]
        dummy = [
            {"role": "user", "content": "dummy"},
            {"role": "assistant", "content": "", "tool_calls": dummy_calls},
        ]
        prefix = self._render(dummy, add_generation_prompt=False)
        full = self._render(dummy + tool_messages, add_generation_prompt=True)
        while not self.tokenizer.decode(prefix[-1:]).strip():
            prefix = prefix[:-1]
        if full[: len(prefix)] != prefix:
            raise ValueError("tool suffix: trimmed prefix is not a prefix of the full ids")
        suffix = full[len(prefix):]
        if suffix and suffix[0] in self.eos_ids:
            suffix = suffix[1:]
        return suffix

    def parse(self, ids: list[int], prefix: list[int]) -> dict:
        """Generated ids -> {"content", "tool_calls"}, with the parser
        GRPOTrainer uses (trl.chat_template_utils.parse_response)."""
        return parse_response(self.tokenizer, ids, prefix=prefix, tools=self.tools)


def serving_template(tokenizer) -> str:
    """The chat template to embed in the GGUF that Ollama serves.

    It is TRL's training template with two edits, so that a request from
    wombat is rendered exactly like the training format: thinking is
    always off, and the {% generation %} markers, a transformers-only
    extension that does not change the rendered text, are removed.
    Thinking is forced off rather than defaulted off because Ollama
    passes enable_thinking=true when a request (like wombat's) sends no
    think flag and the model declares thinking support.
    check_serving_template asserts the rendered text is identical to the
    training format whatever enable_thinking is.
    """
    fmt = ChatFormat(tokenizer)
    template = fmt.template or tokenizer.chat_template
    off = "enable_thinking is defined and enable_thinking is false"
    if template.count(off) != 2:
        raise ValueError("unexpected training template: thinking switch not found twice")
    template = template.replace(off, "true")
    for marker in ("{%- generation %}", "{%- endgeneration %}", "{% generation %}", "{% endgeneration %}"):
        template = template.replace(marker, "")
    if "generation %}" in template:
        raise ValueError("a generation marker survived")
    return template


def check_serving_template(tokenizer, conversations: list[tuple[list, list]]) -> None:
    """Assert the serving template renders every conversation exactly
    like the training format (TRL template, enable_thinking=False),
    whether enable_thinking is unset, true or false."""
    fmt = ChatFormat(tokenizer)
    serving = serving_template(tokenizer)
    for messages, tools in conversations:
        for gen in (True, False):
            trained = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=gen,
                chat_template=fmt.template, **CHAT_TEMPLATE_KWARGS)
            for think in ({}, {"enable_thinking": True}, {"enable_thinking": False}):
                served = tokenizer.apply_chat_template(
                    messages, tools=tools, tokenize=False, add_generation_prompt=gen,
                    chat_template=serving, **think)
                if trained != served:
                    raise AssertionError(f"serving template renders differently with {think or 'no flag'}")


def call_tool(env: HarnessEnv, name: str, arguments) -> str:
    """Execute one tool call the way GRPOTrainer does: unknown tools and
    exceptions become an {"error": ...} result instead of crashing."""
    try:
        if name not in TOOL_NAMES:
            raise ValueError(f"Tool {name} not found.")
        result = getattr(env, name)(**(arguments or {}))
    except Exception as exc:  # noqa: BLE001 - mirrors TRL's tool loop
        result = {"error": str(exc)}
    return result if isinstance(result, list) else str(result)


def rollout(fmt: ChatFormat, env: HarnessEnv, task_prompt: str, generate, max_turns: int = 8) -> dict:
    """Run one episode in the shared format.

    generate(ids) returns the policy's tokens for one turn; generation
    should stop at an EOS id, and anything after the first EOS is
    dropped here, as TRL does. Returns the full token ids, a mask that
    is 1 exactly on generated tokens, the transcript, the final answer
    and why the episode ended ("answer", "truncated" or "max_turns").
    """
    ids = fmt.prompt_ids(task_prompt)
    mask = [0] * len(ids)
    transcript, tool_names = [], []
    final_answer, ended = "", "max_turns"
    for _ in range(max_turns):
        new = list(generate(ids))
        cut = next((i for i, t in enumerate(new) if t in fmt.eos_ids), None)
        truncated = cut is None
        if cut is not None:
            new = new[: cut + 1]
        parsed = fmt.parse(new, prefix=ids) if new else {}
        ids, mask = ids + new, mask + [1] * len(new)
        transcript.append({"role": "assistant", "text": fmt.tokenizer.decode(new)})
        calls = (parsed.get("tool_calls") or []) if not truncated else []
        if not calls:
            final_answer = parsed.get("content") or ""
            ended = "truncated" if truncated else "answer"
            break
        tool_messages = []
        for call in calls:
            fn = call.get("function", {}) if isinstance(call, dict) else {}
            name, args = fn.get("name", ""), fn.get("arguments") or {}
            content = call_tool(env, name, args)
            tool_names.append(name)
            tool_messages.append({"role": "tool", "name": name, "content": content})
            transcript.append({"role": "tool", "name": name, "arguments": args, "content": content})
        suffix = fmt.tool_suffix_ids(tool_messages)
        ids, mask = ids + suffix, mask + [0] * len(suffix)
    return {
        "ids": ids,
        "mask": mask,
        "transcript": transcript,
        "tool_names": tool_names,
        "final_answer": final_answer,
        "ended": ended,
    }


def self_check(tokenizer) -> None:
    """Assert this module builds the same tokens as TRL's GRPO loop."""
    from trl import GRPOTrainer

    fmt = ChatFormat(tokenizer)
    names = tuple(s["function"]["name"] for s in fmt.tools)
    assert names == TOOL_NAMES, f"tool list differs from the expected one: {names}"

    # 1. Prompt: GRPOTrainer renders each prompt with the bound methods.
    env = HarnessEnv(qsort_task("5 -1 5 3 2 9 8 7 6 4"))
    task_prompt = env.task.prompt
    trl_prompt = fmt.tokenizer.apply_chat_template(
        fmt.prompt_messages(task_prompt), tools=tool_methods(env), chat_template=fmt.template,
        add_generation_prompt=True, tokenize=True, return_dict=True, **CHAT_TEMPLATE_KWARGS,
    )["input_ids"]
    assert list(trl_prompt) == fmt.prompt_ids(task_prompt), "prompt ids differ from GRPOTrainer's"

    # 2. Tool suffix: call GRPOTrainer's own method on a stand-in self.
    stand_in = SimpleNamespace(
        processing_class=fmt.tokenizer, _tokenizer=fmt.tokenizer, chat_template=fmt.template,
        chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS), _is_vlm=False, eos_token_ids=fmt.eos_ids,
    )
    msgs = [{"role": "tool", "name": "run_command", "content": "exit=0"}]
    assert GRPOTrainer._get_tool_suffix_ids(stand_in, msgs) == fmt.tool_suffix_ids(msgs), "tool suffix differs"

    # 3. Round trip: an assistant turn parses back to the same call.
    call = {"type": "function", "function": {"name": "write_file",
                                             "arguments": {"path": "qsort/a.c", "content": "int main(){}\n"}}}
    a_ids = fmt.assistant_ids("", [call])
    parsed = fmt.parse(a_ids, prefix=fmt.prompt_ids(task_prompt))
    got = parsed["tool_calls"][0]["function"]
    assert got["name"] == "write_file" and got["arguments"] == call["function"]["arguments"], parsed

    # 4. Prefix preservation: one render of the whole episode equals
    #    the incremental concatenation used everywhere else.
    final = {"role": "assistant", "content": "-1\n2"}
    whole = fmt._render(
        fmt.prompt_messages(task_prompt)
        + [{"role": "assistant", "content": "", "tool_calls": [call]}]
        + [{"role": "tool", "name": "write_file", "content": "Wrote qsort/a.c (13 bytes)."}, final],
        tools=fmt.tools,
    )
    pieces = (fmt.prompt_ids(task_prompt) + a_ids
              + fmt.tool_suffix_ids([{"role": "tool", "name": "write_file", "content": "Wrote qsort/a.c (13 bytes)."}])
              + fmt.assistant_ids(final["content"]))
    assert whole[: len(pieces)] == pieces, "incremental episode differs from a single render"
    assert not fmt.tokenizer.decode(whole[len(pieces):]).strip(), "single render has extra content"


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    self_check(tok)
    fmt = ChatFormat(tok)
    print("chat_format self_check passed")
    print("tools:", [s["function"]["name"] for s in fmt.tools])
    print("prompt tail:", repr(tok.decode(fmt.prompt_ids("TASK"))[-160:]))

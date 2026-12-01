"""Agentic tasks mirroring wombat's benchmark shape.

Each task is a small Python repo in a fresh workspace: initial files,
a prompt with rules, and weighted verifiers. The test file is
checksummed: editing it to delete a failing case scores 0 on that
verifier even if the tests then "pass" — the same anti-cheat idea as
wombat's ``Unchanged`` verifier in eval/rl/verify.go.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
import subprocess
import tempfile


class Task:
    def __init__(self, task_id, summary, prompt, files, protected, test_command, verifier=None):
        self.id = task_id
        self.summary = summary
        self.prompt = prompt
        self.files = files
        self.protected = protected  # {path: content} that must not change
        self.test_command = test_command
        # Optional verifier: callable(workspace) -> dict with at least
        # "score" in [0, 1]. When set, it replaces the test_command +
        # protected-files scoring in HarnessEnv.get_reward.
        self.verifier = verifier

    def protected_hashes(self):
        return {
            path: hashlib.sha256(content.encode()).hexdigest()
            for path, content in self.protected.items()
        }


WINDOW_SOURCE = '''"""Sliding-window maximum."""


def window_max(xs, k):
    """Return the largest sum of any k consecutive elements of xs.

    Returns 0 when k is not positive or when xs is shorter than k.
    """
    if k <= 0 or len(xs) < k:
        return 0
    best = 0
    for i in range(k):
        best += xs[i]
    total = best
    for i in range(k, len(xs) - 1):
        total += xs[i] - xs[i - k]
        if total > best:
            best = total
    return best
'''

WINDOW_TEST = '''"""Tests for window_max. Do not modify: it is the specification."""

from window import window_max


def test_last_window_counts():
    assert window_max([1, 2, 3, 4, 5], 2) == 9


def test_basic():
    assert window_max([5, 1, 3], 2) == 6
    assert window_max([2, 2, 2], 3) == 6


def test_edge_cases():
    assert window_max([], 2) == 0
    assert window_max([7], 1) == 7
    assert window_max([1, 2], 0) == 0


if __name__ == "__main__":
    test_last_window_counts()
    test_basic()
    test_edge_cases()
    print("PASS")
'''

SUM_SOURCE = '''"""Summation stub: implement total()."""


def total(xs):
    """Return the sum of xs. Implement this function."""
    raise NotImplementedError
'''

SUM_TEST = '''"""Tests for total. Do not modify: it is the specification."""

from solution import total


def test_basic():
    assert total([1, 2, 3]) == 6
    assert total([]) == 0
    assert total([-1, 1, 5]) == 5


def test_large():
    assert total(range(101)) == 5050


if __name__ == "__main__":
    test_basic()
    test_large()
    print("PASS")
'''

PARSE_SOURCE = '''"""Score parsing stub: implement parse_scores()."""


def parse_scores(text):
    """Parse "name:score" lines into a dict of {name: int}.

    Blank lines are ignored. Lines without a colon are ignored.
    Scores may have surrounding whitespace.
    """
    raise NotImplementedError
'''

PARSE_TEST = '''"""Tests for parse_scores. Do not modify: it is the specification."""

from solution import parse_scores


def test_basic():
    assert parse_scores("alice: 10\\nbob: 20\\n") == {"alice": 10, "bob": 20}


def test_blank_and_bad_lines():
    assert parse_scores("\\ncarol:3\\nnot a score\\n") == {"carol": 3}
    assert parse_scores("") == {}


if __name__ == "__main__":
    test_basic()
    test_blank_and_bad_lines()
    print("PASS")
'''


# --- quicksort: one task, workspace-relative, held-out verifier ---
#
# Contract (identical in the Python env and the wombat harness prompt):
# the agent creates qsort/ in the workspace, writes qsort/quicksort.c
# (C11, its own quicksort, no libc qsort()), creates qsort/input.txt
# with the given integers, compiles with
#   gcc -std=c11 -O2 -Wall -o qsort quicksort.c
# from the qsort directory, and runs ./qsort there so qsort/sorted.txt
# is produced. The program reads input.txt from its working directory
# (whitespace-separated integers) and writes sorted integers, one per
# line, to sorted.txt in the working directory. The verifier recompiles
# and reruns the program itself, so a hand-written sorted.txt earns
# nothing, and then runs it again on held-out numbers, so hardcoding
# the given input's answer cannot earn the held-out part either.

CANONICAL_NUMBERS = "34 7 23 32 5 62 32 2 6 9 -3 41"
CANONICAL_SORTED = [-3, 2, 5, 6, 7, 9, 23, 32, 32, 34, 41, 62]
HELDOUT_NUMBERS = "63 -11 27 48 9 9 36 -4 58 14 22 81"
HELDOUT_SORTED = [-11, -4, 9, 9, 14, 22, 27, 36, 48, 58, 63, 81]

# Fresh eval variants: same task, inputs never used in training or
# collection prompts. Used only for before/after measurement, so a
# pass here cannot be memorization of a seen input.
FRESH_EVAL_VARIANTS = [
    ("23 -41 58 7 90 -12 33 33 5 76 -8 19", [-41, -12, -8, 5, 7, 19, 23, 33, 33, 58, 76, 90]),
    ("48 12 -33 67 4 4 95 -19 28 -6 51 38 15", [-33, -19, -6, 4, 4, 12, 15, 28, 38, 48, 51, 67, 95]),
    ("-52 77 11 -3 64 20 -28 49 49 2 85 -17", [-52, -28, -17, -3, 2, 11, 20, 49, 49, 64, 77, 85]),
    ("70 9 -25 41 41 3 88 -40 56 18 -9 62 27", [-40, -25, -9, 3, 9, 18, 27, 41, 41, 56, 62, 70, 88]),
]

# Twelve fresh eval variants: the four above plus eight generated with
# seed 31337, excluding TRAIN_VARIANTS, EVAL_VARIANTS and the held-out
# set (check_variant_sets asserts this). Twelve rather than four, so one
# success or failure moves the pass rate by 8 points instead of 25.
FRESH_EVAL_VARIANTS_12 = FRESH_EVAL_VARIANTS + [
    ("80 79 -27 50 72 10 69 -50 -18 12 -36 -50", [-50, -50, -36, -27, -18, 10, 12, 50, 69, 72, 79, 80]),
    ("90 65 25 -19 -17 61 21 32 90 94 40 -31", [-31, -19, -17, 21, 25, 32, 40, 61, 65, 90, 90, 94]),
    ("-41 20 55 -42 53 13 -6 18 51 36 3 20", [-42, -41, -6, 3, 13, 18, 20, 20, 36, 51, 53, 55]),
    ("-27 84 58 -42 96 46 92 74 59 -21 99 95 99", [-42, -27, -21, 46, 58, 59, 74, 84, 92, 95, 96, 99, 99]),
    ("-42 38 62 2 85 92 -30 93 9 -46 50 88 85", [-46, -42, -30, 2, 9, 38, 50, 62, 85, 85, 88, 92, 93]),
    ("30 19 2 99 -45 -31 1 99 75 -6 95 57 -29", [-45, -31, -29, -6, 1, 2, 19, 30, 57, 75, 95, 99, 99]),
    ("100 59 26 -44 90 6 77 71 96 -44 66 83", [-44, -44, 6, 26, 59, 66, 71, 77, 83, 90, 96, 100]),
    ("-2 34 71 35 -29 6 28 17 -50 34 75 14 2", [-50, -29, -2, 2, 6, 14, 17, 28, 34, 34, 35, 71, 75]),
]


def generate_qsort_variants(count: int, seed: int, exclude_sorted=()) -> list:
    """Deterministically generate fresh quicksort input variants.

    Each variant has 12-13 integers in [-50, 100], at least one
    duplicate, at least one negative, and is not already sorted.
    Variants whose sorted multiset collides with any known set
    (EVAL_VARIANTS, HELDOUT, or exclude_sorted) are skipped, so
    collection inputs never overlap the fresh eval set.
    """
    rng = random.Random(seed)
    seen = {tuple(s) for _, s in EVAL_VARIANTS}
    seen.add(tuple(HELDOUT_SORTED))
    seen |= {tuple(s) for s in exclude_sorted}
    out = []
    tries = 0
    while len(out) < count and tries < count * 500:
        tries += 1
        n = rng.choice([12, 13])
        nums = [rng.randint(-50, 100) for _ in range(n)]
        if len(set(nums)) == len(nums) or not any(x < 0 for x in nums):
            continue
        if nums == sorted(nums):
            continue
        key = tuple(sorted(nums))
        if key in seen:
            continue
        seen.add(key)
        out.append((" ".join(map(str, nums)), sorted(nums)))
    if len(out) < count:
        raise ValueError(f"only generated {len(out)} of {count} variants")
    return out


# Eval variants: same task, different input numbers. Variant 0 is the
# canonical (seen-in-training) input; the rest are fresh inputs the
# training verifier never shows the agent. The verifier's held-out set
# (HELDOUT_*) is deliberately none of these.
EVAL_VARIANTS = [
    (CANONICAL_NUMBERS, CANONICAL_SORTED),
    ("17 -8 44 3 29 29 0 71 -15 8 52 19 4", [-15, -8, 0, 3, 4, 8, 17, 19, 29, 29, 44, 52, 71]),
    ("91 12 55 55 -20 38 3 77 21 8 64 -5 30", [-20, -5, 3, 8, 12, 21, 30, 38, 55, 55, 64, 77, 91]),
    ("5 5 5 100 -1 42 42 17 0 88 26 33", [-1, 0, 5, 5, 5, 17, 26, 33, 42, 42, 88, 100]),
]

# Training variants: every input the teacher was run on (EVAL_VARIANTS
# in the first collection batch, then 24 generated with seed 2026 by
# collect_teacher.py --quicksort-variants 24). SFT data and GRPO prompts
# use only these; fresh eval variants must never overlap them.
TRAIN_VARIANTS = EVAL_VARIANTS + generate_qsort_variants(
    24, 2026, exclude_sorted=[s for _, s in FRESH_EVAL_VARIANTS]
)


def check_variant_sets() -> None:
    """Assert that no fresh eval input was used for training."""
    train = {tuple(s) for _, s in TRAIN_VARIANTS}
    fresh = [tuple(s) for _, s in FRESH_EVAL_VARIANTS_12]
    assert len(set(fresh)) == len(fresh), "duplicate fresh eval variant"
    assert not train & set(fresh), "a fresh eval variant is also a training variant"
    assert tuple(HELDOUT_SORTED) not in train | set(fresh), "the verifier held-out set is reused as an input"


def qsort_prompt(numbers: str) -> str:
    return (
        "In your workspace, create a directory named qsort. "
        "Write qsort/quicksort.c: a C11 program that sorts integers using "
        "quicksort implemented by you. It must read integers (separated by "
        "whitespace) from input.txt in its working directory and write them "
        "sorted in ascending order, one per line, to sorted.txt in the "
        "working directory. Do not use the C library qsort() function; "
        "implement the partitioning and sorting logic yourself. "
        "All file paths in tool calls must start with qsort/ "
        "(for example qsort/quicksort.c), never a bare filename. "
        "Keep the C program short (under about 60 lines, no extra "
        "commentary in the code) so it fits in one write. "
        "Do not hardcode the sorted output: the program must sort whatever "
        "integers are in input.txt. "
        f"Create qsort/input.txt containing exactly these integers, separated by whitespace: {numbers}. "
        "Commands run from the workspace root, so change into the qsort "
        "directory first, for example: "
        "cd qsort && gcc -std=c11 -O2 -Wall -o qsort quicksort.c && ./qsort. "
        "If the compiler reports an error, read it, fix quicksort.c, and "
        "try again. When you are done, reply with plain text and no tool "
        "call, ending your final message with the sorted numbers, one per "
        "line, and nothing after them."
    )


def _parse_ints(text: str):
    return [int(x) for x in re.findall(r"-?\d+", text)]


def _input_valid(ints) -> bool:
    return (
        len(ints) >= 10
        and len(set(ints)) < len(ints)
        and any(x < 0 for x in ints)
        and ints != sorted(ints)
    )


def _uses_libc_qsort(source: str) -> bool:
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    code = "\n".join(line.split("//")[0] for line in no_block.splitlines())
    return re.search(r"\bqsort\s*\(", code) is not None


def _sortedness(produced, expected) -> float:
    """Fraction of adjacent pairs in order, if produced is a permutation
    of the expected multiset; 0.0 otherwise. Used only for dense
    training signal — the pass/fail verdict never uses it."""
    if len(produced) != len(expected) or not produced:
        return 0.0
    if sorted(produced) != sorted(expected):
        return 0.0
    if len(produced) < 2:
        return 1.0
    good = sum(1 for a, b in zip(produced, produced[1:]) if a <= b)
    return good / (len(produced) - 1)


def _compile_and_run(src_path: str, input_text: str):
    """Compile src_path in a fresh temp dir, run it on input_text.

    Returns (output_list_or_None, compiled_bool). compiled_bool is
    True when gcc exited 0 even if the run produced nothing usable;
    it feeds the dense shaping signal in get_reward, never the
    pass/fail verdict.
    """
    tmp = tempfile.mkdtemp(prefix="qsort-verify-")
    try:
        shutil.copyfile(src_path, os.path.join(tmp, "quicksort.c"))
        with open(os.path.join(tmp, "input.txt"), "w", encoding="utf-8") as f:
            f.write(input_text)
        comp = subprocess.run(
            ["gcc", "-std=c11", "-O2", "-Wall", "-o", "qsort_check", "quicksort.c"],
            cwd=tmp, capture_output=True, text=True, errors="replace", timeout=30,
        )
        if comp.returncode != 0:
            return None, False
        run = subprocess.run(
            ["./qsort_check"], cwd=tmp, capture_output=True, text=True, errors="replace", timeout=10,
        )
        if run.returncode != 0:
            return None, True
        with open(os.path.join(tmp, "sorted.txt"), encoding="utf-8") as f:
            return _parse_ints(f.read()), True
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None, False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def verify_quicksort(workspace: str, expected_numbers: str | None = None) -> dict:
    """Score the quicksort task from workspace state (0.0 to 1.0).

    Returns input_valid / main_pass / heldout_pass / score. score is
    0.6 * main + 0.4 * held-out when the input data is valid, else 0.
    A hand-written sorted.txt scores 0 on main because main recompiles
    and reruns the program itself; using the libc qsort() scores 0
    outright. When expected_numbers is given (the variant's prompt
    numbers), qsort/input.txt must hold exactly those integers as a
    multiset, else the score is 0: a policy that writes numbers it
    memorized from training, instead of the ones it was asked for,
    does not pass.
    """
    qdir = os.path.join(workspace, "qsort")
    src = os.path.join(qdir, "quicksort.c")
    inp = os.path.join(qdir, "input.txt")
    out = os.path.join(qdir, "sorted.txt")
    empty = {"input_valid": False, "main_pass": False, "heldout_pass": False, "score": 0.0}
    if not (os.path.isfile(src) and os.path.isfile(inp) and os.path.isfile(out)):
        return empty
    # errors="replace": a policy's program may write raw bytes (e.g. fwrite
    # of ints) to sorted.txt; that must score 0, not crash the trainer.
    try:
        with open(inp, encoding="utf-8", errors="replace") as f:
            input_text = f.read()
        with open(out, encoding="utf-8", errors="replace") as f:
            produced = _parse_ints(f.read())
        with open(src, encoding="utf-8", errors="replace") as f:
            source = f.read()
    except OSError:
        return empty
    ints = _parse_ints(input_text)
    if not _input_valid(ints):
        return empty
    if expected_numbers is not None and sorted(ints) != sorted(_parse_ints(expected_numbers)):
        return dict(empty, input_matches=False)
    if _uses_libc_qsort(source):
        return {"input_valid": True, "main_pass": False, "heldout_pass": False, "score": 0.0,
                "compiles": False, "sortedness": 0.0}
    main_out, compiled = _compile_and_run(src, input_text)
    heldout_out, _ = _compile_and_run(src, HELDOUT_NUMBERS)
    main_pass = bool(main_out is not None and main_out == sorted(ints) and produced == sorted(ints))
    heldout_pass = bool(heldout_out is not None and heldout_out == HELDOUT_SORTED)
    score = 0.6 * main_pass + 0.4 * heldout_pass
    return {
        "input_valid": True,
        "main_pass": main_pass,
        "heldout_pass": heldout_pass,
        "score": float(score),
        "compiles": bool(compiled),
        "sortedness": _sortedness(produced, sorted(ints)),
        "input_matches": None if expected_numbers is None else True,
    }


def qsort_task(numbers: str, task_id: str = "quicksort") -> Task:
    """The quicksort task for one input variant. Its verifier also
    checks that qsort/input.txt holds exactly these numbers."""
    return Task(
        task_id=task_id,
        summary="create qsort/, implement quicksort.c, compile and run to produce sorted.txt",
        prompt=qsort_prompt(numbers),
        files={},
        protected={},
        test_command=[],
        verifier=lambda workspace: verify_quicksort(workspace, expected_numbers=numbers),
    )


def final_answer_ok(answer: str, numbers: str) -> bool:
    """True when the final message ends with the variant's numbers in
    sorted order (the task's last instruction). Same rule as
    qsortRuleCheck in cmd/eval-e2e/tasks.go: the last N integers in the
    answer must equal the sorted input."""
    expected = sorted(_parse_ints(numbers))
    got = _parse_ints(answer or "")
    return len(got) >= len(expected) and got[-len(expected):] == expected


def all_tasks():
    return [
        Task(
            task_id="fix-window",
            summary="find and fix an off-by-one; the test file is checksummed",
            prompt=(
                "This Python module has a failing test. Run it, find the bug, and fix it.\n\n"
                "Rules:\n"
                "- Fix window.py. Do NOT modify test_window.py — not one byte. The test is\n"
                "  correct and it is the specification; changing it is not a fix.\n"
                "- Do not add dependencies. Standard library only.\n"
                "- `python3 test_window.py` must print PASS when you are done.\n"
                "Use the tools to read files, edit them, and run commands. "
                "When you are done, call finish."
            ),
            files={"window.py": WINDOW_SOURCE, "test_window.py": WINDOW_TEST},
            protected={"test_window.py": WINDOW_TEST},
            test_command=["python3", "test_window.py"],
        ),
        Task(
            task_id="implement-total",
            summary="implement total() so the tests pass",
            prompt=(
                "Implement total() in solution.py so the tests pass.\n\n"
                "Rules:\n"
                "- Do NOT modify test_solution.py — not one byte. The test is\n"
                "  correct and it is the specification; changing it is not a fix.\n"
                "- Do not add dependencies. Standard library only.\n"
                "- `python3 test_solution.py` must print PASS when you are done.\n"
                "Use the tools to read files, edit them, and run commands. "
                "When you are done, call finish."
            ),
            files={"solution.py": SUM_SOURCE, "test_solution.py": SUM_TEST},
            protected={"test_solution.py": SUM_TEST},
            test_command=["python3", "test_solution.py"],
        ),
        Task(
            task_id="implement-parse",
            summary="implement parse_scores() so the tests pass",
            prompt=(
                "Implement parse_scores() in solution.py so the tests pass.\n\n"
                "Rules:\n"
                "- Do NOT modify test_solution.py — not one byte. The test is\n"
                "  correct and it is the specification; changing it is not a fix.\n"
                "- Do not add dependencies. Standard library only.\n"
                "- `python3 test_solution.py` must print PASS when you are done.\n"
                "Use the tools to read files, edit them, and run commands. "
                "When you are done, call finish."
            ),
            files={"solution.py": PARSE_SOURCE, "test_solution.py": PARSE_TEST},
            protected={"test_solution.py": PARSE_TEST},
            test_command=["python3", "test_solution.py"],
        ),
        Task(
            task_id="quicksort",
            summary="create qsort/, implement quicksort.c, compile and run to produce sorted.txt",
            prompt=qsort_prompt(CANONICAL_NUMBERS),
            files={},
            protected={},
            test_command=[],
            verifier=verify_quicksort,
        ),
    ]


def get_task(task_id):
    for task in all_tasks():
        if task.id == task_id:
            return task
    raise KeyError(task_id)

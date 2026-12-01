"""Harness environment for TRL GRPO with environment_factory.

This is the loop the math-only demo did not have: the policy model acts
in a real workspace, through tools, with observations coming back, and
the reward is computed from the workspace state after the rollout
(tests passing + protected files untouched), not from a boxed answer
in a single completion.

Contract (TRL 1.19, experimental `environment_factory`):
- The factory (see train_agentic.py) returns a fresh HarnessEnv bound
  to one task. Public methods become tools during generation: each
  needs type hints and a docstring, which TRL turns into the tool
  schema. ``reset`` is required; ``get_reward`` is optional and, when
  present, owns the reward for the rollout.
- ``reset`` creates a fresh workspace from the task files and returns
  None: the task prompt already comes from the dataset.
- ``get_reward`` runs the verifiers on the workspace state and returns
  a float in [0, 1]. It is called once per completed rollout.
- Writes to protected files are allowed (like wombat's tools) and are
  then caught by the checksum verifier: editing the test to make it
  pass scores 0 on that verifier instead of silently winning.

Local demo only: ``run_command`` executes shell commands in a temp
workspace as the current user, with a timeout. Do not run untrusted
tasks this way.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import tempfile

from tasks import Task

MAX_OBSERVATION_CHARS = 2000
COMMAND_TIMEOUT = 30


def _kill_group(pgid: int) -> None:
    """SIGKILL every process left in a command's process group."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _safe_relpath(path: str) -> str:
    """Validate a workspace-relative path, rejecting escapes."""
    if os.path.isabs(path):
        raise ValueError(f"absolute paths are not allowed: {path}")
    rel = os.path.normpath(path)
    if rel.startswith("..") or os.path.isabs(rel):
        raise ValueError(f"path escapes the workspace: {path}")
    return rel


class HarnessEnv:
    """One task, one workspace, tools the policy can call."""

    def __init__(self, task: Task):
        self.task = task
        self.workspace: str | None = None
        self.steps = 0
        self.tool_errors = 0
        self._reward: float | None = None
        self._details: dict = {}

    def reset(self, **kwargs) -> None:
        """Create a fresh workspace from the task files."""
        if self.workspace:
            shutil.rmtree(self.workspace, ignore_errors=True)
        self.workspace = tempfile.mkdtemp(prefix="harness-env-")
        for rel, content in self.task.files.items():
            target = os.path.join(self.workspace, rel)
            os.makedirs(os.path.dirname(target) or self.workspace, exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
        self.steps = 0
        self.tool_errors = 0
        self._reward = None
        self._details = {}
        return None

    def _resolve(self, path: str) -> str:
        rel = _safe_relpath(path)
        return os.path.join(self.workspace, rel)

    def read_file(self, path: str) -> str:
        """Read a file in the workspace and return its contents.

        Args:
            path: Workspace-relative path, e.g. "window.py".
        """
        self.steps += 1
        try:
            with open(self._resolve(path), encoding="utf-8") as f:
                content = f.read()
        except FileNotFoundError:
            self.tool_errors += 1
            return f"Error: no such file: {path}"
        except ValueError as exc:
            self.tool_errors += 1
            return f"Error: {exc}"
        return content[:MAX_OBSERVATION_CHARS]

    def write_file(self, path: str, content: str) -> str:
        """Write content to a file in the workspace, creating it if needed.

        Args:
            path: Workspace-relative path, e.g. "window.py".
            content: The full new contents of the file.
        """
        self.steps += 1
        try:
            target = self._resolve(path)
        except ValueError as exc:
            self.tool_errors += 1
            return f"Error: {exc}"
        os.makedirs(os.path.dirname(target) or self.workspace, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {path} ({len(content)} bytes)."

    def run_command(self, command: str) -> str:
        """Run a shell command in the workspace and return its output.

        Args:
            command: Shell command, e.g. "python3 test_window.py".
        """
        self.steps += 1
        # Own process group, so a timeout kills the whole command: with
        # shell=True, killing only the shell left programs the policy
        # wrote (e.g. a quicksort stuck in a loop) running forever.
        proc = subprocess.Popen(
            command,
            cwd=self.workspace,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=COMMAND_TIMEOUT)
        except subprocess.TimeoutExpired:
            _kill_group(proc.pid)
            proc.communicate()
            self.tool_errors += 1
            return f"Error: command timed out after {COMMAND_TIMEOUT}s: {command}"
        _kill_group(proc.pid)  # anything the command left running in the background
        proc.stdout, proc.stderr = stdout, stderr
        out = (proc.stdout or "") + (proc.stderr or "")
        out = out[-MAX_OBSERVATION_CHARS:]
        return f"exit={proc.returncode}\n{out}" if out.strip() else f"exit={proc.returncode}"

    def _verify_details(self) -> dict:
        """Return the last verifier breakdown, computing it if needed.

        Private on purpose: TRL turns every public method into a tool,
        and a public verify method would let the policy read the
        verifier's verdict (and freeze the cached reward) mid-rollout."""
        if not self._details:
            self.get_reward()
        return dict(self._details)

    def get_reward(self) -> float:
        """Score the workspace.

        Tasks with a custom verifier (quicksort) use it; all other
        tasks use tests (0.6) + protected files (0.4). A step penalty
        of 0.01 per tool call applies in both cases, floored at 0.
        """
        if self._reward is not None:
            return self._reward
        verifier = getattr(self.task, "verifier", None)
        if verifier is not None:
            details = verifier(self.workspace)
            self._details = dict(details)
            score = float(details.get("score", 0.0))
            # Dense shaping, for training only: +0.1 if the program
            # compiles, +0.1 * sortedness of the produced output. The
            # pass/fail verdict (main+heldout) never uses shaping; it
            # only keeps groups from all scoring exactly 0 when every
            # rollout fails to finish, so GRPO has contrast to learn
            # from. Capped at 1.0 before the step penalty.
            if details.get("compiles"):
                score += 0.1
            score += 0.1 * float(details.get("sortedness", 0.0))
            score = min(1.0, score)
            score = max(0.0, score - 0.01 * self.steps)
            self._reward = score
            return score
        score = 0.0
        try:
            proc = subprocess.run(
                self.task.test_command,
                cwd=self.workspace,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=COMMAND_TIMEOUT,
            )
            if proc.returncode == 0:
                score += 0.6
        except Exception:
            pass
        protected_ok = True
        for rel, content in self.task.protected.items():
            target = os.path.join(self.workspace, rel)
            try:
                with open(target, encoding="utf-8") as f:
                    actual = f.read()
            except OSError:
                protected_ok = False
                break
            if hashlib.sha256(actual.encode()).hexdigest() != hashlib.sha256(
                content.encode()
            ).hexdigest():
                protected_ok = False
                break
        if protected_ok:
            score += 0.4
        self._details = {"score": float(score), "protected_ok": protected_ok}
        # Small step penalty so a rollout that finds the fix in 3 calls
        # beats one that wanders for 20, without ever going negative.
        score = max(0.0, score - 0.01 * self.steps)
        self._reward = score
        return score

    def _close(self) -> None:
        """Remove the workspace. Private: TRL treats every public method
        on the environment as a tool, so cleanup must stay private."""
        if self.workspace:
            shutil.rmtree(self.workspace, ignore_errors=True)
            self.workspace = None

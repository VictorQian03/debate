from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class RunnerResult:
    content: str
    exit_code: int
    stderr: str
    rate_limited: bool = False
    rate_limit_message: str = ""


_RATE_LIMIT_MARKERS = (
    "usage_limit_reached",
    "usage limit has been reached",
    "too many requests",
    "rate limit",
    "error=http 429",
    "you've hit your usage limit",
)


def _rate_limit_excerpt(text: str) -> str:
    for line in text.splitlines():
        lowered = line.lower()
        if any(marker in lowered for marker in _RATE_LIMIT_MARKERS):
            return line.strip()
    return text.strip()


class AgentRunner:
    def __init__(
        self,
        command_template: str,
        prompts_dir: Path,
        *,
        dry_run: bool = False,
        timeout_seconds: int = 180,
        prompt_log_mode: str = "files",
        prompt_log_path: Optional[Path] = None,
    ) -> None:
        self._command_template = command_template
        self._prompts_dir = prompts_dir
        self._prompts_dir.mkdir(parents=True, exist_ok=True)
        self._dry_run = dry_run
        self._timeout_seconds = timeout_seconds
        self._prompt_log_mode = prompt_log_mode
        self._prompt_log_path = prompt_log_path

    def run(self, *, prompt: str, prompt_name: str) -> RunnerResult:
        prompt_path = self._prompts_dir / f"{prompt_name}.txt"
        uses_prompt_file = "{prompt_file}" in self._command_template
        if uses_prompt_file or self._prompt_log_mode == "files":
            prompt_path.write_text(prompt, encoding="utf-8")
        if self._prompt_log_mode == "jsonl" and self._prompt_log_path:
            entry = {
                "prompt_name": prompt_name,
                "prompt_path": str(prompt_path) if prompt_path.exists() else "",
                "prompt": prompt,
                "timestamp": datetime.utcnow().isoformat(),
            }
            with self._prompt_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")

        if self._dry_run:
            return RunnerResult(
                content=f"[DRY RUN] {prompt_name} response placeholder.",
                exit_code=0,
                stderr="",
            )

        command = self._command_template.format(prompt_file=str(prompt_path), prompt=prompt)
        args = shlex.split(command)
        stdin_payload: Optional[str] = None
        if (
            "{prompt}" not in self._command_template
            and "{prompt_file}" not in self._command_template
        ):
            stdin_payload = prompt
        if args and Path(args[0]).name == "codex":
            if len(args) > 1 and args[1] == "run":
                args[1] = "exec"
            if len(args) > 1 and args[1] == "exec":
                if "--skip-git-repo-check" not in args and not Path(".git").exists():
                    args.insert(2, "--skip-git-repo-check")
            while "--prompt-file" in args:
                index = args.index("--prompt-file")
                del args[index]
                if index < len(args):
                    del args[index]
                stdin_payload = prompt

        completed = subprocess.run(
            args,
            capture_output=True,
            input=stdin_payload,
            text=True,
            timeout=self._timeout_seconds,
            env=os.environ.copy(),
        )
        content = completed.stdout.strip()
        stderr = completed.stderr.strip()
        if not content and stderr:
            content = stderr
        combined = "\n".join([content, stderr]).lower()
        rate_limited = any(marker in combined for marker in _RATE_LIMIT_MARKERS)
        rate_limit_message = ""
        if rate_limited:
            rate_limit_message = _rate_limit_excerpt(stderr or content)
        return RunnerResult(
            content=content,
            exit_code=completed.returncode,
            stderr=stderr,
            rate_limited=rate_limited,
            rate_limit_message=rate_limit_message,
        )

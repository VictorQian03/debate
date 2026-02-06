from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from .models import Message


class Storage:
    def __init__(self, base_path: Path) -> None:
        self.base_path = base_path
        self.logs_path = base_path / "logs"
        self.transcripts_path = base_path / "transcripts"
        self.coord_path = base_path / "coordination"
        self.judges_path = base_path / "judges"
        self.prompts_path = base_path / "prompts"
        self.context_path = base_path / "context"
        self.context_log_path = self.context_path / "context.jsonl"
        self.logs_path.mkdir(parents=True, exist_ok=True)
        self.transcripts_path.mkdir(parents=True, exist_ok=True)
        self.coord_path.mkdir(parents=True, exist_ok=True)
        self.judges_path.mkdir(parents=True, exist_ok=True)
        self.prompts_path.mkdir(parents=True, exist_ok=True)
        self.context_path.mkdir(parents=True, exist_ok=True)

    def write_session_metadata(self, metadata: Dict[str, object]) -> None:
        path = self.base_path / "session.json"
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def append_message(self, message: Message) -> None:
        if message.kind == "coordination":
            jsonl_path = (
                self.coord_path / f"team_{message.team}_round_{message.round_index:02d}.jsonl"
            )
            md_path = self.coord_path / f"team_{message.team}_round_{message.round_index:02d}.md"
        else:
            jsonl_path = self.logs_path / f"round_{message.round_index:02d}.jsonl"
            md_path = self.transcripts_path / f"round_{message.round_index:02d}.md"

        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message.__dict__) + "\n")

        markdown = self._format_message_markdown(message)
        with md_path.open("a", encoding="utf-8") as handle:
            handle.write(markdown)

    def write_judge_output(
        self, judge_name: str, payload: Dict[str, object], raw_text: str
    ) -> None:
        json_path = self.judges_path / f"{judge_name.lower()}_score.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def write_summary(self, summary_markdown: str) -> None:
        path = self.base_path / "summary.md"
        path.write_text(summary_markdown, encoding="utf-8")

    def append_context_snapshot(self, snapshot: Dict[str, object]) -> None:
        with self.context_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(snapshot) + "\n")

    @staticmethod
    def _format_message_markdown(message: Message) -> str:
        header = (
            f"\n### {message.phase} | {message.speaker}"
            f"{' (' + message.team + ')' if message.team else ''}\n"
        )
        return f"{header}{message.content}\n"

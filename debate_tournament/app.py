from __future__ import annotations

import argparse
import threading
from datetime import datetime
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Footer, Header, Input, Static
from textual.widgets._log import Log

from .config import DEFAULT_CONFIG_PATH, build_session_config
from .models import AgentConfig, JudgeConfig
from .orchestrator import DebateOrchestrator
from .runners import AgentRunner
from .storage import Storage

AGENTS = [
    AgentConfig(name="Harvey", team="Team 1", persona_path="agents/harvey.md"),
    AgentConfig(name="Rachel", team="Team 1", persona_path="agents/rachel.md"),
    AgentConfig(name="Jodie", team="Team 2", persona_path="agents/jodie.md"),
    AgentConfig(name="Mike", team="Team 2", persona_path="agents/mike.md"),
]

JUDGES = [
    JudgeConfig(name="Sam", persona_path="agents/judge_sam.md"),
    JudgeConfig(name="Jeff", persona_path="agents/judge_jeff.md"),
    JudgeConfig(name="Michael", persona_path="agents/judge_michael.md"),
]


class DebateApp(App):
    CSS = """
    Screen {
        layout: vertical;
    }

    #controls {
        height: auto;
        padding: 1 2;
    }

    #topic_input {
        width: 1fr;
    }

    #start_button {
        width: 18;
    }

    #status {
        padding: 0 2;
        height: auto;
    }

    #log {
        height: 1fr;
        border: round $secondary;
        padding: 1;
    }
    """

    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self, config_path: Path, dry_run: bool) -> None:
        super().__init__()
        self.config_path = config_path
        self.dry_run = dry_run
        self.log_widget: Log | None = None
        self.status_widget: Static | None = None
        self.topic_input: Input | None = None
        self.start_button: Button | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="controls"):
            self.topic_input = Input(placeholder="Enter debate topic", id="topic_input")
            yield self.topic_input
            self.start_button = Button("Start Debate", id="start_button")
            yield self.start_button
        self.status_widget = Static("Awaiting topic.", id="status")
        yield self.status_widget
        self.log_widget = Log(id="log")
        yield self.log_widget
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "start_button":
            return
        topic = self.topic_input.value.strip() if self.topic_input else ""
        if not topic:
            self._set_status("Please enter a topic.")
            return
        self._set_status("Starting debate...")
        self._set_controls_enabled(False)
        self.run_worker(lambda: self._run_debate(topic), thread=True, name="debate")

    def _run_debate(self, topic: str) -> None:
        try:
            session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            session = build_session_config(session_id, topic, self.config_path)
            storage = Storage(Path("runs") / session_id)
            runner = AgentRunner(
                session.agent_command_template,
                storage.prompts_path,
                dry_run=self.dry_run,
                prompt_log_mode=session.prompt_log_mode,
                prompt_log_path=storage.prompts_path / "prompts.jsonl",
            )
            orchestrator = DebateOrchestrator(
                session=session,
                agents=AGENTS,
                judges=JUDGES,
                storage=storage,
                runner=runner,
                log=self._log_line,
            )
            result = orchestrator.run()
            if result.abort_reason:
                self._log_line(f"Debate terminated early: {result.abort_reason}")
                self._set_status(
                    f"Terminated early. Completed {result.rounds_completed} rounds. Logs in runs/{session_id}."
                )
            else:
                self._log_line(f"Debate finished. Winner: {result.winner}")
                self._set_status(f"Completed. Winner: {result.winner}. Logs in runs/{session_id}.")
        except Exception as exc:  # noqa: BLE001 - surface run-time failures in UI
            self._log_line(f"[error] {exc}")
            self._set_status("Debate failed. Check logs for details.")
        finally:
            self.call_from_thread(self._set_controls_enabled, True)

    def _log_line(self, line: str) -> None:
        if not self.log_widget:
            return
        self.call_from_thread(self.log_widget.write_line, line)

    def _set_status(self, message: str) -> None:
        if not self.status_widget:
            return
        if self._thread_id is None or self._thread_id == threading.get_ident():
            self.status_widget.update(message)
            return
        self.call_from_thread(self.status_widget.update, message)

    def _set_controls_enabled(self, enabled: bool) -> None:
        if self.topic_input:
            self.topic_input.disabled = not enabled
        if self.start_button:
            self.start_button.disabled = not enabled


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local debate tournament")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config JSON (default: config/default.json)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Use deterministic placeholder outputs"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = DebateApp(config_path=args.config, dry_run=args.dry_run)
    app.run()

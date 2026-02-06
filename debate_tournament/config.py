import json
import os
import random
from pathlib import Path
from typing import Dict, Mapping

from .models import SessionConfig

DEFAULT_CONFIG_PATH = Path("config/default.json")


def load_config(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _int_setting(mapping: Mapping[str, object], key: str, default: int) -> int:
    value = mapping.get(key, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_session_config(session_id: str, topic: str, config_path: Path) -> SessionConfig:
    raw = load_config(config_path)
    agent_command_template = os.environ.get("DEBATE_AGENT_CMD", "")
    if not agent_command_template:
        agent_command_template = str(raw.get("agent_command_template", "")).strip()

    char_limits = raw.get("char_limits", {})
    context_raw = raw.get("context", {})
    prompt_log_mode = str(raw.get("prompt_log_mode", "files")).strip() or "files"
    if not agent_command_template:
        raise ValueError(
            "Agent command template is not set. Configure DEBATE_AGENT_CMD or config/default.json."
        )
    sides = ["Affirmative", "Negative"]
    random.shuffle(sides)
    return SessionConfig(
        session_id=session_id,
        topic=topic,
        agent_command_template=agent_command_template,
        char_limits={k: int(v) for k, v in char_limits.items()},
        sides={"Team 1": sides[0], "Team 2": sides[1]},
        context={
            "mode": str(context_raw.get("mode", "fresh_round")),
            "max_round_recap_chars": _int_setting(context_raw, "max_round_recap_chars", 1200),
            "max_current_round_chars": _int_setting(context_raw, "max_current_round_chars", 3000),
            "max_team_recap_chars": _int_setting(context_raw, "max_team_recap_chars", 800),
        },
        prompt_log_mode=prompt_log_mode,
    )

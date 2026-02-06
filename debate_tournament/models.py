from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass(frozen=True)
class AgentConfig:
    name: str
    team: str
    persona_path: str


@dataclass(frozen=True)
class JudgeConfig:
    name: str
    persona_path: str


@dataclass
class Message:
    session_id: str
    round_index: int
    phase: str
    speaker: str
    team: Optional[str]
    kind: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DebateStep:
    kind: str
    speaker: str
    team: Optional[str]
    prompt_key: str


@dataclass(frozen=True)
class RoundSpec:
    name: str
    steps: List[DebateStep]


@dataclass
class SessionConfig:
    session_id: str
    topic: str
    agent_command_template: str
    char_limits: Dict[str, int]
    sides: Dict[str, str]
    context: Dict[str, object]
    prompt_log_mode: str

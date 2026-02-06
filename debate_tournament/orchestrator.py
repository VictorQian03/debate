from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, List, Optional

from .models import AgentConfig, DebateStep, JudgeConfig, Message, RoundSpec, SessionConfig
from .prompts import (
    build_answer_prompt,
    build_coordination_prompt,
    build_judge_prompt,
    build_question_prompt,
    build_statement_prompt,
    load_persona,
)
from .runners import AgentRunner
from .storage import Storage

TEAM_1 = "Team 1"
TEAM_2 = "Team 2"


@dataclass
class DebateResult:
    winner: str
    judge_payloads: Dict[str, Dict[str, object]]
    abort_reason: Optional[str] = None
    rounds_completed: int = 0


class DebateAbort(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class DebateOrchestrator:
    def __init__(
        self,
        session: SessionConfig,
        agents: List[AgentConfig],
        judges: List[JudgeConfig],
        storage: Storage,
        runner: AgentRunner,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.session = session
        self.agents = {agent.name: agent for agent in agents}
        self.judges = judges
        self.storage = storage
        self.runner = runner
        self.log = log or (lambda _: None)
        self.debate_messages: List[Message] = []
        self.coordination_messages: List[Message] = []
        self.round_recaps: Dict[int, str] = {}
        self.team_recaps: Dict[str, str] = {TEAM_1: "", TEAM_2: ""}
        self.team_recaps_by_round: Dict[int, Dict[str, str]] = {}
        self.round_names: Dict[int, str] = {}
        self._abort_reason: Optional[str] = None
        self._completed_rounds = 0
        self._judge_payloads: Dict[str, Dict[str, object]] = {}

    def run(self) -> DebateResult:
        self.storage.write_session_metadata(
            {
                "session_id": self.session.session_id,
                "topic": self.session.topic,
                "agents": [agent.__dict__ for agent in self.agents.values()],
                "judges": [judge.__dict__ for judge in self.judges],
                "sides": self.session.sides,
            }
        )

        rounds = self._build_rounds()
        try:
            for round_index, round_spec in enumerate(rounds, start=1):
                self.log(f"=== Round {round_index}: {round_spec.name} ===")
                self._run_coordination(round_index, round_spec.name, phase="pre")

                pending_question: Optional[str] = None
                for step in round_spec.steps:
                    if step.kind == "statement":
                        self._run_statement(round_index, round_spec.name, step)
                    elif step.kind == "question":
                        question = self._run_question(round_index, round_spec.name, step)
                        pending_question = question
                    elif step.kind == "answer":
                        self._run_answer(round_index, round_spec.name, step, pending_question or "")
                        pending_question = None

                self._run_coordination(round_index, round_spec.name, phase="post")
                self._finalize_round(round_index, round_spec.name)
                self._completed_rounds = round_index

            self._completed_rounds = len(rounds)
            judge_payloads = self._run_judges()
        except DebateAbort as exc:
            summary = self._build_summary(
                "Aborted",
                self._judge_payloads,
                abort_reason=exc.reason,
                rounds_completed=self._completed_rounds,
            )
            self.storage.write_summary(summary)
            return DebateResult(
                winner="Aborted",
                judge_payloads=self._judge_payloads,
                abort_reason=exc.reason,
                rounds_completed=self._completed_rounds,
            )

        winner = self._determine_winner(judge_payloads)
        summary = self._build_summary(
            winner, judge_payloads, rounds_completed=self._completed_rounds
        )
        self.storage.write_summary(summary)
        return DebateResult(
            winner=winner, judge_payloads=judge_payloads, rounds_completed=self._completed_rounds
        )

    def _build_rounds(self) -> List[RoundSpec]:
        return [
            RoundSpec(
                name="Opening Statements",
                steps=[
                    DebateStep("statement", "Harvey", TEAM_1, "opening_statement"),
                    DebateStep("statement", "Rachel", TEAM_1, "opening_statement"),
                    DebateStep("statement", "Jodie", TEAM_2, "opening_statement"),
                    DebateStep("statement", "Mike", TEAM_2, "opening_statement"),
                ],
            ),
            RoundSpec(
                name="Cross Examination",
                steps=[
                    DebateStep("question", "Harvey", TEAM_1, "cross_exam_question"),
                    DebateStep("answer", "Jodie", TEAM_2, "cross_exam_answer"),
                    DebateStep("question", "Rachel", TEAM_1, "cross_exam_question"),
                    DebateStep("answer", "Mike", TEAM_2, "cross_exam_answer"),
                    DebateStep("question", "Jodie", TEAM_2, "cross_exam_question"),
                    DebateStep("answer", "Harvey", TEAM_1, "cross_exam_answer"),
                    DebateStep("question", "Mike", TEAM_2, "cross_exam_question"),
                    DebateStep("answer", "Rachel", TEAM_1, "cross_exam_answer"),
                ],
            ),
            RoundSpec(
                name="Closing Statements",
                steps=[
                    DebateStep("statement", "Harvey", TEAM_1, "closing_statement"),
                    DebateStep("statement", "Rachel", TEAM_1, "closing_statement"),
                    DebateStep("statement", "Jodie", TEAM_2, "closing_statement"),
                    DebateStep("statement", "Mike", TEAM_2, "closing_statement"),
                ],
            ),
        ]

    def _run_coordination(self, round_index: int, round_name: str, *, phase: str) -> None:
        for team in (TEAM_1, TEAM_2):
            round_recap = self._combined_round_recaps(round_index)
            phase_notes: List[str] = []
            previous_team_notes = self._combined_team_notes(round_index, team)
            if previous_team_notes:
                phase_notes.append(previous_team_notes)
            for agent in self._agents_for_team(team):
                persona = load_persona(agent.persona_path)
                prompt = build_coordination_prompt(
                    persona=persona,
                    topic=self.session.topic,
                    round_name=f"{round_name} ({phase})",
                    side=self._side_for_team(team),
                    char_limit=self.session.char_limits.get("team_coordination", 800),
                    round_recap=round_recap,
                    team_notes="\n".join(phase_notes),
                )
                response = self._run_agent(prompt, f"coord_{round_index:02d}_{phase}_{agent.name}")
                content = self._enforce_limit(
                    response, self.session.char_limits.get("team_coordination", 800)
                )
                message = Message(
                    session_id=self.session.session_id,
                    round_index=round_index,
                    phase=f"Team Coordination ({phase})",
                    speaker=agent.name,
                    team=team,
                    kind="coordination",
                    content=content,
                )
                phase_notes.append(f"{agent.name}: {content}")
                self.coordination_messages.append(message)
                self.storage.append_message(message)
                self.log(f"[{team} coordination] {agent.name}: {content}")

    def _run_statement(self, round_index: int, round_name: str, step: DebateStep) -> None:
        agent = self.agents[step.speaker]
        persona = load_persona(agent.persona_path)
        prompt = build_statement_prompt(
            persona=persona,
            topic=self.session.topic,
            round_name=round_name,
            role=f"{step.team} speaker",
            side=self._side_for_team(step.team),
            char_limit=self.session.char_limits.get(step.prompt_key, 1000),
            context=self._prompt_context(round_index, step.team),
        )
        response = self._run_agent(prompt, f"round{round_index:02d}_{agent.name}_statement")
        self._record_debate_message(round_index, round_name, agent, response, step)

    def _run_question(self, round_index: int, round_name: str, step: DebateStep) -> str:
        agent = self.agents[step.speaker]
        persona = load_persona(agent.persona_path)
        opponent = TEAM_2 if step.team == TEAM_1 else TEAM_1
        prompt = build_question_prompt(
            persona=persona,
            topic=self.session.topic,
            round_name=round_name,
            opponent=opponent,
            side=self._side_for_team(step.team),
            opponent_side=self._side_for_team(opponent),
            char_limit=self.session.char_limits.get(step.prompt_key, 400),
            context=self._prompt_context(round_index, step.team),
        )
        response = self._run_agent(prompt, f"round{round_index:02d}_{agent.name}_question")
        content = self._record_debate_message(round_index, round_name, agent, response, step)
        return content

    def _run_answer(
        self, round_index: int, round_name: str, step: DebateStep, question: str
    ) -> None:
        agent = self.agents[step.speaker]
        persona = load_persona(agent.persona_path)
        prompt = build_answer_prompt(
            persona=persona,
            topic=self.session.topic,
            round_name=round_name,
            question=question,
            side=self._side_for_team(step.team),
            char_limit=self.session.char_limits.get(step.prompt_key, 800),
            context=self._prompt_context(round_index, step.team),
        )
        response = self._run_agent(prompt, f"round{round_index:02d}_{agent.name}_answer")
        self._record_debate_message(round_index, round_name, agent, response, step)

    def _record_debate_message(
        self, round_index: int, round_name: str, agent: AgentConfig, response: str, step: DebateStep
    ) -> str:
        limit = self.session.char_limits.get(step.prompt_key, 1000)
        content = self._enforce_limit(response, limit)
        message = Message(
            session_id=self.session.session_id,
            round_index=round_index,
            phase=round_name,
            speaker=agent.name,
            team=step.team,
            kind="debate",
            content=content,
        )
        self.debate_messages.append(message)
        self.storage.append_message(message)
        self.log(f"[{round_name}] {agent.name}: {content}")
        return content

    def _run_agent(self, prompt: str, prompt_name: str) -> str:
        result = self.runner.run(prompt=prompt, prompt_name=prompt_name)
        if result.rate_limited:
            reason = result.rate_limit_message or "Usage limit reached."
            self._abort(reason)
        if result.exit_code != 0:
            self.log(f"[error] Agent runner exited with {result.exit_code}")
        return result.content

    def _run_judges(self) -> Dict[str, Dict[str, object]]:
        payloads: Dict[str, Dict[str, object]] = {}
        self._judge_payloads = payloads
        transcript = self._transcript_text()
        for judge in self.judges:
            persona = load_persona(judge.persona_path)
            prompt = build_judge_prompt(
                persona=persona,
                topic=self.session.topic,
                transcript=transcript,
                char_limit=self.session.char_limits.get("judge_decision", 1500),
                judge_name=judge.name,
                side_summary=self._side_summary(),
            )
            response = self._run_agent(prompt, f"judge_{judge.name}")
            payload = self._parse_judge_payload(judge.name, response)
            payloads[judge.name] = payload
            self._judge_payloads = payloads
            self.storage.write_judge_output(judge.name, payload, response)
            self.log(f"[judge] {judge.name}: {payload.get('winner', 'Unknown')}")
        return payloads

    def _parse_judge_payload(self, judge_name: str, text: str) -> Dict[str, object]:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                payload = json.loads(match.group(0))
                payload.setdefault("judge", judge_name)
                return payload
            except json.JSONDecodeError:
                pass
        return {"judge": judge_name, "raw_text": text, "winner": "Unknown"}

    def _determine_winner(self, payloads: Dict[str, Dict[str, object]]) -> str:
        votes = {TEAM_1: 0, TEAM_2: 0, "Tie": 0}
        for payload in payloads.values():
            winner = payload.get("winner", "Unknown")
            if winner in votes:
                votes[winner] += 1
        if votes[TEAM_1] > votes[TEAM_2]:
            return TEAM_1
        if votes[TEAM_2] > votes[TEAM_1]:
            return TEAM_2
        return "Tie"

    def _build_summary(
        self,
        winner: str,
        payloads: Dict[str, Dict[str, object]],
        *,
        abort_reason: Optional[str] = None,
        rounds_completed: int = 0,
    ) -> str:
        lines = [
            "# Debate Summary",
            "",
            f"Winner: {winner}",
            f"Sides: {self._side_summary()}",
            f"Rounds completed: {rounds_completed}",
        ]
        if abort_reason:
            lines.append(f"Abort reason: {abort_reason}")
        lines.extend(["", "## Judges"])
        for name, payload in payloads.items():
            lines.append(f"- {name}: {payload.get('winner', 'Unknown')}")
        return "\n".join(lines)

    def _abort(self, reason: str) -> None:
        self._abort_reason = reason
        self.log(f"[abort] {reason}")
        raise DebateAbort(reason)

    def _finalize_round(self, round_index: int, round_name: str) -> None:
        if str(self.session.context.get("mode", "")).lower() != "fresh_round":
            return
        self.round_names[round_index] = round_name
        round_recap = self._build_round_recap(round_index)
        if round_recap:
            self.round_recaps[round_index] = round_recap
        team_recaps: Dict[str, str] = {}
        for team in (TEAM_1, TEAM_2):
            team_recap = self._build_team_recap(round_index, team)
            if team_recap:
                self.team_recaps[team] = team_recap
                self.team_recaps_by_round.setdefault(round_index, {})[team] = team_recap
            team_recaps[team] = self.team_recaps[team]
        self.storage.append_context_snapshot(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "round_index": round_index,
                "round_name": round_name,
                "round_recap": round_recap,
                "team_recaps": team_recaps,
            }
        )

    def _prompt_context(self, round_index: int, team: Optional[str]) -> str:
        mode = str(self.session.context.get("mode", "full_history")).lower()
        if mode == "full_history":
            return self._transcript_text()
        if mode != "fresh_round":
            return self._transcript_text()
        parts: List[str] = []
        previous_recaps = self._combined_round_recaps(round_index)
        if previous_recaps:
            parts.append(f"Prior round recaps:\n{previous_recaps}")
        previous_team_notes = self._combined_team_notes(round_index, team)
        current_team_notes = self._current_team_notes(round_index, team)
        team_notes_sections: List[str] = []
        if previous_team_notes:
            team_notes_sections.append(previous_team_notes)
        if current_team_notes:
            team_notes_sections.append(f"Current round team notes:\n{current_team_notes}")
        if team_notes_sections:
            team_notes_block = "\n\n".join(team_notes_sections)
            parts.append(f"Team coordination notes (private; do not reveal):\n{team_notes_block}")
        current_round = self._round_transcript_text(round_index)
        max_current = self._context_int("max_current_round_chars", 3000)
        current_round = self._trim_tail(current_round, max_current)
        if current_round:
            parts.append(f"Current round transcript so far:\n{current_round}")
        if not parts:
            return "No prior debate context."
        return "\n\n".join(parts).strip()

    def _round_transcript_text(self, round_index: int) -> str:
        return "\n".join(
            f"[{m.phase}] {m.speaker} ({m.team}): {m.content}"
            for m in self.debate_messages
            if m.round_index == round_index
        )

    def _build_round_recap(self, round_index: int) -> str:
        messages = [m for m in self.debate_messages if m.round_index == round_index]
        if not messages:
            return ""
        lines: List[str] = []
        for message in messages:
            snippet = self._snippet(message.content, 200)
            lines.append(f"- {message.speaker} ({message.team}): {snippet}")
        max_chars = self._context_int("max_round_recap_chars", 1200)
        return self._trim_head("\n".join(lines), max_chars)

    def _build_team_recap(self, round_index: int, team: str) -> str:
        messages = [
            m
            for m in self.coordination_messages
            if m.round_index == round_index and m.team == team and "post" in m.phase.lower()
        ]
        if not messages:
            messages = [
                m
                for m in self.coordination_messages
                if m.round_index == round_index and m.team == team
            ]
        if not messages:
            return ""
        lines: List[str] = []
        for message in messages:
            lines.append(f"- {message.speaker}: {message.content}")
        return "\n".join(lines)

    def _combined_round_recaps(self, round_index: int) -> str:
        parts: List[str] = []
        for index in range(1, round_index):
            recap = self.round_recaps.get(index, "")
            if recap:
                name = self.round_names.get(index, f"Round {index}")
                parts.append(f"{name} recap:\n{recap}")
        return "\n\n".join(parts).strip()

    def _combined_team_notes(self, round_index: int, team: Optional[str]) -> str:
        if not team:
            return ""
        parts: List[str] = []
        for index in range(1, round_index):
            recap = self.team_recaps_by_round.get(index, {}).get(team, "")
            if recap:
                name = self.round_names.get(index, f"Round {index}")
                parts.append(f"{name} team notes:\n{recap}")
        return "\n\n".join(parts).strip()

    def _current_team_notes(self, round_index: int, team: Optional[str]) -> str:
        if not team:
            return ""
        lines = [
            f"- {m.speaker}: {m.content}"
            for m in self.coordination_messages
            if m.round_index == round_index and m.team == team
        ]
        return "\n".join(lines).strip()

    def _transcript_text(self) -> str:
        return "\n".join(
            f"[{m.phase}] {m.speaker} ({m.team}): {m.content}" for m in self.debate_messages
        )

    def _context_int(self, key: str, default: int) -> int:
        value = self.session.context.get(key, default)
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _trim_head(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        if max_chars <= 3:
            return text[:max_chars]
        return text[: max_chars - 3] + "..."

    @staticmethod
    def _trim_tail(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        if max_chars <= 3:
            return text[-max_chars:]
        return "..." + text[-(max_chars - 3) :]

    @staticmethod
    def _snippet(text: str, max_chars: int) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= max_chars:
            return normalized
        if max_chars <= 3:
            return normalized[:max_chars]
        return normalized[: max_chars - 3] + "..."

    def _agents_for_team(self, team: str) -> List[AgentConfig]:
        return [agent for agent in self.agents.values() if agent.team == team]

    def _side_for_team(self, team: Optional[str]) -> str:
        if not team:
            return "Unknown"
        return self.session.sides.get(team, "Unknown")

    def _side_summary(self) -> str:
        return ", ".join(f"{team}={side}" for team, side in self.session.sides.items())

    @staticmethod
    def _extract_visible(text: str) -> str:
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if line.strip() == "---":
                remainder = "\n".join(lines[index + 1 :])
                return remainder.lstrip()
        return text.strip()

    @classmethod
    def _enforce_limit(cls, text: str, limit: int) -> str:
        visible = cls._extract_visible(text)
        if limit <= 0:
            return ""
        if len(visible) <= limit:
            return visible
        if limit <= 3:
            return visible[:limit]
        return visible[: limit - 3] + "..."

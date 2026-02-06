# Debate Tournament

Local 2v2 AI debate tournament runner with independent judges, a Textual TUI, and persisted round-by-round logs.

## What it does

- Runs a structured 2-vs-2 cross-examination debate on a user-provided topic.
- Uses four debaters (`Team 1`: Harvey/Rachel, `Team 2`: Jodie/Mike) and three judges (Sam/Jeff/Michael).
- Enforces character limits per turn as hard constraints.
- Persists transcripts, judge outputs, summaries, prompts, and context snapshots for each session.

## Debate format

1. Opening statements
2. Cross examination (question/answer sequence)
3. Closing statements
4. Independent judging and winner selection

Rubric weights:

- 40% substance
- 30% argument quality
- 20% realism
- 10% presentation

## User Quickstart

### Prerequisites

- Python 3.10+
- Codex CLI available on your PATH

### Install

Recommended (`uv`):

```bash
uv sync
```

Compatibility (`pip`):

```bash
pip install -r requirements.txt
```

### Configure agent command

Set the command template used to run debaters and judges.

```bash
export DEBATE_AGENT_CMD='codex exec --skip-git-repo-check -m gpt-5.1-codex-mini -c model_reasoning_effort="high" -'
```

If `DEBATE_AGENT_CMD` is unset, the app falls back to `config/default.json`.

### Run

```bash
python -m debate_tournament
```

Dry run (deterministic placeholder outputs):

```bash
python -m debate_tournament --dry-run
```

## Configuration

Main settings live in `config/default.json`:

- `agent_command_template`: command used to execute each agent turn.
- `prompt_log_mode`: `jsonl` or `files` prompt logging mode.
- `context`: recap and context-window limits.
- `char_limits`: hard cap per debate/judging phase.

## Output structure

Each run is written to `runs/<session_id>/`:

- `session.json`: run metadata.
- `logs/round_XX.jsonl`: debate messages by round.
- `transcripts/round_XX.md`: human-readable debate transcripts.
- `coordination/team_*.jsonl|.md`: same-team coordination notes.
- `judges/*_score.json`: parsed judge payloads.
- `summary.md`: winner and judge summary.
- `prompts/prompts.jsonl`: prompt capture (if enabled).
- `context/context.jsonl`: round and team recap snapshots.

## Repository layout

- `debate_tournament/`: application code (TUI, orchestration, prompts, storage, runners).
- `agents/`: debater and judge persona files.
- `config/`: default runtime configuration.
- `templates/`: prompt file template(s).

## Developer workflow

### Setup

```bash
uv sync --extra dev
```

### Lint and format checks

```bash
uv run ruff format --check .
uv run ruff check .
```

### CI

GitHub Actions runs on `push` and `pull_request` to `main` and enforces:

- `uv sync --extra dev`
- `uv run ruff format --check .`
- `uv run ruff check .`

## Troubleshooting

- Error: `Agent command template is not set`:
  set `DEBATE_AGENT_CMD` or update `config/default.json`.
- Codex rate-limit aborts:
  check terminal output for the extracted rate-limit message and retry later.
- Empty or malformed judge output:
  judge raw text is captured and fallback payloads are persisted in `runs/<session_id>/judges/`.

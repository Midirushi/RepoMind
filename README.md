# RepoMind

> A self-hosted Code Agent framework with deep understanding of local code repositories.

## Overview

RepoMind is an autonomous coding agent designed for local code repositories. It solves key challenges in complex programming tasks: context overflow, multi-step reasoning interruption, uncontrolled tool side effects, and state loss.

## Architecture

```
User Input → Intent Router → Agent Harness → Tool Registry → State & Memory
                ↓                  ↓              ↓              ↓
          Rule Filter        ReAct Loop      4 Core Tools    In-Memory
          SLM Classifier     Pre/Post Hooks  JSON Schema     Vector Store
          LLM ReAct          Reflection      Safety Checks   Checkpoint
                                                      ↓              ↓
                                                Observability   Metrics DB
                                                LLM-as-Judge    FastAPI
```

## Features

### Phase 1 — Core Agent Loop
- **Hybrid Intent Router**: Rule filter + DeepSeek classifier + LLM ReAct fallback
- **Agent Execution Harness**: ReAct loop with Pre/Post hooks and reflection
- **Tool Registry**: 4 core tools with JSON Schema validation and safety checks
  - `read_file`, `grep_search`, `apply_patch`, `run_shell`
- **In-Memory State**: Session management with token budget control

### Phase 2 — Persistence & Memory
- **Checkpoint Persistence**: Redis with auto-fallback to in-memory
- **Vector Memory**: Chroma with local hash embeddings (no network required)
- **Enhanced Safety**: Path restrictions, dangerous command detection, output sanitization

### Phase 3 — Observability & API
- **Trace Logging**: Structured JSON traces with nested spans
- **LLM-as-Judge**: Automated evaluation (correctness, completeness, safety)
- **Metrics Storage**: SQLite with PostgreSQL-compatible interface
- **FastAPI Server**: HTTP endpoints for tasks and session history

## Setup

```bash
# Install dependencies
pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY
```

## Usage

### CLI Mode
```bash
python3 -m agent.main
```

### TUI Mode (Terminal UI)
```bash
python3 -m agent.ui --mode tui
```

Features:
- Real-time step visualization
- Progress bar
- Session history tree
- Keyboard shortcuts (`q` to quit, `Enter` to submit)

### WebUI Mode
```bash
python3 -m agent.ui --mode web
```

Then open `http://localhost:8000` in your browser.

Features:
- Modern dark theme UI
- Real-time streaming of execution steps
- Status indicators
- Progress tracking
- Session history panel

### API Server
```bash
uvicorn agent.api.server:app --reload
```

Then send requests:
```bash
curl -X POST http://localhost:8000/api/v1/tasks \
  -H "Content-Type: application/json" \
  -d '{"user_input": "write a hello world in Python"}'
```

### Unified Launcher
```bash
# Choose UI mode
python3 -m agent.ui --mode [cli|tui|web]
```

## Tech Stack

- Python 3.11+
- DeepSeek API
- FastAPI + Uvicorn
- ChromaDB
- Redis (optional)
- SQLite (default) / PostgreSQL (optional)
- Pydantic v2

## Testing

```bash
pytest -v
```

73 tests covering all modules.

## License

MIT
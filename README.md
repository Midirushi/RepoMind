# RepoMind

> A self-hosted Code Agent framework with deep understanding of local code repositories.

## Overview

RepoMind is an autonomous coding agent designed for local code repositories. It solves key challenges in complex programming tasks: context overflow, multi-step reasoning interruption, uncontrolled tool side effects, and state loss.

## Architecture

```
User Input → Intent Router → Agent Harness → Tool Registry → State Graph
                ↓                  ↓              ↓              ↓
          Rule Filter        ReAct Loop      4 Core Tools    In-Memory
          SLM Classifier     Pre/Post Hooks  JSON Schema     Checkpoint
          LLM ReAct          Reflection      Safety Checks   
```

## Features

- **Hybrid Intent Router**: Rule filter + DeepSeek classifier + LLM ReAct fallback
- **Agent Execution Harness**: ReAct loop with Pre/Post hooks and reflection
- **Tool Registry**: 4 core tools with JSON Schema validation and safety checks
- **In-Memory State**: Session management with token budget control

## Setup

```bash
# Install dependencies
pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY
```

## Usage

```bash
python -m agent.main
```

## Tech Stack

- Python 3.11+
- DeepSeek API
- LangGraph
- Pydantic v2

## Roadmap

### Phase 1 (Current)
- Hybrid Intent Router
- Agent Execution Harness
- Tool Registry (read_file, grep_search, apply_patch, run_shell)
- In-Memory State Management

### Phase 2
- Redis Checkpoint persistence
- Chroma vector memory
- Enhanced Safety Harness

### Phase 3
- Observability with Trace Logging
- LLM-as-Judge evaluation
- PostgreSQL persistence
- FastAPI wrapper

## License

MIT
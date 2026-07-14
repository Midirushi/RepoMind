# Code Agent

A self-hosted Code Agent framework for local code repositories.

## Features

- Hybrid Intent Router (Rule Filter + SLM Classifier + LLM ReAct)
- Agent Execution Harness with Pre/Post Hooks
- Tool Registry with JSON Schema validation
- In-Memory State Graph

## Setup

```bash
# Install dependencies
pip install -e ".[dev]"

# Copy environment file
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
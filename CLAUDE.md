# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A **pairwise evaluation reward agent** demo on the **GDPVal** benchmark. Two agents: a **rollout agent** that samples tasks and generates candidate answers from two different LLMs, and a **judge agent** that compares them blindly using task rubrics.

## Architecture

```
src/gpdval_demo/
├── config.py      # LLMProvider — unified OpenAI + Anthropic client
├── data.py        # Load GDPVal from HuggingFace, filter for simple tasks
├── rollout.py     # Sample tasks, generate answer pairs (model A vs model B)
├── judge.py       # Blinded pairwise comparison using task rubrics
└── pipeline.py    # CLI entry point, orchestrates rollout → judge
```

### Data Flow

```
HuggingFace (openai/gdpval) → data.py (filter ref-free tasks) → rollout.py (generate 2 answers)
    → judge.py (blinded comparison with rubric) → results.json
```

### Key Design Decisions

- **Filter tasks with no reference files** — keeps the demo self-contained, avoids 1.67 GB download
- **Text-based "plan" answers** — GDPVal tasks expect file generation (xlsx/pdf/pptx), but the demo asks LLMs to describe their approach in text instead
- **Blinded, position-randomized judging** — answers presented as "Answer 1" / "Answer 2" with randomized order to avoid position bias
- **`uv` for environment management** — `pyproject.toml` + `uv lock` + `uv sync`

## Setup & Usage

```bash
# Install dependencies
uv sync

# Set API keys
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# Run full pipeline (10 tasks)
uv run gpdval-demo --num-tasks 10 --output results.json

# Quick smoke test
uv run gpdval-demo --num-tasks 3

# Custom models
uv run gpdval-demo --model-a gpt-4o --model-b claude-sonnet-4-20250514 --judge-model gpt-4o

# Resume: skip rollout, re-judge from cache
uv run gpdval-demo --skip-rollout --rollout-cache rollout_cache.json
```

### CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--num-tasks` | 10 | Tasks to sample |
| `--seed` | 42 | Random seed |
| `--output` | `results.json` | Final results file |
| `--model-a` | `gpt-4o-mini` | Model for answer A |
| `--model-b` | `claude-3-haiku-20240307` | Model for answer B |
| `--judge-model` | `gpt-4o` | Model for judging |
| `--temperature` | 0.7 | Generation temperature |
| `--skip-rollout` | off | Reuse rollout cache |
| `--skip-judge` | off | Reuse judge cache |

## GDPVal Dataset

- **HuggingFace:** `openai/gdpval` — single parquet, 220 tasks
- **Official page:** https://epoch.ai/benchmarks/gdpval
- Tasks span 9 sectors, 44 occupations
- Each task has: `prompt`, `rubric_pretty`, `rubric_json`, `reference_files`, `deliverable_files`

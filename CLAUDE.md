# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

GDPVal pairwise evaluation project — benchmark LLMs on a filtered subset of the [GDPVal](https://arxiv.org/abs/2510.04374) dataset. The evaluation uses a **self-built execution environment** (no third-party harness) with **pairwise comparison grading**.

- **Data**: `data/` — GDPVal Gold Subset (parquet + deliverable/reference files), filtered to **24 xlsx-only tasks**
- **Evaluation subset**: only tasks where both `reference_files` and `deliverable_files` are `.xlsx` files (24 out of 220 tasks, covering 7 sectors)

## Key design decisions

1. **No external harness** — we build our own execution sandbox instead of depending on OpenReward
2. **xlsx-only scope** — reference and deliverable files are all `.xlsx`, so `openpyxl` is the only document library needed
3. **Agent = Python code** — the agent produces Python scripts using `openpyxl` to transform input xlsx into output xlsx
4. **Pairwise grading** — submissions from two models are anonymized and compared head-to-head by an LLM judge (A/B/TIE)

## Commands

```bash
# Install dependencies
uv sync

# Run evaluation (ensure API keys are set)
uv run evaluate
```

## Architecture

### Pipeline (2 stages)

```
Task → Agent Execution → Pairwise Grading
```

### 1. Agent Execution (`agent/`)

The agent receives a task (prompt + reference xlsx files) and must produce deliverable xlsx files.

- **Sandbox**: isolated Python process, only `openpyxl` available for xlsx manipulation. No filesystem access, no shell, no network.
- **Interface**: the agent outputs a Python script; the sandbox executes it with reference files mounted read-only and a writable output directory.
- **Constraints**: agent cannot install packages, cannot access the internet, cannot execute shell commands.

### 2. Pairwise Grading (`grading/`)

Two anonymized submissions (model A vs model B) for the same task are sent to an LLM judge.

- **Judge model**: OpenAI API (GPT-5 or equivalent)
- **Verdict**: A, B, or TIE — backed by an explanation
- **Position bias mitigation**: A/B order randomized per comparison
- **Input**: task prompt + rubrics + submission A + submission B + (optional) ground truth deliverable

### Data structure

Tasks loaded from `data/data/train-00000-of-00001.parquet` (HuggingFace `openai/gdpval`, 220 tasks), filtered to xlsx-only:

| Column | Description |
|--------|-------------|
| `task_id` | UUID per task |
| `sector` / `occupation` | High-level category (44 occupations, 9 sectors) |
| `prompt` | Task instruction text |
| `reference_files` | Input `.xlsx` files for the task |
| `deliverable_files` | Expected output `.xlsx` files (ground truth) |
| `rubric_pretty` | Human-readable scoring criteria |
| `rubric_json` | Structured rubric items with weighted scores |

Reference files live in `data/reference_files/<hash>/`; deliverables in `data/deliverable_files/<hash>/`.

### xlsx-only task breakdown (24 tasks)

| Sector | Count | Occupations |
|--------|-------|-------------|
| Wholesale Trade | 10 | Sales Representatives, First-Line Supervisors, Order Clerks |
| Manufacturing | 6 | Production Supervisors, Shipping/Receiving Clerks |
| Professional, Scientific, and Technical Services | 4 | Accountants, IT Managers, Project Management |
| Government | 1 | Compliance Officers |
| Real Estate | 1 | Counter and Rental Clerks |
| Finance and Insurance | 1 | Financial Managers |
| Health Care | 1 | Medical and Health Services Managers |

## Key dependencies

- `openpyxl` — xlsx file manipulation (agent code execution)
- `openai` — OpenAI API for pairwise LLM grading
- `datasets` / `pyarrow` — HuggingFace parquet loading
- `pydantic` — data validation

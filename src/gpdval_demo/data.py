"""GDPVal dataset loading and filtering."""

from __future__ import annotations

import json
import random
from typing import Any

from pydantic import BaseModel


class Task(BaseModel):
    task_id: str
    sector: str
    occupation: str
    prompt: str
    rubric_pretty: str
    rubric_json: list[dict[str, Any]]
    deliverable_files: list[str]


def _parse_rubric_json(raw: str | None) -> list[dict[str, Any]]:
    """Parse rubric_json from dataset (may be None, str, or already parsed)."""
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return []
    if isinstance(raw, list):
        return raw
    return []


def _row_to_task(row: dict[str, Any]) -> Task:
    return Task(
        task_id=row["task_id"],
        sector=row["sector"],
        occupation=row["occupation"],
        prompt=row["prompt"],
        rubric_pretty=row.get("rubric_pretty", ""),
        rubric_json=_parse_rubric_json(row.get("rubric_json")),
        deliverable_files=row.get("deliverable_files", []) or [],
    )


def load_demo_tasks(
    num_tasks: int = 10,
    seed: int = 42,
    *,
    require_no_references: bool = True,
) -> list[Task]:
    """Load GDPVal gold subset and return a filtered sample of simple tasks.

    Args:
        num_tasks: Number of tasks to return.
        seed: Random seed for reproducible sampling.
        require_no_references: If True, only return tasks with no reference files
            (keeps the demo self-contained, avoids downloading 1.67 GB of files).

    Returns:
        List of Task objects sorted by sector/occupation for readability.
    """
    from datasets import load_dataset  # lazy import — heavy dependency

    ds = load_dataset("openai/gdpval", split="train")

    tasks: list[Task] = []
    for row in ds:  # type: ignore[union-attr]
        ref_files = row.get("reference_files", []) or []
        if require_no_references and len(ref_files) > 0:
            continue
        tasks.append(_row_to_task(row))

    if not tasks:
        raise RuntimeError(
            "No tasks matched the filter. "
            "Try require_no_references=False or check the dataset."
        )

    rng = random.Random(seed)
    sampled = rng.sample(tasks, min(num_tasks, len(tasks)))
    sampled.sort(key=lambda t: (t.sector, t.occupation))
    return sampled

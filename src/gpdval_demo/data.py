"""GDPVal dataset loading and filtering — xlsx-only subset."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from pydantic import BaseModel


class Task(BaseModel):
    task_id: str
    sector: str
    occupation: str
    prompt: str
    rubric_pretty: str
    rubric_json: list[dict[str, Any]]
    reference_files: list[str]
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


def _row_to_task(
    row: dict[str, Any],
    ref_files: list[str],
    del_files: list[str],
) -> Task:
    return Task(
        task_id=row["task_id"],
        sector=row["sector"],
        occupation=row["occupation"],
        prompt=row["prompt"],
        rubric_pretty=row.get("rubric_pretty", ""),
        rubric_json=_parse_rubric_json(row.get("rubric_json")),
        reference_files=ref_files,
        deliverable_files=del_files,
    )


def _all_xlsx(files: list[str]) -> bool:
    """Check that all files in the list have .xlsx extension."""
    if not files:
        return False
    return all(f.lower().endswith(".xlsx") for f in files)


def load_xlsx_tasks(
    data_dir: str | Path = "data",
    num_tasks: int | None = None,
    seed: int = 42,
) -> list[Task]:
    """Load GDPVal tasks where both reference and deliverable files are xlsx only.

    Args:
        data_dir: Path to the data directory containing the parquet file
                  and reference_files/deliverable_files subdirs.
        num_tasks: If set, randomly sample this many tasks (with fixed seed).
        seed: Random seed for reproducible sampling.

    Returns:
        List of Task objects sorted by sector/occupation.
    """
    data_dir = Path(data_dir)
    parquet_path = data_dir / "data" / "train-00000-of-00001.parquet"

    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    table = pq.read_table(str(parquet_path))
    df = table.to_pandas()

    tasks: list[Task] = []
    skipped_missing = 0

    for _, row in df.iterrows():
        row_dict = row.to_dict()
        raw_ref = row_dict.get("reference_files")
        raw_del = row_dict.get("deliverable_files")
        ref_files = list(raw_ref) if raw_ref is not None and len(raw_ref) > 0 else []
        del_files = list(raw_del) if raw_del is not None and len(raw_del) > 0 else []

        # Filter: both reference and deliverable files must be xlsx
        if not _all_xlsx(ref_files) or not _all_xlsx(del_files):
            continue

        # Verify local file availability
        all_present = True
        for f in ref_files + del_files:
            if not (data_dir / f).exists():
                all_present = False
                break

        if not all_present:
            skipped_missing += 1
            continue

        tasks.append(_row_to_task(row_dict, ref_files, del_files))

    if not tasks:
        raise RuntimeError(
            "No xlsx-only tasks found with all files present locally. "
            f"Skipped {skipped_missing} tasks due to missing files. "
            "Ensure reference/deliverable files are downloaded."
        )

    if skipped_missing:
        print(f"[data] Skipped {skipped_missing} xlsx tasks due to missing local files.")

    print(f"[data] Loaded {len(tasks)} xlsx-only tasks with all files present.")

    # Sort for readability
    tasks.sort(key=lambda t: (t.sector, t.occupation))

    # Sample if requested
    if num_tasks is not None and num_tasks < len(tasks):
        rng = random.Random(seed)
        tasks = rng.sample(tasks, num_tasks)
        tasks.sort(key=lambda t: (t.sector, t.occupation))
        print(f"[data] Sampled {num_tasks} tasks.")

    return tasks

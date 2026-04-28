"""Agentic rollout — multi-turn LLM agent that produces xlsx deliverables."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from gpdval_demo.config import RUN_PYTHON_TOOL, get_openai_client, run_agentic_loop
from gpdval_demo.data import Task
from gpdval_demo.prompts import ROLLOUT_SYSTEM_PROMPT
from gpdval_demo.sandbox import Sandbox


def _model_slug(model: str) -> str:
    """Sanitize model name for use as a directory name."""
    return re.sub(r"[^a-zA-Z0-9._-]", "_", model)


@dataclass
class RolloutResult:
    task_id: str
    model: str
    success: bool
    final_answer: str
    output_files: dict[str, bytes]
    num_turns: int
    trajectory: list[dict] | None = None
    error: str | None = None
    task: Task | None = None
    reference_files_bytes: dict[str, bytes] = field(default_factory=dict)
    ground_truth_files: dict[str, bytes] = field(default_factory=dict)


def _load_file_bytes(file_path: Path) -> bytes | None:
    """Read a file as bytes, returning None if not found."""
    if file_path.exists():
        with open(file_path, "rb") as f:
            return f.read()
    return None


def _save_task_workspace(
    results_dir: Path,
    task: Task,
    data_dir: Path,
    model: str,
    final_answer: str,
    output_files: dict[str, bytes],
    num_turns: int,
    success: bool,
    error: str | None,
    trajectory: list[dict] | None = None,
):
    """Persist all rollout artifacts into the results directory.

    Writes under ``results_dir/``:
      - task.json           — task metadata
      - reference_files/    — copied input xlsx files
      - ground_truth/       — copied expected output xlsx files
      - output_files/       — generated deliverable xlsx files
      - result.json         — rollout summary
      - trajectory.json     — full conversation trajectory
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # Task metadata
    with open(results_dir / "task.json", "w") as f:
        json.dump({
            "task_id": task.task_id,
            "sector": task.sector,
            "occupation": task.occupation,
            "prompt": task.prompt,
            "rubric_pretty": task.rubric_pretty,
            "rubric_json": task.rubric_json,
            "reference_files": task.reference_files,
            "deliverable_files": task.deliverable_files,
        }, f, indent=2, ensure_ascii=False)

    # Reference files
    ref_dir = results_dir / "reference_files"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for rel_path in task.reference_files:
        src = data_dir / rel_path
        if src.exists():
            shutil.copy2(str(src), str(ref_dir / src.name))

    # Ground truth files
    gt_dir = results_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    for rel_path in task.deliverable_files:
        src = data_dir / rel_path
        if src.exists():
            shutil.copy2(str(src), str(gt_dir / src.name))

    # Output files
    out_dir = results_dir / "output_files"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in output_files.items():
        with open(out_dir / fname, "wb") as f:
            f.write(content)

    # Result summary
    with open(results_dir / "result.json", "w") as f:
        json.dump({
            "task_id": task.task_id,
            "model": model,
            "success": success,
            "final_answer": final_answer,
            "num_turns": num_turns,
            "output_file_count": len(output_files),
            "output_file_names": sorted(output_files.keys()),
            "error": error,
        }, f, indent=2, ensure_ascii=False)

    # Trajectory
    if trajectory:
        with open(results_dir / "trajectory.json", "w") as f:
            json.dump(trajectory, f, indent=2, ensure_ascii=False)


def run_rollout(
    task: Task,
    model: str = "gpt-4o",
    results_dir: str | Path = "results",
    workspace: str | Path = "workspace",
    data_dir: str | Path = "data",
    max_turns: int = 20,
    sandbox_timeout: int = 60,
    verbose: bool = True,
    on_turn: Callable[[int, int], None] | None = None,
) -> RolloutResult:
    """Run an agentic rollout for a single task.

    The LLM receives the task prompt and reference xlsx files, then iteratively
    writes and executes Python code via the run_python tool to produce deliverables.

    Results are persisted under ``results_dir/{task_id[:8]}/{model_slug}/``.
    The sandbox uses ``workspace/`` for temporary execution directories.
    """
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    task_short_id = task.task_id[:8]
    model_dir = _model_slug(model)
    task_results = results_dir / task_short_id / model_dir

    # Sandbox uses workspace/ for temp dirs only
    sandbox_ws = Path(workspace) / f"rollout_{task_short_id}_{model_dir}"
    sandbox_ws.mkdir(parents=True, exist_ok=True)

    # Load reference and ground truth files into memory
    reference_files_bytes: dict[str, bytes] = {}
    for rel_path in task.reference_files:
        content = _load_file_bytes(data_dir / rel_path)
        if content is not None:
            reference_files_bytes[Path(rel_path).name] = content

    ground_truth_files: dict[str, bytes] = {}
    for rel_path in task.deliverable_files:
        content = _load_file_bytes(data_dir / rel_path)
        if content is not None:
            ground_truth_files[Path(rel_path).name] = content

    # Resolve reference file paths for sandbox
    ref_paths = [data_dir / f for f in task.reference_files]

    sandbox = Sandbox(workspace=sandbox_ws, reference_files=ref_paths, timeout=sandbox_timeout)

    # Build prompts
    ref_list = "\n".join(f"  - {f}" for f in task.reference_files)
    del_list = "\n".join(f"  - {f}" for f in task.deliverable_files)

    system_prompt = ROLLOUT_SYSTEM_PROMPT.format(
        task_prompt=task.prompt,
        reference_file_list=ref_list if ref_list else "(none)",
        deliverable_file_list=del_list if del_list else "(none)",
    )

    user_prompt = (
        "Begin working on the task. First inspect the reference files in the inputs/ "
        "directory, then write and execute code to produce the deliverables in outputs/."
    )

    # Tool executor
    def execute_tool(_name: str, args: dict) -> str:
        code = args.get("code", "")
        result = sandbox.execute(code)
        parts = []
        if result.stdout:
            parts.append(f"stdout:\n{result.stdout}")
        if result.stderr:
            parts.append(f"stderr:\n{result.stderr}")
        if result.timed_out:
            parts.append(f"[Execution timed out after {sandbox_timeout}s]")
        if not parts:
            parts.append("[execution completed with no output]")
        return "\n\n".join(parts)

    # Final Answer detection and parsing
    def is_final(content: str) -> bool:
        return "Final Answer:" in content

    def parse_final(content: str) -> str:
        parts = content.split("Final Answer:", 1)
        return parts[1].strip() if len(parts) > 1 else content.strip()

    client = get_openai_client(model)

    # Real-time trajectory log in the *results* directory
    traj_log = task_results / "trajectory.jsonl"
    task_results.mkdir(parents=True, exist_ok=True)
    if traj_log.exists():
        traj_log.unlink()

    try:
        final_answer, num_turns, trajectory = run_agentic_loop(
            client=client,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tools=[RUN_PYTHON_TOOL],
            execute_tool=execute_tool,
            is_final_answer=is_final,
            parse_final_answer=parse_final,
            max_turns=max_turns,
            trajectory_log=str(traj_log),
            verbose=verbose,
            on_turn=on_turn,
        )
    except RuntimeError as exc:
        sandbox.cleanup()
        _save_task_workspace(
            task_results, task, data_dir, model, "", {}, 0, False, str(exc),
        )
        return RolloutResult(
            task_id=task.task_id,
            model=model,
            success=False,
            final_answer="",
            output_files={},
            num_turns=0,
            error=str(exc),
            task=task,
            reference_files_bytes=reference_files_bytes,
            ground_truth_files=ground_truth_files,
        )
    except Exception as exc:
        sandbox.cleanup()
        _save_task_workspace(
            task_results, task, data_dir, model, "", {}, 0, False, f"Unexpected error: {exc}",
        )
        return RolloutResult(
            task_id=task.task_id,
            model=model,
            success=False,
            final_answer="",
            output_files={},
            num_turns=0,
            error=f"Unexpected error: {exc}",
            task=task,
            reference_files_bytes=reference_files_bytes,
            ground_truth_files=ground_truth_files,
        )

    # Collect output files from sandbox
    output_files: dict[str, bytes] = {}
    if sandbox.output_dir and os.path.isdir(sandbox.output_dir):
        for fname in os.listdir(sandbox.output_dir):
            fpath = os.path.join(sandbox.output_dir, fname)
            if os.path.isfile(fpath):
                with open(fpath, "rb") as f:
                    output_files[fname] = f.read()

    # Persist all artifacts before cleanup
    _save_task_workspace(
        task_results, task, data_dir, model,
        final_answer, output_files, num_turns, True, None,
        trajectory=trajectory,
    )

    sandbox.cleanup()

    return RolloutResult(
        task_id=task.task_id,
        model=model,
        success=True,
        final_answer=final_answer,
        output_files=output_files,
        num_turns=num_turns,
        trajectory=trajectory,
        task=task,
        reference_files_bytes=reference_files_bytes,
        ground_truth_files=ground_truth_files,
    )

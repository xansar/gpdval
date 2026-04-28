#!/usr/bin/env python3
"""GDPVal Pairwise Evaluation Pipeline.

Two-stage evaluation:
  1. Rollout — model-a and model-b each complete tasks via agentic code execution
  2. Judge   — direct pairwise comparison of the two outputs against rubrics and ground truth

Usage:
  uv run evaluate.py --exp-name my_experiment --model-a gpt-4o --model-b gpt-4o-mini
  uv run evaluate.py --exp-name my_experiment --num-tasks 2 --max-workers 4
  uv run evaluate.py --exp-name my_experiment --skip-rollout --rollout-cache workspace/rollout_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from gpdval_demo.data import Task, load_xlsx_tasks
from gpdval_demo.judge import JudgeResult, run_judge
from gpdval_demo.rollout import RolloutResult, run_rollout


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _check_key(model: str) -> bool:
    import os
    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        print(f"  [warn] DEEPSEEK_API_KEY or OPENAI_API_KEY not set — required for model '{model}'")
        return False
    return True


def _serialize_rollout(rr: RolloutResult) -> dict:
    import base64
    return {
        "task_id": rr.task_id,
        "model": rr.model,
        "success": rr.success,
        "final_answer": rr.final_answer,
        "output_files": {
            fname: base64.b64encode(content).decode("ascii")
            for fname, content in rr.output_files.items()
        },
        "num_turns": rr.num_turns,
        "trajectory": rr.trajectory,
        "error": rr.error,
        "task": _serialize_task(rr.task) if rr.task else None,
        "reference_files_bytes": {
            fname: base64.b64encode(content).decode("ascii")
            for fname, content in rr.reference_files_bytes.items()
        },
        "ground_truth_files": {
            fname: base64.b64encode(content).decode("ascii")
            for fname, content in rr.ground_truth_files.items()
        },
    }


def _deserialize_rollout(data: dict) -> RolloutResult:
    import base64
    task = None
    if data.get("task"):
        task = Task(**data["task"])
    return RolloutResult(
        task_id=data["task_id"],
        model=data["model"],
        success=data["success"],
        final_answer=data.get("final_answer", ""),
        output_files={
            fname: base64.b64decode(content)
            for fname, content in data.get("output_files", {}).items()
        },
        num_turns=data.get("num_turns", 0),
        trajectory=data.get("trajectory"),
        error=data.get("error"),
        task=task,
        reference_files_bytes={
            fname: base64.b64decode(content)
            for fname, content in data.get("reference_files_bytes", {}).items()
        },
        ground_truth_files={
            fname: base64.b64decode(content)
            for fname, content in data.get("ground_truth_files", {}).items()
        },
    )


def _serialize_judge(jr: JudgeResult) -> dict:
    return {
        "task_id": jr.task_id,
        "winner": jr.winner,
        "justification": jr.justification,
        "num_turns": jr.num_turns,
        "trajectory": jr.trajectory,
        "parse_error": jr.parse_error,
    }


def _serialize_task(task: Task) -> dict:
    return {
        "task_id": task.task_id,
        "sector": task.sector,
        "occupation": task.occupation,
        "prompt": task.prompt,
        "rubric_pretty": task.rubric_pretty,
        "rubric_json": task.rubric_json,
        "reference_files": task.reference_files,
        "deliverable_files": task.deliverable_files,
    }


def _load_ground_truth(task: Task) -> dict[str, bytes]:
    data_dir = Path("data")
    files: dict[str, bytes] = {}
    for f in task.deliverable_files:
        fpath = data_dir / f
        if fpath.exists():
            with open(fpath, "rb") as fh:
                files[fpath.name] = fh.read()
    return files


# ---------------------------------------------------------------------------
# Thread-safe progress tracking + live status line
# ---------------------------------------------------------------------------

_print_lock = threading.Lock()


def _log(msg: str):
    """Print a persistent line (with newline), thread-safe."""
    with _print_lock:
        # Clear any in-progress status line first
        print("\r" + " " * 120, end="\r", flush=True)
        print(msg, flush=True)


class ProgressTracker:
    """Tracks in-flight tasks and periodically prints a live status line.

    Workers call ``update(key, turn)`` each turn; the reporter thread
    overwrites a single terminal line with all active tasks every *interval*
    seconds. When a task finishes, call ``finish(key)``.
    """

    def __init__(self, total: int, label: str = "rollout", interval: float = 3.0):
        self.total = total
        self.label = label
        self.interval = interval
        self.done = 0
        self._active: dict[str, dict] = {}  # key -> {turn, max_turns, t_start}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start_task(self, key: str, max_turns: int):
        with self._lock:
            self._active[key] = {"turn": 0, "max_turns": max_turns, "t_start": time.time()}

    def update(self, key: str, turn: int):
        with self._lock:
            if key in self._active:
                self._active[key]["turn"] = turn

    def finish(self, key: str):
        with self._lock:
            self._active.pop(key, None)
            self.done += 1

    # -- reporter thread ---------------------------------------------------

    def _run(self):
        while not self._stop.wait(self.interval):
            self._refresh()

    def _refresh(self):
        with self._lock:
            if not self._active:
                return
            parts = [
                f"[{self.label}] {self.done}/{self.total} done, "
                f"{len(self._active)} active  "
            ]
            for key, st in self._active.items():
                elapsed = time.time() - st["t_start"]
                parts.append(
                    f"| {key} t{st['turn']}/{st['max_turns']} {elapsed:.0f}s  "
                )
            line = "".join(parts)
        with _print_lock:
            print(f"\r{line}", end="", flush=True)

    def start_reporter(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop_reporter(self):
        self._stop.set()
        # Clear the status line
        with _print_lock:
            print("\r" + " " * 120, end="\r", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="GDPVal Pairwise Evaluation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--exp-name", required=True, help="Experiment name for results directory")
    parser.add_argument("--model-a", default="deepseek-chat", help="Model for rollout A")
    parser.add_argument("--model-b", default="deepseek-reasoner", help="Model for rollout B")
    parser.add_argument("--judge-model", default="deepseek-v4-pro", help="Model for judging")
    parser.add_argument("--num-tasks", type=int, default=None, help="Number of tasks (default: all)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--workspace", default="workspace", help="Temp directory for sandboxes")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--output", default="results.json", help="Output JSON file")
    parser.add_argument("--max-turns", type=int, default=100, help="Max agent turns per stage")
    parser.add_argument("--sandbox-timeout", type=int, default=60, help="Seconds per sandbox execution")
    parser.add_argument("--max-workers", type=int, default=10, help="Max concurrent workers")
    parser.add_argument("--skip-rollout", action="store_true", help="Load rollouts from cache")
    parser.add_argument("--skip-judge", action="store_true", help="Load judgments from cache")
    parser.add_argument("--rollout-cache", default="workspace/rollout_results.json")
    parser.add_argument("--judge-cache", default="workspace/judge_results.json")
    args = parser.parse_args(argv)

    # Check keys
    for model in [args.model_a, args.model_b, args.judge_model]:
        _check_key(model)

    results_dir = Path("results") / args.exp_name

    # ------------------------------------------------------------------
    # Load tasks
    # ------------------------------------------------------------------
    print("=" * 60)
    print("GDPVal Pairwise Evaluation")
    print("=" * 60)
    print(f"Experiment: {args.exp_name}")
    print(f"Results:     {results_dir}")
    print(f"Model A:     {args.model_a}")
    print(f"Model B:     {args.model_b}")
    print(f"Judge:       {args.judge_model}")
    print(f"Workers:     {args.max_workers}")
    print()

    tasks = load_xlsx_tasks(
        data_dir=args.data_dir,
        num_tasks=args.num_tasks,
        seed=args.seed,
    )
    total = len(tasks)
    print(f"Evaluating {total} task(s)\n")

    # ------------------------------------------------------------------
    # Stage 1: Rollout
    # ------------------------------------------------------------------
    if args.skip_rollout:
        cache_path = Path(args.rollout_cache)
        if not cache_path.exists():
            print(f"[rollout] Cache not found: {cache_path}")
            sys.exit(1)
        with open(cache_path) as f:
            raw = json.load(f)
        rollouts: dict[str, dict[str, RolloutResult]] = {}
        for task_id, models in raw.items():
            rollouts[task_id] = {
                model_label: _deserialize_rollout(data)
                for model_label, data in models.items()
            }
        print(f"[rollout] Loaded {len(rollouts)} tasks from cache.\n")
    else:
        total_jobs = total * 2
        print(f"--- Stage 1: Rollout ({total} tasks x 2 models = {total_jobs} jobs) ---")

        rollouts: dict[str, dict[str, RolloutResult]] = {}
        tracker = ProgressTracker(total_jobs, label="rollout")
        t_stage_start = time.time()

        def _run_one_rollout(task: Task, model_name: str, label: str) -> tuple[str, str, RolloutResult]:
            t0 = time.time()
            task_label = f"{task.occupation}({label})"
            tracker.start_task(task_label, args.max_turns)
            rr = run_rollout(
                task=task,
                model=model_name,
                results_dir=results_dir,
                workspace=args.workspace,
                data_dir=args.data_dir,
                max_turns=args.max_turns,
                sandbox_timeout=args.sandbox_timeout,
                verbose=False,
                on_turn=lambda turn, _max: tracker.update(task_label, turn),
            )
            elapsed = time.time() - t0
            status = "OK" if rr.success else "FAIL"
            tracker.finish(task_label)
            _log(
                f"  [rollout {tracker.done}/{total_jobs}] "
                f"{task.occupation} | {label}({model_name}): {status} "
                f"({rr.num_turns} turns, {len(rr.output_files)} files, {elapsed:.1f}s)"
            )
            return task.task_id, label, rr

        tracker.start_reporter()
        try:
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                futures = {}
                for task in tasks:
                    for label in ("A", "B"):
                        model_name = args.model_a if label == "A" else args.model_b
                        fut = executor.submit(_run_one_rollout, task, model_name, label)
                        futures[fut] = (task.task_id, label)

                for fut in as_completed(futures):
                    tid, label, rr = fut.result()
                    if tid not in rollouts:
                        rollouts[tid] = {}
                    rollouts[tid][label] = rr
        finally:
            tracker.stop_reporter()

        t_stage = time.time() - t_stage_start
        succeeded = sum(
            1 for m in rollouts.values() for r in m.values() if r.success
        )
        print(f"[rollout] {succeeded}/{total_jobs} succeeded in {t_stage:.1f}s\n")

        # Cache rollouts
        cache_path = Path(args.rollout_cache)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(
                {tid: {k: _serialize_rollout(v) for k, v in models.items()}
                 for tid, models in rollouts.items()},
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"[rollout] Cached to {cache_path}")

    # ------------------------------------------------------------------
    # Stage 2: Pairwise Judge
    # ------------------------------------------------------------------
    if args.skip_judge:
        cache_path = Path(args.judge_cache)
        if not cache_path.exists():
            print(f"[judge] Cache not found: {cache_path}")
            sys.exit(1)
        with open(cache_path) as f:
            raw = json.load(f)
        valid_fields = {"task_id", "winner", "justification", "num_turns", "trajectory", "parse_error"}
        judgments: list[JudgeResult] = [
            JudgeResult(**{k: v for k, v in item.items() if k in valid_fields})
            for item in raw
        ]
        print(f"[judge] Loaded {len(judgments)} judgments from cache.\n")
    else:
        print(f"\n--- Stage 2: Pairwise Judge ({total} tasks) ---")

        judgments: list[JudgeResult] = []
        judge_tasks: list[tuple[int, Task, RolloutResult, RolloutResult]] = []

        for i, task in enumerate(tasks):
            tid = task.task_id
            rr_a = rollouts[tid].get("A")
            rr_b = rollouts[tid].get("B")

            if not rr_a or not rr_b or not rr_a.success or not rr_b.success:
                judgments.append(JudgeResult(
                    task_id=tid,
                    winner="tie",
                    justification="[Skipped — one or both rollouts failed]",
                    num_turns=0,
                ))
                _log(f"  [judge {i + 1}/{total}] {task.occupation}: SKIP (rollout failure)")
            else:
                judge_tasks.append((i, task, rr_a, rr_b))

        if judge_tasks:
            t_stage_start = time.time()
            tracker = ProgressTracker(total, label="judge")
            tracker.done = total - len(judge_tasks)  # pre-count skipped

            def _run_one_judge(task, rr_a, rr_b, idx):
                t0 = time.time()
                task_label = task.occupation
                tracker.start_task(task_label, args.max_turns)
                ground_truth = _load_ground_truth(task)

                jr = run_judge(
                    task=task,
                    submission_a=rr_a.output_files,
                    submission_b=rr_b.output_files,
                    ground_truth=ground_truth,
                    model=args.judge_model,
                    results_dir=results_dir,
                    workspace=args.workspace,
                    max_turns=args.max_turns,
                    sandbox_timeout=args.sandbox_timeout,
                    verbose=False,
                    on_turn=lambda turn, _max: tracker.update(task_label, turn),
                    final_answer_a=rr_a.final_answer,
                    final_answer_b=rr_b.final_answer,
                    trajectory_a=rr_a.trajectory,
                    trajectory_b=rr_b.trajectory,
                )
                elapsed = time.time() - t0
                tracker.finish(task_label)
                parse_warn = f" [parse error: {jr.parse_error}]" if jr.parse_error else ""
                _log(
                    f"  [judge {tracker.done}/{total}] {task.occupation}: "
                    f"winner={jr.winner.upper()} ({jr.num_turns} turns, {elapsed:.1f}s){parse_warn}"
                )
                return jr

            tracker.start_reporter()
            try:
                with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                    judge_futures = {
                        executor.submit(_run_one_judge, task, rr_a, rr_b, idx): idx
                        for idx, task, rr_a, rr_b in judge_tasks
                    }
                    for fut in as_completed(judge_futures):
                        judgments.append(fut.result())
            finally:
                tracker.stop_reporter()

            t_stage = time.time() - t_stage_start
            print(f"\n[judge] {len(judge_tasks)} judged in {t_stage:.1f}s\n")

        # Cache judgments
        cache_path = Path(args.judge_cache)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump([_serialize_judge(jr) for jr in judgments], f, indent=2)
        print(f"[judge] Cached to {cache_path}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)

    wins_a = sum(1 for j in judgments if j.winner == "a")
    wins_b = sum(1 for j in judgments if j.winner == "b")
    ties = sum(1 for j in judgments if j.winner == "tie")

    print(f"Model A ({args.model_a}) wins: {wins_a}")
    print(f"Model B ({args.model_b}) wins: {wins_b}")
    print(f"Ties: {ties}")
    print()

    # By sector
    task_map: dict[str, Task] = {t.task_id: t for t in tasks}
    by_sector: dict[str, dict[str, int]] = defaultdict(lambda: {"a": 0, "b": 0, "tie": 0})
    for j in judgments:
        t = task_map.get(j.task_id)
        sector = t.sector if t else "unknown"
        by_sector[sector][j.winner] += 1

    for sector, counts in sorted(by_sector.items()):
        print(f"  {sector}: A={counts['a']} B={counts['b']} ties={counts['tie']}")

    # Write output
    output = {
        "config": {
            "exp_name": args.exp_name,
            "model_a": args.model_a,
            "model_b": args.model_b,
            "judge_model": args.judge_model,
            "num_tasks": total,
            "seed": args.seed,
        },
        "tasks": [_serialize_task(t) for t in tasks],
        "rollouts": {
            tid: {k: _serialize_rollout(v) for k, v in models.items()}
            for tid, models in rollouts.items()
        },
        "judgments": [_serialize_judge(jr) for jr in judgments],
        "summary": {
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
        },
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()

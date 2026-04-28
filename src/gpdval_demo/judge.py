"""Agentic pairwise judge — compares two xlsx submissions and returns a verdict."""

from __future__ import annotations

import json
import os

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from gpdval_demo.config import RUN_PYTHON_TOOL, get_openai_client, run_agentic_loop
from gpdval_demo.data import Task
from gpdval_demo.prompts import JUDGE_SYSTEM_PROMPT
from gpdval_demo.sandbox import Sandbox


@dataclass
class JudgeResult:
    task_id: str
    winner: str  # "A", "B", or "tie"
    justification: str
    num_turns: int
    trajectory: list[dict] | None = None
    parse_error: str | None = None


class JudgeSandbox:
    """Lightweight sandbox for judge inspection — 3 read-only directories."""

    def __init__(
        self,
        workspace: str | Path,
        submission_a: dict[str, bytes],
        submission_b: dict[str, bytes],
        ground_truth: dict[str, bytes],
        timeout: int = 60,
    ):
        self.workspace = Path(workspace)
        self.timeout = timeout

        self.workspace.mkdir(parents=True, exist_ok=True)
        self._sandbox = Sandbox(
            workspace=self.workspace,
            reference_files=[],  # no ref files — we populate manually
            timeout=timeout,
        )

        # Write submission files into their directories
        self._sub_a_dir = os.path.join(self._sandbox.tmpdir, "submission_a")
        self._sub_b_dir = os.path.join(self._sandbox.tmpdir, "submission_b")
        self._gt_dir = os.path.join(self._sandbox.tmpdir, "ground_truth")

        for d in [self._sub_a_dir, self._sub_b_dir, self._gt_dir]:
            os.makedirs(d, exist_ok=True)

        self._write_files(self._sub_a_dir, submission_a)
        self._write_files(self._sub_b_dir, submission_b)
        self._write_files(self._gt_dir, ground_truth)

    @staticmethod
    def _write_files(dir_path: str, files: dict[str, bytes]):
        for fname, content in files.items():
            fpath = os.path.join(dir_path, fname)
            with open(fpath, "wb") as f:
                f.write(content)

    @property
    def submission_a_dir(self) -> str:
        return self._sub_a_dir

    @property
    def submission_b_dir(self) -> str:
        return self._sub_b_dir

    @property
    def ground_truth_dir(self) -> str:
        return self._gt_dir

    def execute(self, code: str):
        return self._sandbox.execute(code)

    def cleanup(self):
        self._sandbox.cleanup()


def _save_judge_workspace(
    judge_dir: Path,
    verdict: dict,
    trajectory: list[dict] | None = None,
):
    """Persist judge artifacts into the results directory.

    Writes under ``judge_dir/``:
      - verdict.json        — winner, justification
      - trajectory.json     — full conversation trajectory
    """
    judge_dir.mkdir(parents=True, exist_ok=True)

    with open(judge_dir / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)

    if trajectory:
        with open(judge_dir / "trajectory.json", "w") as f:
            json.dump(trajectory, f, indent=2, ensure_ascii=False)


def _build_trajectory_summary(
    trajectory: list[dict] | None,
    final_answer: str,
    max_chars: int = 1500,
) -> str:
    """Build a concise text summary of a rollout trajectory.

    Extracts turn count, tool call count, and key excerpts from the
    final answer to give the pairwise judge context about the model's
    approach without including the full conversation.
    """
    if not trajectory:
        return "(no trajectory available)"

    # Count turns and tool calls
    assistant_msgs = [m for m in trajectory if m.get("role") == "assistant"]
    tool_msgs = [m for m in trajectory if m.get("role") == "tool"]
    num_assistant = len(assistant_msgs)
    num_tool_calls = len(tool_msgs)

    parts = [
        f"Total LLM turns: {num_assistant}, tool executions: {num_tool_calls}.",
    ]

    # Include the final answer (truncated)
    if final_answer:
        fa_clean = final_answer.strip()
        if len(fa_clean) > 500:
            fa_clean = fa_clean[:500] + "..."
        parts.append(f"Final Answer: {fa_clean}")

    # Include brief excerpts from assistant messages (first and key ones)
    significant_msgs = [m for m in assistant_msgs if m.get("content")]
    if significant_msgs:
        # First message (usually the plan)
        first = significant_msgs[0].get("content", "")
        if first and len(first) > 50:
            first_preview = first[:400].replace("\n", " ")
            if len(first) > 400:
                first_preview += "..."
            parts.append(f"Initial approach: {first_preview}")

    summary = "\n".join(parts)
    if len(summary) > max_chars:
        summary = summary[:max_chars - 3] + "..."
    return summary


def run_judge(
    task: Task,
    submission_a: dict[str, bytes],
    submission_b: dict[str, bytes],
    ground_truth: dict[str, bytes],
    model: str = "gpt-4o",
    results_dir: str | Path = "results",
    workspace: str | Path = "workspace",
    max_turns: int = 15,
    sandbox_timeout: int = 60,
    verbose: bool = True,
    on_turn: Callable[[int, int], None] | None = None,
    final_answer_a: str = "",
    final_answer_b: str = "",
    trajectory_a: list[dict] | None = None,
    trajectory_b: list[dict] | None = None,
) -> JudgeResult:
    """Run an agentic pairwise judge for one task.

    Compares two submissions (A and B) against the ground truth deliverable
    and evaluation rubric to determine which is better.

    Results are persisted under ``results_dir/{task_id[:8]}/judge/``.
    The sandbox uses ``workspace/`` for temporary execution directories.
    """
    task_short_id = task.task_id[:8]
    judge_dir = Path(results_dir) / task_short_id / "judge"
    sandbox_ws = Path(workspace) / f"judge_{task_short_id}"

    judge_sb = JudgeSandbox(
        workspace=sandbox_ws,
        submission_a=submission_a,
        submission_b=submission_b,
        ground_truth=ground_truth,
        timeout=sandbox_timeout,
    )

    # Build prompt
    rubric_text = task.rubric_pretty or json.dumps(task.rubric_json, indent=2)
    if len(rubric_text) > 4000:
        rubric_text = rubric_text[:4000] + "\n... (truncated)"

    traj_summary_a = _build_trajectory_summary(trajectory_a, final_answer_a)
    traj_summary_b = _build_trajectory_summary(trajectory_b, final_answer_b)

    system_prompt = JUDGE_SYSTEM_PROMPT.format(
        task_prompt=task.prompt,
        task_rubric=rubric_text,
        submission_a_final_answer=final_answer_a or "(not available)",
        submission_b_final_answer=final_answer_b or "(not available)",
        submission_a_trajectory_summary=traj_summary_a,
        submission_b_trajectory_summary=traj_summary_b,
    )

    user_prompt = (
        "Begin evaluating. Inspect files in submission_a/, submission_b/, and "
        "ground_truth/ directories. Compare the two submissions and determine "
        "which is better. Consider the final answers and "
        "trajectory summaries provided above. Output your verdict with 'Final Answer:'."
    )

    # Tool executor
    def execute_tool(_name: str, args: dict) -> str:
        code = args.get("code", "")
        result = judge_sb.execute(code)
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

    def parse_final(content: str) -> dict:
        parts = content.split("Final Answer:", 1)
        text = parts[1].strip() if len(parts) > 1 else content.strip()
        return _parse_judgment(text)

    client = get_openai_client(model)

    # Real-time trajectory log in the results directory
    traj_log = judge_dir / "trajectory.jsonl"
    judge_dir.mkdir(parents=True, exist_ok=True)
    if traj_log.exists():
        traj_log.unlink()

    try:
        result, num_turns, trajectory = run_agentic_loop(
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
        judge_sb.cleanup()
        return JudgeResult(
            task_id=task.task_id,
            winner="tie",
            justification=f"[Error: {exc}]",
            num_turns=0,
            parse_error=str(exc),
        )
    except Exception as exc:
        judge_sb.cleanup()
        return JudgeResult(
            task_id=task.task_id,
            winner="tie",
            justification=f"[Unexpected error: {exc}]",
            num_turns=0,
            parse_error=str(exc),
        )

    judge_sb.cleanup()

    winner = result.get("winner", "tie")
    justification = result.get("justification", "")

    verdict = {
        "task_id": task.task_id,
        "winner": winner,
        "justification": justification,
    }
    _save_judge_workspace(judge_dir, verdict, trajectory)

    return JudgeResult(
        task_id=task.task_id,
        winner=winner,
        justification=justification,
        num_turns=num_turns,
        trajectory=trajectory,
    )


def _parse_judgment(text: str) -> dict:
    """Parse JSON verdict from judge output. Handle code-fence wrapping."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    try:
        verdict = json.loads(text)
    except json.JSONDecodeError:
        return {"winner": "tie", "justification": f"[Parse error] {text[:200]}", "_error": True}

    raw_winner = str(verdict.get("winner", "tie")).upper().strip()
    justification = str(verdict.get("justification", ""))

    if raw_winner not in ("A", "B", "TIE"):
        raw_winner = "tie"

    return {
        "winner": raw_winner.lower(),
        "justification": justification,
    }

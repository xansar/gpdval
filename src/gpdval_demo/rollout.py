"""Rollout agent — sample tasks and generate answer pairs."""

from __future__ import annotations

from .config import LLMProvider
from .data import Task

ROLLOUT_SYSTEM_PROMPT = """\
You are a skilled professional completing a real-world work task.
Read the task description carefully and provide a detailed plan for how you would complete it.
Since this is a demo, describe your approach, methodology, and expected output in text form.
Do NOT attempt to generate actual files (like xlsx, pdf, docx) — describe what they would contain instead.
Be thorough: cover all requirements mentioned in the task prompt."""


class AnswerPair:
    """A pair of candidate answers for a single task."""

    def __init__(
        self,
        task: Task,
        answer_a: str,
        answer_b: str,
        model_a: str,
        model_b: str,
    ):
        self.task = task
        self.answer_a = answer_a
        self.answer_b = answer_b
        self.model_a = model_a
        self.model_b = model_b

    def to_dict(self) -> dict:
        return {
            "task_id": self.task.task_id,
            "task": self.task.model_dump(),
            "answer_a": self.answer_a,
            "answer_b": self.answer_b,
            "model_a": self.model_a,
            "model_b": self.model_b,
        }


def generate_answer_pairs(
    tasks: list[Task],
    provider: LLMProvider,
    *,
    model_a: str = "gpt-4o-mini",
    model_b: str = "claude-3-haiku-20240307",
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> list[AnswerPair]:
    """Generate two answers per task using two different models."""
    pairs: list[AnswerPair] = []

    for i, task in enumerate(tasks):
        print(f"[rollout] ({i + 1}/{len(tasks)}) {task.task_id[:8]}... {task.occupation}")

        try:
            answer_a = provider.generate(
                task.prompt,
                system_prompt=ROLLOUT_SYSTEM_PROMPT,
                model=model_a,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            print(f"  [warn] model A ({model_a}) failed: {exc}")
            answer_a = f"[ERROR: {exc}]"

        try:
            answer_b = provider.generate(
                task.prompt,
                system_prompt=ROLLOUT_SYSTEM_PROMPT,
                model=model_b,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            print(f"  [warn] model B ({model_b}) failed: {exc}")
            answer_b = f"[ERROR: {exc}]"

        pairs.append(AnswerPair(task, answer_a, answer_b, model_a, model_b))

    return pairs

"""Judge agent — pairwise comparison of answers using task rubrics."""

from __future__ import annotations

import json
import random

from .config import LLMProvider
from .rollout import AnswerPair

JUDGE_SYSTEM_PROMPT = """\
You are an expert evaluator judging the quality of two answers to a professional work task.
You will be given:
1. The original task description
2. An evaluation rubric with scoring criteria
3. Two anonymized answers (labeled "Answer 1" and "Answer 2")

Your job is to compare the two answers and determine which is better.
Consider: correctness, completeness, adherence to instructions, professional quality, and alignment with the rubric.

Output ONLY a JSON object (no markdown, no extra text) with exactly these keys:
- "winner": "1" if Answer 1 is better, "2" if Answer 2 is better, or "tie" if they are equally good
- "justification": Detailed explanation (2-4 sentences) referencing specific rubric criteria and the strengths/weaknesses of each answer

Example valid output:
{"winner": "1", "justification": "Answer 1 provided a more thorough analysis covering all rubric criteria including X and Y, while Answer 2 omitted key details about Z."}"""


class Judgment:
    """A pairwise judgment for a task."""

    def __init__(
        self,
        task_id: str,
        winner: str,  # "A" | "B" | "tie"
        justification: str,
        model_a: str,
        model_b: str,
    ):
        self.task_id = task_id
        self.winner = winner
        self.justification = justification
        self.model_a = model_a
        self.model_b = model_b

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "winner": self.winner,
            "justification": self.justification,
            "model_a": self.model_a,
            "model_b": self.model_b,
        }


def _build_judge_prompt(pair: AnswerPair, swap: bool) -> str:
    """Build the judge prompt with blinded answers.

    Args:
        pair: The answer pair to evaluate.
        swap: If True, present answer_a as "Answer 2" and answer_b as "Answer 1".
    """
    if swap:
        answer_1, answer_2 = pair.answer_b, pair.answer_a
    else:
        answer_1, answer_2 = pair.answer_a, pair.answer_b

    rubric_text = pair.task.rubric_pretty or "No rubric provided."
    if len(rubric_text) > 4000:
        rubric_text = rubric_text[:4000] + "\n... [rubric truncated]"

    return f"""## Task Description
{pair.task.prompt}

## Evaluation Rubric
{rubric_text}

## Answer 1
{answer_1}

## Answer 2
{answer_2}"""


def _parse_judgment(raw: str) -> tuple[str, str] | None:
    """Parse the JSON judgment from the judge model's response."""
    text = raw.strip()
    # Try to extract JSON from markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last fence lines
        inner = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(inner).strip()
    try:
        data = json.loads(text)
        winner = str(data.get("winner", "")).strip()
        justification = str(data.get("justification", "")).strip()
        if winner in ("1", "2", "tie"):
            return winner, justification
    except json.JSONDecodeError:
        pass
    return None


def judge_pairs(
    pairs: list[AnswerPair],
    provider: LLMProvider,
    *,
    model: str = "gpt-4o",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int = 42,
) -> list[Judgment]:
    """Judge each answer pair, returning a Judgment per task."""
    rng = random.Random(seed)
    judgments: list[Judgment] = []

    for i, pair in enumerate(pairs):
        print(f"[judge] ({i + 1}/{len(pairs)}) {pair.task.task_id[:8]}...")

        # Randomize order to avoid position bias
        swap = rng.choice([True, False])

        prompt = _build_judge_prompt(pair, swap)
        raw = provider.generate(
            prompt,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        parsed = _parse_judgment(raw)
        if parsed is None:
            # Retry once on parse failure
            raw = provider.generate(
                prompt,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            parsed = _parse_judgment(raw)

        if parsed is None:
            winner, justification = "tie", f"[parse error] raw response: {raw[:200]}"
        else:
            position_winner, justification = parsed
            # Map back from blinded position to original model label
            if position_winner == "1":
                winner = "B" if swap else "A"
            elif position_winner == "2":
                winner = "A" if swap else "B"
            else:
                winner = "tie"

        judgments.append(
            Judgment(pair.task.task_id, winner, justification, pair.model_a, pair.model_b)
        )

    return judgments

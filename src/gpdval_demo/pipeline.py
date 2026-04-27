"""CLI entry point — orchestrates rollout → judge pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import LLMProvider
from .data import load_demo_tasks
from .judge import judge_pairs
from .rollout import AnswerPair, generate_answer_pairs


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GDPVal Pairwise Reward Agent Demo")
    p.add_argument("--num-tasks", type=int, default=10, help="Number of tasks to sample")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--output", type=Path, default=Path("results.json"), help="Output JSON file")
    p.add_argument("--model-a", default="gpt-4o-mini", help="Model for answer A")
    p.add_argument("--model-b", default="claude-3-haiku-20240307", help="Model for answer B")
    p.add_argument("--judge-model", default="gpt-4o", help="Model for judging")
    p.add_argument("--temperature", type=float, default=0.7, help="Temperature for answer generation")
    p.add_argument("--skip-rollout", action="store_true", help="Skip rollout, load from --rollout-cache")
    p.add_argument("--skip-judge", action="store_true", help="Skip judging, load from --judge-cache")
    p.add_argument("--rollout-cache", type=Path, default=Path("rollout_cache.json"),
                   help="Cache file for rollout results")
    p.add_argument("--judge-cache", type=Path, default=Path("judge_cache.json"),
                   help="Cache file for judge results")
    return p.parse_args()


def _check_keys(args: argparse.Namespace, provider: LLMProvider) -> None:
    """Warn if a requested model cannot be served."""
    from .config import _detect_provider, ProviderType

    needs_openai = False
    needs_anthropic = False

    for model in (args.model_a, args.model_b, args.judge_model):
        try:
            pt = _detect_provider(model)
            if pt == ProviderType.OPENAI:
                needs_openai = True
            else:
                needs_anthropic = True
        except ValueError:
            pass

    if needs_openai and not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set but required for the requested models.", file=sys.stderr)
        sys.exit(1)
    if needs_anthropic and not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set but required for the requested models.", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    args = _parse_args()

    provider = LLMProvider()
    _check_keys(args, provider)

    # --- Rollout ---
    pairs: list[AnswerPair]
    if args.skip_rollout:
        print(f"[pipeline] Loading rollout cache from {args.rollout_cache}")
        with open(args.rollout_cache) as f:
            raw = json.load(f)
        # Reconstruct AnswerPair objects (loses Task model, keeps dicts)
        from .data import Task
        pairs = []
        for item in raw:
            task = Task(**item["task"])
            pairs.append(AnswerPair(task, item["answer_a"], item["answer_b"],
                                    item["model_a"], item["model_b"]))
    else:
        tasks = load_demo_tasks(num_tasks=args.num_tasks, seed=args.seed)
        print(f"[pipeline] Loaded {len(tasks)} tasks")
        if not tasks:
            print("[pipeline] No tasks to process. Exiting.", file=sys.stderr)
            sys.exit(0)

        pairs = generate_answer_pairs(
            tasks, provider,
            model_a=args.model_a,
            model_b=args.model_b,
            temperature=args.temperature,
        )
        # Cache rollout
        cache_data = [p.to_dict() for p in pairs]
        with open(args.rollout_cache, "w") as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)
        print(f"[pipeline] Rollout cached to {args.rollout_cache}")

    # --- Judge ---
    if args.skip_judge:
        print(f"[pipeline] Loading judge cache from {args.judge_cache}")
        with open(args.judge_cache) as f:
            results = json.load(f)
    else:
        judgments = judge_pairs(
            pairs, provider,
            model=args.judge_model,
            temperature=0.0,
            seed=args.seed,
        )
        results = [j.to_dict() for j in judgments]
        with open(args.judge_cache, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[pipeline] Judge results cached to {args.judge_cache}")

    # --- Output ---
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[pipeline] Results written to {args.output}")

    # --- Summary ---
    wins_a = sum(1 for r in results if r["winner"] == "A")
    wins_b = sum(1 for r in results if r["winner"] == "B")
    ties = sum(1 for r in results if r["winner"] == "tie")
    print(f"\nSummary ({len(results)} tasks):")
    print(f"  {wins_a} wins for {args.model_a}")
    print(f"  {wins_b} wins for {args.model_b}")
    print(f"  {ties} ties")

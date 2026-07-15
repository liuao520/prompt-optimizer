from __future__ import annotations

import argparse
from pathlib import Path

from .enhance import enhance_prompt
from .llm import LLMClient
from .runner import optimize


def main() -> None:
    parser = argparse.ArgumentParser(prog="promptopt")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enhance = sub.add_parser("enhance", help="Option A: improve a raw natural-language prompt")
    p_enhance.add_argument("task", help="Raw natural-language goal")
    p_enhance.add_argument("--out", help="Write optimized prompt to a file")
    p_enhance.add_argument("--llm", action="store_true", help="Use OPENAI_API_KEY if available")

    p_run = sub.add_parser("run", help="Option B: optimize with dataset evaluation")
    p_run.add_argument("--prompt", required=True)
    p_run.add_argument("--train", required=True)
    p_run.add_argument("--valid")
    p_run.add_argument("--holdout")
    p_run.add_argument("--rounds", type=int, default=3)
    p_run.add_argument("--llm", action="store_true", help="Use OPENAI_API_KEY for model calls and candidate generation")

    args = parser.parse_args()

    if args.cmd == "enhance":
        result = enhance_prompt(args.task, llm=LLMClient() if args.llm else None)
        if args.out:
            Path(args.out).write_text(result.prompt, encoding="utf-8")
        print(result.prompt)
        print("\n--- rationale ---")
        print(result.rationale)
        return

    if args.cmd == "run":
        result = optimize(
            prompt_path=args.prompt,
            train_path=args.train,
            valid_path=args.valid,
            holdout_path=args.holdout,
            rounds=args.rounds,
            use_real_llm=args.llm,
        )
        print(f"run_dir: {result.run_dir}")
        print(f"baseline_score: {result.baseline_score:.4f}")
        print(f"best_score: {result.best_score:.4f}")
        print(f"best_prompt: {result.best_prompt_path}")
        print(f"report: {result.report_path}")


if __name__ == "__main__":
    main()


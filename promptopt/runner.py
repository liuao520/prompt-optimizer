from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from .datasets import load_jsonl
from .evaluator import PromptScore, evaluate_prompt
from .llm import DeterministicMockLLM, LLMClient
from .optimizers import generate_candidates, select_pareto


@dataclass
class OptimizationResult:
    run_dir: str
    baseline_score: float
    best_score: float
    best_prompt_path: str
    report_path: str


def optimize(
    prompt_path: str,
    train_path: str,
    valid_path: str | None = None,
    holdout_path: str | None = None,
    rounds: int = 3,
    use_real_llm: bool = False,
    run_root: str = "runs",
) -> OptimizationResult:
    base_prompt = Path(prompt_path).read_text(encoding="utf-8")
    train = load_jsonl(train_path)
    valid = load_jsonl(valid_path) if valid_path else train
    holdout = load_jsonl(holdout_path) if holdout_path else []

    model = LLMClient() if use_real_llm else DeterministicMockLLM()
    generator_llm = LLMClient() if use_real_llm else None

    run_dir = Path(run_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    population = [base_prompt]
    history: list[PromptScore] = []
    baseline = evaluate_prompt(base_prompt, train, model)

    for round_id in range(rounds):
        scored = [evaluate_prompt(prompt, train, model) for prompt in population]
        history.extend(scored)
        leaders = select_pareto(scored, k=5)
        candidates = []
        for leader in leaders:
            candidates.append(type("CandidateLike", (), {"prompt": leader.prompt})())
            candidates.extend(generate_candidates(leader.prompt, history, llm=generator_llm, n=6))
        population = _dedupe([base_prompt] + [c.prompt for c in candidates])
        _write_round(run_dir, round_id, scored)

    final_pool = _dedupe([base_prompt] + population + [item.prompt for item in history])
    valid_scores = [evaluate_prompt(prompt, valid, model) for prompt in final_pool]
    best = select_pareto(valid_scores, k=1)[0]
    best_prompt_path = run_dir / "best_prompt.md"
    best_prompt_path.write_text(best.prompt, encoding="utf-8")

    holdout_score = evaluate_prompt(best.prompt, holdout, model) if holdout else None
    report_path = run_dir / "report.json"
    report = {
        "baseline": _summary(baseline),
        "best_valid": _summary(best),
        "holdout": _summary(holdout_score) if holdout_score else None,
        "rounds": rounds,
        "prompt_path": prompt_path,
        "train_path": train_path,
        "valid_path": valid_path,
        "holdout_path": holdout_path,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return OptimizationResult(
        run_dir=str(run_dir),
        baseline_score=baseline.score,
        best_score=best.score,
        best_prompt_path=str(best_prompt_path),
        report_path=str(report_path),
    )


def _write_round(run_dir: Path, round_id: int, scored: list[PromptScore]) -> None:
    rows = [_summary(score) for score in scored]
    path = run_dir / f"round_{round_id}.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _summary(score: PromptScore | None) -> dict:
    if score is None:
        return {}
    return {
        "score": score.score,
        "format_score": score.format_score,
        "length": score.length,
        "prompt": score.prompt,
        "results": [asdict(r) for r in score.results],
    }


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .datasets import Example


@dataclass
class ExampleResult:
    input: str
    expected: Any
    output: str
    score: float
    passed: bool
    error: str | None = None


@dataclass
class PromptScore:
    prompt: str
    score: float
    format_score: float
    length: int
    results: list[ExampleResult]


def render_prompt(prompt: str, example_input: str) -> str:
    if "{{input}}" in prompt:
        return prompt.replace("{{input}}", example_input)
    return f"{prompt.rstrip()}\n\n输入：\n{example_input}"


def evaluate_prompt(prompt: str, examples: list[Example], model) -> PromptScore:
    results: list[ExampleResult] = []
    format_hits = 0
    for ex in examples:
        user = render_prompt(prompt, ex.input)
        try:
            output = model.complete("Follow the user instruction exactly.", user)
            score, passed = score_output(output, ex.expected)
            if _looks_valid_format(output, ex.expected):
                format_hits += 1
            results.append(
                ExampleResult(
                    input=ex.input,
                    expected=ex.expected,
                    output=output,
                    score=score,
                    passed=passed,
                )
            )
        except Exception as exc:
            results.append(
                ExampleResult(
                    input=ex.input,
                    expected=ex.expected,
                    output="",
                    score=0.0,
                    passed=False,
                    error=str(exc),
                )
            )

    score = sum(r.score for r in results) / max(1, len(results))
    format_score = format_hits / max(1, len(results))
    return PromptScore(
        prompt=prompt,
        score=score,
        format_score=format_score,
        length=len(prompt),
        results=results,
    )


def score_output(output: str, expected: Any) -> tuple[float, bool]:
    if expected is None:
        return 0.0, False

    normalized = output.strip()
    if isinstance(expected, str):
        passed = normalized == expected
        return (1.0 if passed else 0.0), passed

    if isinstance(expected, dict):
        try:
            got = json.loads(normalized)
        except json.JSONDecodeError:
            return 0.0, False
        total = len(expected)
        if total == 0:
            return 1.0, True
        hits = sum(1 for k, v in expected.items() if got.get(k) == v)
        score = hits / total
        return score, score == 1.0

    passed = normalized == json.dumps(expected, ensure_ascii=False)
    return (1.0 if passed else 0.0), passed


def _looks_valid_format(output: str, expected: Any) -> bool:
    if isinstance(expected, dict):
        try:
            return isinstance(json.loads(output), dict)
        except json.JSONDecodeError:
            return False
    return bool(output.strip())


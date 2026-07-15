from __future__ import annotations

from dataclasses import dataclass

from .evaluator import PromptScore


@dataclass
class Candidate:
    prompt: str
    source: str


def generate_candidates(base_prompt: str, scored: list[PromptScore], llm=None, n: int = 6) -> list[Candidate]:
    candidates: list[Candidate] = []
    candidates.extend(_local_candidates(base_prompt))

    if llm and getattr(llm, "available", lambda: False)():
        candidates.extend(_llm_candidates(base_prompt, scored, llm, n=n))

    seen: set[str] = set()
    unique: list[Candidate] = []
    for cand in candidates:
        key = cand.prompt.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique[: max(n, len(_local_candidates(base_prompt)))]


def analyze_failures(score: PromptScore, limit: int = 5) -> str:
    failures = [r for r in score.results if not r.passed][:limit]
    if not failures:
        return "No failures in sampled examples."
    lines = []
    for r in failures:
        lines.append(
            f"- input={r.input!r}; expected={r.expected!r}; output={r.output!r}; error={r.error!r}"
        )
    return "\n".join(lines)


def select_pareto(scored: list[PromptScore], k: int = 5) -> list[PromptScore]:
    # Main objective: score. Tie breakers discourage bloated prompts and unstable formats.
    return sorted(
        scored,
        key=lambda s: (s.score, s.format_score, -s.length),
        reverse=True,
    )[:k]


def _local_candidates(base_prompt: str) -> list[Candidate]:
    base = base_prompt.strip()
    strict = f"""{base}

请严格遵守以下规则：
1. 只输出最终答案，不要解释。
2. 如果任务要求分类，只能输出候选标签之一。
3. 如果任务要求 JSON，只输出合法 JSON，不要 Markdown 代码块。
4. 不确定时选择最符合定义的结果，不要输出多个答案。
"""
    definitions = f"""{base}

在回答前，请先隐式判断：
- 用户意图是什么；
- 输出是否满足格式；
- 是否包含多余解释。

最终只输出符合要求的结果。
"""
    compact = "\n".join(line.rstrip() for line in base.splitlines() if line.strip())
    return [
        Candidate(prompt=base, source="baseline"),
        Candidate(prompt=strict, source="schema_hardening"),
        Candidate(prompt=definitions, source="protegi_style_failure_guard"),
        Candidate(prompt=compact, source="compression"),
    ]


def _llm_candidates(base_prompt: str, scored: list[PromptScore], llm, n: int) -> list[Candidate]:
    history = []
    for item in scored[:5]:
        history.append(
            {
                "score": round(item.score, 4),
                "format_score": round(item.format_score, 4),
                "length": item.length,
                "failures": analyze_failures(item, limit=3),
                "prompt": item.prompt,
            }
        )
    system = (
        "You are an automatic prompt optimizer. Combine OPRO, ProTeGi, PromptBreeder, "
        "and Pareto thinking. Generate diverse improved prompt candidates. "
        "Return candidates separated by exactly: \\n---CANDIDATE---\\n"
    )
    user = (
        f"Base prompt:\n{base_prompt}\n\n"
        f"Evaluation history:\n{history}\n\n"
        f"Generate {n} improved prompts. Optimize accuracy, format reliability, brevity, and robustness."
    )
    text = llm.complete(system, user)
    return [
        Candidate(prompt=part.strip(), source="llm_hybrid_opro_protegi")
        for part in text.split("---CANDIDATE---")
        if part.strip()
    ]


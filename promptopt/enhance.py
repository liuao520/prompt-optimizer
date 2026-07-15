from __future__ import annotations

from dataclasses import dataclass

from .llm import LLMClient


@dataclass
class EnhancedPrompt:
    prompt: str
    rationale: str


def enhance_prompt(task: str, llm: LLMClient | None = None) -> EnhancedPrompt:
    """Option A: improve a natural-language request without a dataset."""
    if llm and llm.available():
        system = (
            "You are a prompt optimization expert. Create a robust prompt from a raw user goal. "
            "Use clear role, task, context slots, constraints, output format, and quality checks. "
            "Do not invent private facts."
        )
        user = f"Raw goal:\n{task}\n\nReturn only the optimized prompt in Chinese."
        prompt = llm.complete(system, user)
    else:
        prompt = _template_enhance(task)

    rationale = (
        "Option A only restructures the request. It is useful when no dataset exists, "
        "but it cannot prove the new prompt is better without evaluation samples."
    )
    return EnhancedPrompt(prompt=prompt, rationale=rationale)


def _template_enhance(task: str) -> str:
    return f"""你是一名高质量 AI 任务执行专家。

目标：
{task}

请先理解用户真实意图，再执行任务。若关键信息缺失，请先提出不超过 3 个澄清问题；若信息足够，请直接完成。

执行要求：
1. 明确任务目标、受众、上下文和限制条件。
2. 优先给出可执行、具体、可验证的结果。
3. 不要编造事实；不确定的信息请标注假设。
4. 保持结构清晰，避免空泛表达。
5. 若任务涉及格式，请严格遵守用户指定格式。

输出格式：
- 最终结果
- 关键依据或步骤
- 需要用户确认的事项，若没有则省略
"""


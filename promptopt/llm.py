from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass


@dataclass
class LLMConfig:
    model: str = "gpt-4.1-mini"
    base_url: str = "https://api.openai.com/v1"
    temperature: float = 0.2
    max_tokens: int = 1200


class LLMClient:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self.api_key = os.getenv("OPENAI_API_KEY")

    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system: str, user: str) -> str:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.config.base_url.rstrip('/')}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()


class DeterministicMockLLM:
    """Small local fallback used for tests and dry runs."""

    def complete(self, system: str, user: str) -> str:
        if "classify" in user.lower() or "分类" in user or "类别" in user:
            text = user.lower()
            for marker in ["输入：", "input:"]:
                if marker in user:
                    text = user.rsplit(marker, 1)[-1].lower()
                    break
            if any(k in text for k in ["退", "退款", "买错", "refund"]):
                return "退款"
            if any(k in text for k in ["投诉", "差", "不回", "angry"]):
                return "投诉"
            if any(k in text for k in ["吗", "?", "？", "how", "price"]):
                return "咨询"
            return "其他"
        return "OK"

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Example:
    input: str
    expected: Any | None = None
    meta: dict[str, Any] | None = None


def load_jsonl(path: str | Path) -> list[Example]:
    examples: list[Example] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "input" not in row:
                raise ValueError(f"{path}:{line_no} missing required field: input")
            examples.append(
                Example(
                    input=str(row["input"]),
                    expected=row.get("expected"),
                    meta=row.get("meta"),
                )
            )
    return examples


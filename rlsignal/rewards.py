"""Common verifiable rewards."""
from __future__ import annotations

import re

from .interfaces import Task

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def extract_number(text: str) -> float | None:
    """The final numeric answer in a completion.

    Looks, in order, for ``\\boxed{...}``, ``#### ...``, an "answer is ..."
    phrase, and otherwise takes the last number in the text.
    """
    if not text:
        return None
    for pattern in (r"\\boxed\{([^}]*)\}", r"####\s*([^\n]*)", r"answer is[:\s]*\$?([^\n]*)"):
        m = re.findall(pattern, text, flags=re.IGNORECASE)
        if m:
            nums = re.findall(_NUM, m[-1])
            if nums:
                return _to_float(nums[-1])
    nums = re.findall(_NUM, text)
    return _to_float(nums[-1]) if nums else None


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def score_numeric(completion: str, answer, tol: float = 1e-6) -> float:
    """1.0 if the final number in ``completion`` equals ``answer``."""
    pred = extract_number(completion)
    gold = answer if isinstance(answer, (int, float)) else extract_number(str(answer))
    return float(pred is not None and gold is not None and abs(pred - gold) <= tol * max(1.0, abs(gold)))


def numeric_match(task: Task, completion: str, tol: float = 1e-6) -> float:
    """1.0 if the final number in the completion equals ``task.answer``."""
    return score_numeric(completion, task.answer, tol)


def completion_text(completion) -> str:
    """TRL passes chat completions as message lists; return the text."""
    if isinstance(completion, list):
        return "".join(m.get("content", "") for m in completion if isinstance(m, dict))
    return completion


def exact_match(task: Task, completion: str) -> float:
    return float(completion.strip() == str(task.answer).strip())

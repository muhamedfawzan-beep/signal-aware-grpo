"""The three things a signal profile needs: tasks, a policy that samples
answers, and a reward that scores them. Anything with these shapes works --
a Hugging Face model, a vLLM engine, an API endpoint, unit tests, an LLM judge.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class Task:
    """One RL prompt. ``prompt`` is a string or a list of chat messages."""
    prompt: Any
    answer: Any = None
    id: str = ""
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        if not self.id:  # stable content hash, so scores can be cached and reused
            blob = json.dumps([self.prompt, self.answer], sort_keys=True, default=str)
            object.__setattr__(self, "id", hashlib.sha1(blob.encode()).hexdigest()[:16])


@runtime_checkable
class Policy(Protocol):
    def sample(self, prompts: Sequence[Any], n: int) -> list[list[str]]:
        """Return ``n`` sampled completions for each prompt."""


@runtime_checkable
class RewardFn(Protocol):
    def __call__(self, task: Task, completion: str) -> float:
        """Score one completion. Binary rewards are 0/1; graded rewards are
        turned into pass/fail with a threshold when profiling."""

"""Arithmetic tasks with a binary (exact-match) reward.

Each task is one fixed prompt such as ``345+678=`` with one correct answer.
Families differ in difficulty, so a partly trained model ends up with pass
rates spread over the whole range from 0 to 1 -- which is what we need to
study how much learning signal a dataset carries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

CHARS = "0123456789+-*="
PAD, EOS = len(CHARS), len(CHARS) + 1
VOCAB = len(CHARS) + 2
STOI = {c: i for i, c in enumerate(CHARS)}

PROMPT_LEN = 12  # longest prompt: "ddddd+ddddd="
ANSWER_LEN = 7   # longest answer: 6 digits + EOS

# name -> (operator, digits of a, digits of b)
FAMILIES = {
    "add2": ("+", 2, 2),
    "add3": ("+", 3, 3),
    "add4": ("+", 4, 4),
    "add5": ("+", 5, 5),
    "sub2": ("-", 2, 2),
    "sub3": ("-", 3, 3),
    "sub4": ("-", 4, 4),
    "mul12": ("*", 1, 2),
    "mul22": ("*", 2, 2),
}
FAMILY_NAMES = list(FAMILIES)


@dataclass
class TaskSet:
    prompts: torch.Tensor  # [N, PROMPT_LEN] left-padded token ids
    answers: torch.Tensor  # [N, ANSWER_LEN] answer + EOS, right-padded
    family: torch.Tensor   # [N] index into FAMILY_NAMES
    keys: np.ndarray       # [N] unique integer id of (family, a, b)

    def __len__(self) -> int:
        return len(self.prompts)

    def subset(self, idx) -> "TaskSet":
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        return TaskSet(self.prompts[idx_t], self.answers[idx_t],
                       self.family[idx_t], self.keys[idx_t.numpy()])


def _digits(rng: np.random.Generator, d: int, n: int) -> np.ndarray:
    return rng.integers(10 ** (d - 1), 10 ** d, size=n)


def _encode(fam: int, a: int, b: int):
    op = FAMILIES[FAMILY_NAMES[fam]][0]
    ans = a + b if op == "+" else a - b if op == "-" else a * b
    p = [STOI[c] for c in f"{a}{op}{b}="]
    y = [STOI[c] for c in str(ans)] + [EOS]
    return [PAD] * (PROMPT_LEN - len(p)) + p, y + [PAD] * (ANSWER_LEN - len(y))


def generate(n: int, mix: dict[str, float], rng: np.random.Generator,
             exclude: np.ndarray | None = None, unique: bool = True) -> TaskSet:
    """Draw ``n`` tasks with family proportions ``mix``.

    ``exclude`` is an array of task keys that must not appear (used to keep
    the pretraining data, the RL pool and the test set disjoint).
    """
    names = list(mix)
    probs = np.array([mix[k] for k in names], dtype=float)
    probs /= probs.sum()
    fams, As, Bs, keys = [], [], [], []
    seen = set() if exclude is None else set(exclude.tolist())
    while len(keys) < n:
        m = 2 * (n - len(keys)) + 64
        f = np.array([FAMILY_NAMES.index(x) for x in rng.choice(names, size=m, p=probs)])
        a = np.zeros(m, dtype=np.int64)
        b = np.zeros(m, dtype=np.int64)
        for fi in np.unique(f):
            op, da, db = FAMILIES[FAMILY_NAMES[fi]]
            sel = f == fi
            a[sel], b[sel] = _digits(rng, da, sel.sum()), _digits(rng, db, sel.sum())
            if op == "-":  # keep answers non-negative
                lo, hi = np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel])
                a[sel], b[sel] = hi, lo
        key = f.astype(np.int64) * 10 ** 12 + a * 10 ** 6 + b
        for fi, ai, bi, ki in zip(f, a, b, key):
            if len(keys) == n:
                break
            ki = int(ki)
            if unique or exclude is not None:
                if ki in seen:
                    continue
                if unique:
                    seen.add(ki)
            fams.append(int(fi)); As.append(int(ai)); Bs.append(int(bi)); keys.append(ki)
    enc = [_encode(f, a, b) for f, a, b in zip(fams, As, Bs)]
    return TaskSet(torch.tensor([e[0] for e in enc]), torch.tensor([e[1] for e in enc]),
                   torch.tensor(fams), np.array(keys, dtype=np.int64))


def is_correct(generated: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
    """Exact match up to and including the answer's EOS. Shapes [..., ANSWER_LEN]."""
    needed = (answers != PAD)
    return ((generated == answers) | ~needed).all(-1)


def decode(ids) -> str:
    return "".join(CHARS[i] for i in ids if i < len(CHARS))

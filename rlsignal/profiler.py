"""Signal profiling: how much GRPO learning signal does a dataset carry for a
given model?

    report = profile(policy, tasks, reward_fn, n=4, group=8)
    print(report.summary_text())
    keep = report.select(fraction=0.3)      # task ids worth training on
    report.save("profile/")                  # tasks.csv + summary.json

For counts you already have (e.g. from earlier rollouts), use
``profile_counts(task_ids, k, n, group)``.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .betabinom import BetaMixture, Posterior, beta_p_live, moment_match
from .interfaces import Policy, RewardFn, Task


@dataclass
class SignalReport:
    task_ids: list[str]
    k: np.ndarray            # passes per task
    n: np.ndarray            # samples per task
    group: int               # GRPO group size the signal is computed for
    prior: BetaMixture
    posterior: Posterior
    bic_table: list[dict]
    meta: dict = field(default_factory=dict)

    # per-task quantities -------------------------------------------------
    @property
    def pass_rate(self) -> np.ndarray:
        return self.posterior.mean()

    @property
    def p_live(self) -> np.ndarray:
        """P(a group of ``group`` completions has mixed rewards), per task."""
        return self.posterior.p_live(self.group)

    @property
    def signal(self) -> np.ndarray:
        """Posterior mean of p(1-p), the reward variance, per task."""
        return self.posterior.signal()

    # dataset quantities --------------------------------------------------
    def dataset_summary(self, draws: int = 2000, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        p = self.posterior.sample(draws, rng)
        g = self.group

        def ci(v):
            return {"mean": float(v.mean()), "lo": float(np.quantile(v, .025)), "hi": float(np.quantile(v, .975))}
        return {
            "tasks": len(self.task_ids),
            "samples": int(self.n.sum()),
            "group": g,
            "live_group_share": ci((1 - p ** g - (1 - p) ** g).mean(1)),
            "mean_reward_variance": ci((p * (1 - p)).mean(1)),
            "share_always_fail": ci((p < 0.02).mean(1)),
            "share_always_pass": ci((p > 0.98).mean(1)),
            "mean_pass_rate": ci(p.mean(1)),
            "mixture_components": len(self.prior.w),
        }

    def summary_text(self) -> str:
        s = self.dataset_summary()
        f = lambda d: f"{d['mean']:.1%} [{d['lo']:.1%}, {d['hi']:.1%}]"  # noqa: E731
        return (f"{s['tasks']:,} tasks, {s['samples']:,} samples, group size {s['group']}\n"
                f"  live groups (give a gradient): {f(s['live_group_share'])}\n"
                f"  always fail:                   {f(s['share_always_fail'])}\n"
                f"  always pass:                   {f(s['share_always_pass'])}\n"
                f"  mean pass rate:                {f(s['mean_pass_rate'])}")

    def select(self, fraction: float | None = None, count: int | None = None,
               min_p_live: float | None = None) -> list[str]:
        """Task ids ranked by P(live), cut by fraction, count or threshold."""
        order = np.argsort(-self.p_live, kind="stable")
        if min_p_live is not None:
            order = order[self.p_live[order] >= min_p_live]
        if fraction is not None:
            count = int(round(fraction * len(self.task_ids)))
        if count is not None:
            order = order[:count]
        return [self.task_ids[i] for i in order]

    def online_prior(self) -> tuple[np.ndarray, np.ndarray]:
        """Single-Beta (a, b) per task, to start an ``OnlineScores`` sampler."""
        return moment_match(self.posterior.mean(), self.posterior.var())

    # persistence -----------------------------------------------------------
    def save(self, out: str | Path) -> None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "tasks.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["task_id", "k", "n", "pass_rate", "reward_variance", "p_live"])
            for row in zip(self.task_ids, self.k, self.n, self.pass_rate, self.signal, self.p_live):
                w.writerow([row[0], int(row[1]), int(row[2]), *(f"{x:.5f}" for x in row[3:])])
        json.dump({"summary": self.dataset_summary(), "bic": self.bic_table, "meta": self.meta,
                   "prior": {"w": self.prior.w.tolist(), "alpha": self.prior.alpha.tolist(),
                             "beta": self.prior.beta.tolist()}},
                  open(out / "summary.json", "w"), indent=2)


def profile_counts(task_ids: Sequence[str], k, n, group: int = 8, max_components: int = 4,
                   meta: dict | None = None) -> SignalReport:
    """Fit the Beta-binomial model to pass counts you already have."""
    k = np.asarray(k, dtype=float)
    n = np.broadcast_to(np.asarray(n, dtype=float), k.shape).copy()
    prior, table = BetaMixture.select(k, n, max_components=max_components)
    return SignalReport(list(task_ids), k, n, group, prior, prior.posterior(k, n), table, meta or {})


def profile(policy: Policy, tasks: Sequence[Task], reward_fn: RewardFn, n: int = 4, group: int = 8,
            threshold: float = 0.5, chunk: int = 64, max_components: int = 4,
            progress: bool = True) -> SignalReport:
    """Sample ``n`` completions per task, score them and fit the model.

    Graded rewards count as a pass when ``reward >= threshold``.
    """
    k = np.zeros(len(tasks))
    t0 = time.time()
    for s in range(0, len(tasks), chunk):
        batch = tasks[s:s + chunk]
        completions = policy.sample([t.prompt for t in batch], n)
        for i, (task, comps) in enumerate(zip(batch, completions)):
            k[s + i] = sum(reward_fn(task, c) >= threshold for c in comps)
        if progress:
            done = min(s + chunk, len(tasks))
            print(f"\rprofiled {done}/{len(tasks)} tasks  ({time.time() - t0:.0f}s)", end="", flush=True)
    if progress:
        print()
    return profile_counts([t.id for t in tasks], k, n, group, max_components,
                          meta={"n": n, "threshold": threshold, "seconds": time.time() - t0})


__all__ = ["SignalReport", "profile", "profile_counts", "beta_p_live"]

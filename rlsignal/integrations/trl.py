"""Signal-aware sampling for TRL's ``GRPOTrainer`` (tested with TRL 1.20).

Two pieces:

* ``SignalTracker`` keeps a Beta posterior over each task's pass rate. It wraps
  your reward function, so every group of rollouts TRL already scores becomes
  a free Binomial observation of that task -- no extra generation.
* ``SignalAwareGRPOTrainer`` draws each generation batch in proportion to the
  posterior probability that a task's group will have mixed rewards (i.e. give
  a non-zero GRPO gradient), plus a small floor so solved tasks are revisited.

Usage::

    dataset = dataset.add_column("task_index", list(range(len(dataset))))
    tracker = SignalTracker.from_report(report, num_generations=8)   # or SignalTracker.uninformed(...)
    trainer = SignalAwareGRPOTrainer(
        model=..., args=GRPOConfig(..., num_generations=8),
        reward_funcs=tracker.wrap(my_reward), train_dataset=dataset, tracker=tracker)

To measure a uniform baseline the same way, use the normal ``GRPOTrainer``
with ``reward_funcs=tracker.wrap(my_reward)``: the tracker only observes.

Notes: the dataloader is fetched one batch ahead (accelerate), so the sampler
works from estimates that are at most one generation batch old. Multi-GPU runs
use the same seed on every process, so all processes draw the same prompts, as
TRL requires; each process updates its tracker from its own share of rollouts.
"""
from __future__ import annotations

import functools
from collections import defaultdict

import numpy as np

from torch.utils.data import Sampler

from ..betabinom import OnlineScores

try:  # optional dependency
    from trl import GRPOTrainer
except ImportError:  # pragma: no cover
    GRPOTrainer = object


class SignalTracker:
    def __init__(self, a, b, num_generations: int, decay: float = 0.5, floor: float = 0.02,
                 threshold: float = 0.5, column: str = "task_index"):
        self.scores = OnlineScores(a, b, num_generations, decay=decay, floor=floor)
        self.threshold, self.column = threshold, column
        self.updates = 0
        self.last_live_share = float("nan")

    @classmethod
    def from_report(cls, report, num_generations: int, **kw) -> "SignalTracker":
        a, b = report.online_prior()
        return cls(a, b, num_generations, **kw)

    @classmethod
    def uninformed(cls, n_tasks: int, num_generations: int, a: float = 1.0, b: float = 1.0,
                   **kw) -> "SignalTracker":
        """Flat Beta(a, b) prior for every task: no up-front profiling needed."""
        return cls(np.full(n_tasks, a), np.full(n_tasks, b), num_generations, **kw)

    # ---- observing rewards ---------------------------------------------------
    def observe(self, task_index, rewards) -> dict:
        passes, counts = defaultdict(float), defaultdict(int)
        for i, r in zip(task_index, rewards):
            if r is None or (isinstance(r, float) and np.isnan(r)):
                continue
            passes[int(i)] += float(r >= self.threshold)
            counts[int(i)] += 1
        if not counts:
            return {}
        idx = np.fromiter(counts, dtype=int)
        k = np.array([passes[i] for i in idx])
        m = np.array([counts[i] for i in idx], dtype=float)
        self.scores.update(idx, k, m)
        self.updates += 1
        self.last_live_share = float(((k > 0) & (k < m)).mean())
        return {"signal/live_groups": self.last_live_share,
                "signal/pool_mean_p_live": float(self.scores.p_live().mean())}

    def wrap(self, reward_func):
        """Return a TRL reward function that also feeds this tracker."""
        @functools.wraps(reward_func)
        def wrapped(prompts, completions, **kwargs):
            rewards = reward_func(prompts=prompts, completions=completions, **kwargs)
            if self.column not in kwargs:
                raise KeyError(f"dataset needs a '{self.column}' column (row position) for signal tracking")
            stats = self.observe(kwargs[self.column], rewards)
            log = kwargs.get("log_metric")
            if log is not None:
                for name, value in stats.items():
                    log(name, value)
            return rewards
        return wrapped


class SignalAwareRepeatSampler(Sampler):
    """Drop-in for TRL's ``RepeatSampler``: same output layout, but each chunk
    of ``batch_size`` prompts is drawn from the tracker instead of a shuffle."""

    def __init__(self, tracker: SignalTracker, num_samples: int, mini_repeat_count: int,
                 batch_size: int = 1, repeat_count: int = 1, seed: int | None = None):
        if len(tracker.scores.a) != num_samples:
            raise ValueError("tracker size does not match the dataset")
        self.tracker, self.num_samples = tracker, num_samples
        self.mini_repeat_count, self.batch_size, self.repeat_count = mini_repeat_count, batch_size, repeat_count
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        for _ in range(self.num_samples // self.batch_size):
            chunk = self.tracker.scores.draw(self.batch_size, self.rng).tolist()  # drawn lazily, per batch
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self):
        return (self.num_samples // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count


class SignalAwareGRPOTrainer(GRPOTrainer):
    """``GRPOTrainer`` whose training prompts are chosen by a ``SignalTracker``."""

    def __init__(self, *args, tracker: SignalTracker, **kwargs):
        self.tracker = tracker
        super().__init__(*args, **kwargs)

    def _get_train_sampler(self, dataset=None):
        dataset = self.train_dataset if dataset is None else dataset
        return SignalAwareRepeatSampler(
            self.tracker, num_samples=len(dataset), mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            seed=self.args.seed,
        )


__all__ = ["SignalTracker", "SignalAwareRepeatSampler", "SignalAwareGRPOTrainer"]


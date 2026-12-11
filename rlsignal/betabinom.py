"""Beta-binomial model of task pass rates, and the signal measures built on it.

Model
-----
    p_i  ~ sum_c w_c * Beta(alpha_c, beta_c)     pass rate of task i
    k_i  ~ Binomial(n, p_i)                      passes in n samples

The prior (weights and Beta parameters) is fitted to the whole dataset by
maximum marginal likelihood (empirical Bayes), using EM for the mixture.
With one component this is the plain Beta-binomial model. The posterior for
each task is again a mixture of Betas, so everything below is closed form.

Signal
------
For a group of G samples with binary rewards:

* ``p(1-p)``                       reward variance, the size of the GRPO signal
* ``1 - p^G - (1-p)^G``            probability the group is "live", i.e. not
                                    all-pass or all-fail, so it gives a gradient
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, logsumexp


def _log_binom(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def _log_bb(k, n, a, b):
    """log Beta-binomial pmf."""
    return _log_binom(n, k) + betaln(k + a, n - k + b) - betaln(a, b)


@dataclass
class BetaMixture:
    w: np.ndarray      # [C] mixture weights
    alpha: np.ndarray  # [C]
    beta: np.ndarray   # [C]

    # ---- fitting -------------------------------------------------------
    @staticmethod
    def fit(k, n: int, components: int = 1, iters: int = 200, seed: int = 0) -> "BetaMixture":
        k = np.asarray(k, dtype=float)
        counts = np.bincount(k.astype(int), minlength=n + 1).astype(float)  # sufficient statistic
        ks = np.arange(n + 1, dtype=float)
        rng = np.random.default_rng(seed)
        # spread the starting components over [0, 1]
        mu = (np.arange(components) + 0.5) / components
        alpha, beta = mu * 4 + rng.uniform(0, .1, components), (1 - mu) * 4 + rng.uniform(0, .1, components)
        w = np.full(components, 1 / components)
        prev = -np.inf
        for _ in range(iters):
            logp = np.log(w)[:, None] + _log_bb(ks[None], n, alpha[:, None], beta[:, None])  # [C, n+1]
            ll = float(counts @ logsumexp(logp, axis=0))
            resp = np.exp(logp - logsumexp(logp, axis=0)) * counts                            # [C, n+1]
            w = np.clip(resp.sum(1) / counts.sum(), 1e-8, None)
            w /= w.sum()
            for c in range(components):
                def nll(theta, r=resp[c]):
                    a, b = np.exp(theta)
                    return -(r @ (betaln(ks + a, n - ks + b) - betaln(a, b)))
                res = minimize(nll, np.log([alpha[c], beta[c]]), method="L-BFGS-B",
                               bounds=[(-7, 7)] * 2)
                alpha[c], beta[c] = np.exp(res.x)
            if ll - prev < 1e-7 * abs(ll):
                break
            prev = ll
        return BetaMixture(w, alpha, beta)

    def log_likelihood(self, k, n: int) -> float:
        k = np.asarray(k, dtype=float)[:, None]
        return float(logsumexp(np.log(self.w) + _log_bb(k, n, self.alpha, self.beta), axis=1).sum())

    def pmf(self, n: int) -> np.ndarray:
        """Predicted distribution of the pass count k in n samples."""
        ks = np.arange(n + 1)[:, None]
        return np.exp(logsumexp(np.log(self.w) + _log_bb(ks, n, self.alpha, self.beta), axis=1))

    def n_params(self) -> int:
        return 3 * len(self.w) - 1

    # ---- posterior -----------------------------------------------------
    def posterior(self, k, n: int) -> "Posterior":
        k = np.asarray(k, dtype=float)[:, None]
        logw = np.log(self.w) + _log_bb(k, n, self.alpha, self.beta)
        w = np.exp(logw - logsumexp(logw, axis=1, keepdims=True))
        return Posterior(w, self.alpha + k, self.beta + (n - k))


@dataclass
class Posterior:
    """Per-task posterior over the pass rate: a mixture of Betas. Arrays are [N, C]."""
    w: np.ndarray
    a: np.ndarray
    b: np.ndarray

    def _mix(self, x):
        return (self.w * x).sum(1)

    def mean(self) -> np.ndarray:
        return self._mix(self.a / (self.a + self.b))

    def var(self) -> np.ndarray:
        s = self.a + self.b
        second = self._mix(self.a * (self.a + 1) / (s * (s + 1)))
        return second - self.mean() ** 2

    def signal(self) -> np.ndarray:
        """Posterior mean of p(1-p)."""
        s = self.a + self.b
        return self._mix(self.a * self.b / (s * (s + 1)))

    def p_live(self, group: int) -> np.ndarray:
        """Posterior probability that a group of ``group`` samples has mixed rewards."""
        all_pass = np.exp(betaln(self.a + group, self.b) - betaln(self.a, self.b))
        all_fail = np.exp(betaln(self.a, self.b + group) - betaln(self.a, self.b))
        return self._mix(1 - all_pass - all_fail)

    def sample(self, draws: int, rng: np.random.Generator) -> np.ndarray:
        """[draws, N] samples of the pass rates."""
        N, C = self.w.shape
        comp = (rng.random((draws, N, 1)) > np.cumsum(self.w, 1)[None]).sum(-1).clip(max=C - 1)
        rows = np.arange(N)[None]
        return rng.beta(self.a[rows, comp], self.b[rows, comp])


def beta_p_live(a, b, group: int) -> np.ndarray:
    """P(group of size ``group`` has mixed rewards) under p ~ Beta(a, b)."""
    all_pass = np.exp(betaln(a + group, b) - betaln(a, b))
    all_fail = np.exp(betaln(a, b + group) - betaln(a, b))
    return 1 - all_pass - all_fail


def moment_match(mean, var, min_strength: float = 0.5):
    """Single Beta(a, b) with the given mean and variance."""
    mean = np.clip(mean, 1e-4, 1 - 1e-4)
    s = np.maximum(mean * (1 - mean) / np.maximum(var, 1e-8) - 1, min_strength)
    return mean * s, (1 - mean) * s


class OnlineScores:
    """Per-task Beta posteriors kept up to date from the GRPO rollouts.

    Each group of G rollouts is a Binomial(G, p_i) observation of task i, so
    the posterior update is free. Old evidence is discounted by ``decay``
    because the policy -- and so p_i -- keeps changing during training.
    """

    def __init__(self, a, b, group: int, decay: float = 0.5, floor: float = 0.02):
        self.a, self.b = np.asarray(a, float).copy(), np.asarray(b, float).copy()
        self.group, self.decay, self.floor = group, decay, floor

    def p_live(self) -> np.ndarray:
        return beta_p_live(self.a, self.b, self.group)

    def draw(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Tasks for the next batch, chosen with probability proportional to
        P(live) plus a small floor so stale 'dead' tasks are revisited."""
        w = self.p_live() + self.floor
        return rng.choice(len(w), size, replace=False, p=w / w.sum())

    def update(self, idx, k) -> None:
        self.a[idx] = self.decay * self.a[idx] + k
        self.b[idx] = self.decay * self.b[idx] + (self.group - k)


# ---- simple estimators of p(1-p) used as baselines ---------------------------
def plugin_signal(k, n: int) -> np.ndarray:
    """Plug in the raw pass rate: (k/n)(1 - k/n). Biased low by a factor (n-1)/n."""
    p = np.asarray(k, dtype=float) / n
    return p * (1 - p)


def unbiased_signal(k, n: int) -> np.ndarray:
    """Unbiased estimate of p(1-p): k(n-k) / (n(n-1))."""
    k = np.asarray(k, dtype=float)
    return k * (n - k) / (n * (n - 1))


def dataset_signal(post: Posterior, group: int, draws: int = 2000, seed: int = 0) -> dict:
    """Dataset-level summaries with 95% credible intervals."""
    rng = np.random.default_rng(seed)
    p = post.sample(draws, rng)
    out = {}
    for name, v in {
        "mean_p(1-p)": (p * (1 - p)).mean(1),
        "frac_live_groups": (1 - p ** group - (1 - p) ** group).mean(1),
        "frac_dead_fail(p<0.02)": (p < 0.02).mean(1),
        "frac_dead_pass(p>0.98)": (p > 0.98).mean(1),
    }.items():
        out[name] = {"mean": float(v.mean()), "lo": float(np.quantile(v, .025)),
                     "hi": float(np.quantile(v, .975))}
    return out

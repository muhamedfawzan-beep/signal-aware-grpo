import numpy as np
import pytest

from rlsignal.betabinom import BetaMixture
from rlsignal.integrations.trl import SignalAwareRepeatSampler, SignalTracker
from rlsignal.interfaces import Policy, Task
from rlsignal.policies import CallablePolicy
from rlsignal.profiler import profile, profile_counts
from rlsignal.rewards import extract_number, numeric_match


def test_task_ids_are_stable_hashes():
    assert Task("2+2=", 4).id == Task("2+2=", 4).id
    assert Task("2+2=", 4).id != Task("2+3=", 5).id
    assert Task("x", 1, id="custom").id == "custom"


@pytest.mark.parametrize("text,expected", [
    ("so the total is 1,234 apples", 1234.0),
    ("#### 72", 72.0),
    ("The answer is $-3.5.", -3.5),
    ("first 10, then \\boxed{42} and 7", 42.0),
    ("no digits here", None),
])
def test_extract_number(text, expected):
    assert extract_number(text) == expected


def test_numeric_match_handles_gsm8k_answers():
    t = Task("q", "Natalia sold 48 ... #### 72")
    assert numeric_match(t, "... so she sold 72 clips.") == 1.0
    assert numeric_match(t, "... 71") == 0.0


def test_fit_with_unequal_sample_sizes():
    rng = np.random.default_rng(0)
    p = rng.beta(0.8, 1.6, 20000)
    n = rng.choice([2, 4, 16], size=p.size)
    fit = BetaMixture.fit(rng.binomial(n, p), n, components=1)
    assert abs(fit.alpha[0] - 0.8) < 0.08 and abs(fit.beta[0] - 1.6) < 0.15


def test_profile_counts_recovers_dataset_signal():
    rng = np.random.default_rng(1)
    p = np.concatenate([rng.beta(.3, 4, 3000), rng.beta(4, .3, 3000), rng.beta(2, 2, 2000)])
    true_live = (1 - p ** 8 - (1 - p) ** 8).mean()
    rep = profile_counts([str(i) for i in range(p.size)], rng.binomial(2, p), 2, group=8)
    s = rep.dataset_summary()["live_group_share"]
    assert abs(s["mean"] - true_live) < 0.03
    assert len(rep.select(fraction=0.25)) == 2000


def test_profile_end_to_end_with_fake_policy(tmp_path):
    rng = np.random.default_rng(2)
    rates = {str(i): r for i, r in enumerate(rng.uniform(0, 1, 200))}
    tasks = [Task(f"q{i}", i, id=str(i)) for i in range(200)]

    def sample(prompts, n):
        return [["right" if rng.random() < rates[p[1:]] else "wrong" for _ in range(n)] for p in prompts]

    pol = CallablePolicy(sample)
    assert isinstance(pol, Policy)
    rep = profile(pol, tasks, lambda t, c: float(c == "right"), n=4, progress=False)
    rep.save(tmp_path)
    assert (tmp_path / "tasks.csv").exists() and (tmp_path / "summary.json").exists()
    # tasks with higher true pass rate get higher posterior means on average
    assert np.corrcoef(rep.pass_rate, [rates[t] for t in rep.task_ids])[0, 1] > 0.6


def test_tracker_and_sampler_layout():
    tr = SignalTracker.uninformed(20, num_generations=4)
    stats = tr.observe([3] * 4 + [5] * 4, [1, 0, 1, 0, 1, 1, 1, 1])
    assert stats["signal/live_groups"] == 0.5          # task 3 mixed, task 5 all pass
    assert tr.scores.a[5] > tr.scores.b[5]
    s = SignalAwareRepeatSampler(tr, 20, mini_repeat_count=4, batch_size=5, repeat_count=2, seed=0)
    out = list(s)
    assert len(out) == len(s) == 4 * 5 * 4 * 2
    block = out[:40]                                    # one chunk, repeated twice
    assert block[:20] == block[20:]
    assert all(len(set(block[i:i + 4])) == 1 for i in range(0, 20, 4))
    assert len(set(block[:20])) == 5                    # distinct prompts within a chunk


def test_wrapped_reward_needs_task_index():
    tr = SignalTracker.uninformed(4, num_generations=2)
    f = tr.wrap(lambda prompts, completions, **kw: [1.0] * len(completions))
    assert f(prompts=["a", "a"], completions=["x", "y"], task_index=[0, 0]) == [1.0, 1.0]
    with pytest.raises(KeyError):
        f(prompts=["a"], completions=["x"])

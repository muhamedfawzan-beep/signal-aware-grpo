import numpy as np
import torch

from rlsignal.betabinom import BetaMixture, plugin_signal, unbiased_signal
from rlsignal.model import TinyGPT, live_token_mask
from rlsignal.tasks import EOS, PAD, FAMILY_NAMES, decode, generate, is_correct


def test_tasks_are_correct_and_unique():
    ts = generate(2000, {f: 1 for f in FAMILY_NAMES}, np.random.default_rng(0))
    assert len(set(ts.keys.tolist())) == 2000
    for i in range(50):
        q = decode(ts.prompts[i].tolist())[:-1]
        assert str(eval(q)) == decode(ts.answers[i].tolist())


def test_exclude_keeps_sets_disjoint():
    rng = np.random.default_rng(1)
    a = generate(500, {"add2": 1}, rng)
    b = generate(500, {"add2": 1}, rng, exclude=a.keys)
    assert not set(a.keys.tolist()) & set(b.keys.tolist())


def test_is_correct_ignores_tokens_after_eos():
    ans = torch.tensor([[1, 2, EOS, PAD, PAD, PAD, PAD]])
    assert is_correct(torch.tensor([[1, 2, EOS, 5, 5, 5, 5]]), ans).item()
    assert not is_correct(torch.tensor([[1, 2, 3, EOS, 5, 5, 5]]), ans).item()


def test_live_token_mask():
    g = torch.tensor([[1, EOS, 3, EOS]])
    assert live_token_mask(g).tolist() == [[True, True, False, False]]


def test_model_shapes():
    m = TinyGPT()
    ts = generate(4, {"add2": 1}, np.random.default_rng(0))
    assert m.generate(ts.prompts).shape == ts.answers.shape
    assert m.answer_logits(ts.prompts, ts.answers).shape[:2] == ts.answers.shape


def test_beta_binomial_recovers_parameters():
    rng = np.random.default_rng(0)
    p = rng.beta(0.6, 1.4, size=20000)
    k = rng.binomial(16, p)
    fit = BetaMixture.fit(k, 16, components=1)
    assert abs(fit.alpha[0] - 0.6) < 0.05 and abs(fit.beta[0] - 1.4) < 0.1


def test_posterior_beats_plugin_on_signal():
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.beta(.3, 3, 6000), rng.beta(3, .3, 4000)])
    k = rng.binomial(8, p)
    true = p * (1 - p)
    post = BetaMixture.fit(k, 8, components=2).posterior(k, 8)
    mse = lambda est: float(((est - true) ** 2).mean())
    assert mse(post.signal()) < mse(unbiased_signal(k, 8)) < mse(plugin_signal(k, 8)) * 1.5
    # posterior mean of p(1-p) is unbiased on average across the dataset
    assert abs(post.signal().mean() - true.mean()) < 0.005

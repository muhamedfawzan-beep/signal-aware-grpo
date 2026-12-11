"""GRPO (Group Relative Policy Optimization) for binary rewards.

For each prompt we sample a group of G answers, score them 0/1, and use the
group-normalised reward as the advantage:

    A_i = (r_i - mean(r)) / (std(r) + eps)

If every answer in the group gets the same reward, all advantages are zero
and that prompt contributes no gradient. That is the effect this project
measures.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import TinyGPT, live_token_mask
from .tasks import TaskSet, is_correct


@torch.no_grad()
def pass_counts(model: TinyGPT, tasks: TaskSet, n_samples: int,
                temperature: float = 1.0, batch: int = 4096) -> torch.Tensor:
    """Number of correct answers out of ``n_samples`` samples, per task."""
    model.eval()
    out = torch.zeros(len(tasks), dtype=torch.long)
    per = max(1, batch // n_samples)
    for s in range(0, len(tasks), per):
        p = tasks.prompts[s:s + per].repeat_interleave(n_samples, 0)
        a = tasks.answers[s:s + per].repeat_interleave(n_samples, 0)
        ok = is_correct(model.generate(p, temperature), a)
        out[s:s + per] = ok.view(-1, n_samples).sum(1)
    return out


@torch.no_grad()
def greedy_accuracy(model: TinyGPT, tasks: TaskSet, batch: int = 4096) -> torch.Tensor:
    """Per-task 0/1 correctness under greedy decoding."""
    model.eval()
    oks = [is_correct(model.generate(tasks.prompts[s:s + batch], 0.0), tasks.answers[s:s + batch])
           for s in range(0, len(tasks), batch)]
    return torch.cat(oks).float()


def grpo_step(model: TinyGPT, opt: torch.optim.Optimizer, prompts: torch.Tensor,
              answers: torch.Tensor, group: int, temperature: float = 1.0,
              clip: float = 0.2, epochs: int = 1, eps: float = 1e-6,
              ref: TinyGPT | None = None, kl: float = 0.0) -> dict:
    """One GRPO update on a batch of prompts. Returns diagnostics.

    With ``ref`` and ``kl > 0`` a per-token KL penalty to the reference model
    is added (the k3 estimator used in the GRPO paper).
    """
    B = prompts.shape[0]
    p = prompts.repeat_interleave(group, 0)
    a = answers.repeat_interleave(group, 0)

    model.eval()
    with torch.no_grad():
        gen = model.generate(p, temperature)
        reward = is_correct(gen, a).float().view(B, group)
        mean, std = reward.mean(1, keepdim=True), reward.std(1, keepdim=True)
        adv = ((reward - mean) / (std + eps)).view(-1, 1)        # [B*G, 1]
        mask = live_token_mask(gen).float()
        old_logp = F.log_softmax(model.answer_logits(p, gen) / temperature, -1) \
            .gather(-1, gen[..., None]).squeeze(-1)
        use_kl = ref is not None and kl > 0
        if use_kl:
            ref_logp = F.log_softmax(ref.answer_logits(p, gen) / temperature, -1) \
                .gather(-1, gen[..., None]).squeeze(-1)

    model.train()
    for _ in range(epochs):
        logp = F.log_softmax(model.answer_logits(p, gen) / temperature, -1) \
            .gather(-1, gen[..., None]).squeeze(-1)
        ratio = (logp - old_logp).exp()
        surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
        per_tok = -surrogate
        if use_kl:
            d = ref_logp - logp
            per_tok = per_tok + kl * (d.exp() - d - 1)
        loss = (per_tok * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return {
        "reward": reward.mean().item(),
        # share of groups with mixed rewards, i.e. groups that produce a gradient
        "live_groups": (std.squeeze(1) > 0).float().mean().item(),
        "k": reward.sum(1).long().tolist(),  # passes per prompt, for online scoring
    }

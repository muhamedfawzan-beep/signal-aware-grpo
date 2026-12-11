"""Step 1: supervised warm-start, then build the RL pool and test set.

The warm-start is deliberately short and skewed towards easy families, so the
model ends up good at some tasks, hopeless at others and unsure in between --
the usual situation when RL starts from an SFT checkpoint.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rlsignal.model import TinyGPT
from rlsignal.tasks import FAMILY_NAMES, PAD, TaskSet, generate

ROOT = Path(__file__).resolve().parents[1]

# share of each family in the supervised data (hard families are rare)
SFT_MIX = {"add2": 4, "add3": 4, "add4": 2, "add5": 1, "sub2": 4, "sub3": 2,
           "sub4": 1, "mul12": 2, "mul22": 0.5}
# share of SFT answers in each family replaced by a plausible wrong answer
# (one digit changed). The model learns to make that slip at a family-specific
# rate, which RL can then train away: the "sharpening" regime of RL post-training.
SFT_NOISE = {"add2": 0.0, "add3": 0.0, "add4": 0.35, "add5": 0.0, "sub2": 0.0,
             "sub3": 0.5, "sub4": 0.35, "mul12": 0.5, "mul22": 0.0}
# the RL pool and the test set use the same, flatter mix
RL_MIX = {f: 1.0 for f in FAMILY_NAMES}


def add_noise(ts: TaskSet, noise: dict, rng: np.random.Generator) -> TaskSet:
    """Change one digit of the answer, at a family-specific rate."""
    ans = ts.answers.clone()
    q = torch.tensor([noise[f] for f in FAMILY_NAMES])[ts.family]
    hit = torch.from_numpy(rng.random(len(ans)) < q.numpy())
    is_digit = ans < 10
    # pick one digit position per row, uniformly among the answer's digits
    score = torch.from_numpy(rng.random(ans.shape)).float() * is_digit
    pos = score.argmax(1)
    rows = torch.arange(len(ans))
    shift = torch.from_numpy(rng.integers(1, 10, len(ans)))
    new = (ans[rows, pos] + shift) % 10
    ans[rows[hit], pos[hit]] = new[hit]
    return TaskSet(ts.prompts, ans, ts.family, ts.keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--pool", type=int, default=6000)
    ap.add_argument("--test", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    # disjoint splits: RL pool, test set, then SFT data that avoids both
    pool = generate(args.pool, RL_MIX, rng)
    test = generate(args.test, RL_MIX, rng, exclude=pool.keys)
    held = np.concatenate([pool.keys, test.keys])
    sft = generate(args.steps * args.batch, SFT_MIX, rng, exclude=held, unique=False)
    sft = add_noise(sft, SFT_NOISE, rng)

    model = TinyGPT()
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.steps, pct_start=0.1)
    t0 = time.time()
    for step in range(args.steps):
        sl = slice(step * args.batch, (step + 1) * args.batch)
        p, a = sft.prompts[sl], sft.answers[sl]
        model.train()
        logits = model.answer_logits(p, a)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), a.reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == args.steps - 1:
            print(f"step {step:5d}  loss {loss.item():.3f}  {time.time() - t0:.0f}s", flush=True)

    torch.save(model.state_dict(), out / "sft.pt")
    torch.save({"pool": pool, "test": test}, out / "splits.pt")
    json.dump(vars(args), open(out / "pretrain_args.json", "w"), indent=2)


if __name__ == "__main__":
    main()

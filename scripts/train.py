"""Step 3: GRPO from the same warm-start on different training sets.

  all       every task in the pool, sampled uniformly
  random    a random subset, the same size as the high-signal set
  signal    the tasks with the highest posterior probability of a live group,
            chosen once before training
  adaptive  the whole pool, but each batch is drawn in proportion to an
            online Beta posterior of P(live), updated from the GRPO rollouts

All arms use the same batch size, group size and learning rate, and are
evaluated on the same held-out test set, which keeps the full task mix.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rlsignal.betabinom import OnlineScores, moment_match
from rlsignal.grpo import greedy_accuracy, grpo_step, pass_counts
from rlsignal.model import TinyGPT

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["all", "random", "signal", "adaptive"]


def choose(arm: str, scores: dict, size: int, seed: int) -> np.ndarray:
    n = len(scores["k"])
    if arm in ("all", "adaptive"):
        return np.arange(n)
    if arm == "random":
        return np.random.default_rng(1000 + seed).choice(n, size, replace=False)
    if arm == "signal":
        return np.argsort(-scores["p_live"], kind="stable")[:size]
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=1200, help="subset size for random / signal")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64, help="prompts per step")
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl", type=float, default=0.0, help="KL penalty to the warm-start model")
    ap.add_argument("--decay", type=float, default=0.5, help="adaptive: discount on old evidence")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_samples", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="", help="suffix for the output file")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    res = ROOT / "results"
    splits = torch.load(res / "splits.pt", weights_only=False)
    scores = torch.load(res / "pool_scores.pt", weights_only=False)
    pool, test = splits["pool"], splits["test"]
    idx = choose(args.arm, scores, args.size, args.seed)
    train = pool.subset(idx)
    online = None
    if args.arm == "adaptive":
        a, b = moment_match(scores["post_mean"], scores["post_var"])
        online = OnlineScores(a, b, args.group, decay=args.decay)

    model = TinyGPT()
    model.load_state_dict(torch.load(res / "sft.pt"))
    ref = TinyGPT()
    ref.load_state_dict(torch.load(res / "sft.pt"))
    ref.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    n_fam = int(test.family.max()) + 1

    def evaluate(step):
        torch.manual_seed(10_000 + step)
        greedy = greedy_accuracy(model, test)
        sampled = pass_counts(model, test, args.eval_samples).float() / args.eval_samples
        fam = test.family
        return {"step": step, "greedy": greedy.mean().item(), "sampled": sampled.mean().item(),
                "greedy_by_family": [greedy[fam == f].mean().item() for f in range(n_fam)],
                "sampled_by_family": [sampled[fam == f].mean().item() for f in range(n_fam)]}

    log = {"args": vars(args), "evals": [], "train": [],
           "subset_mean_p_live": float(scores["p_live"][idx].mean())}
    t0 = time.time()
    log["evals"].append(evaluate(0))
    order = np.array([], dtype=int)
    for step in range(1, args.steps + 1):
        if online is not None:
            b = online.draw(args.batch, rng)
        else:
            if len(order) < args.batch:  # epochs over the training set, reshuffled each pass
                order = np.concatenate([order, rng.permutation(len(train))])
            b, order = order[:args.batch], order[args.batch:]
        torch.manual_seed(args.seed * 100_003 + step)
        stats = grpo_step(model, opt, train.prompts[b], train.answers[b], args.group,
                          ref=ref, kl=args.kl)
        k = np.array(stats.pop("k"))
        if online is not None:
            online.update(b, k)
        log["train"].append({"step": step, **stats})
        if step % args.eval_every == 0:
            log["evals"].append(evaluate(step))
            e = log["evals"][-1]
            if step % (5 * args.eval_every) == 0:
                print(f"[{args.arm} s{args.seed}] step {step:4d}  sampled {e['sampled']:.3f}  "
                      f"greedy {e['greedy']:.3f}  live {stats['live_groups']:.2f}  "
                      f"{time.time() - t0:.0f}s", flush=True)

    (res / "runs").mkdir(exist_ok=True)
    json.dump(log, open(res / "runs" / f"{args.arm}_s{args.seed}{args.tag}.json", "w"))


if __name__ == "__main__":
    main()

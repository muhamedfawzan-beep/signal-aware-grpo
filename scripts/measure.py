"""Step 2: sample every task in the RL pool n times and fit the Beta-binomial.

Outputs results/measure.json and results/pool_scores.pt (per-task k and
posterior summaries), used by train.py to pick the high-signal subset.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rlsignal.betabinom import BetaMixture, dataset_signal, plugin_signal, unbiased_signal
from rlsignal.grpo import pass_counts
from rlsignal.model import TinyGPT
from rlsignal.tasks import FAMILY_NAMES

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16, help="samples per task for scoring")
    ap.add_argument("--n_ref", type=int, default=64, help="samples per task for the reference pass rate")
    ap.add_argument("--ref_tasks", type=int, default=6000, help="tasks given the expensive reference")
    ap.add_argument("--group", type=int, default=8, help="GRPO group size used in training")
    ap.add_argument("--max_components", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(1)

    res = ROOT / "results"
    splits = torch.load(res / "splits.pt", weights_only=False)
    pool = splits["pool"]
    model = TinyGPT()
    model.load_state_dict(torch.load(res / "sft.pt"))

    t0 = time.time()
    k = pass_counts(model, pool, args.n).numpy()
    print(f"scored {len(pool)} tasks x {args.n} samples in {time.time() - t0:.0f}s")

    # model choice: number of mixture components by BIC
    fits, table = {}, []
    for c in range(1, args.max_components + 1):
        f = BetaMixture.fit(k, args.n, components=c)
        ll = f.log_likelihood(k, args.n)
        bic = -2 * ll + f.n_params() * np.log(len(k))
        fits[c] = f
        table.append({"components": c, "loglik": ll, "bic": bic,
                      "w": f.w.tolist(), "alpha": f.alpha.tolist(), "beta": f.beta.tolist()})
        print(f"C={c}  loglik {ll:.1f}  BIC {bic:.1f}")
    best = min(table, key=lambda r: r["bic"])["components"]
    prior = fits[best]
    post = prior.posterior(k, args.n)

    # reference: many more samples on a random subset, to check the estimators
    rng = np.random.default_rng(0)
    ref_idx = np.sort(rng.choice(len(pool), min(args.ref_tasks, len(pool)), replace=False))
    t0 = time.time()
    k_ref = pass_counts(model, pool.subset(ref_idx), args.n_ref).numpy()
    print(f"reference: {args.ref_tasks} tasks x {args.n_ref} samples in {time.time() - t0:.0f}s")
    p_ref = k_ref / args.n_ref
    true_sig = p_ref * (1 - p_ref)
    kr = k[ref_idx]
    estimators = {
        "plug-in (k/n)(1-k/n)": plugin_signal(kr, args.n),
        "unbiased k(n-k)/(n(n-1))": unbiased_signal(kr, args.n),
        "Beta-binomial posterior": post.signal()[ref_idx],
    }
    est_eval = {name: {"rmse": float(np.sqrt(((e - true_sig) ** 2).mean())),
                       "bias": float((e - true_sig).mean())} for name, e in estimators.items()}
    for name, r in est_eval.items():
        print(f"  {name:28s} RMSE {r['rmse']:.4f}  bias {r['bias']:+.4f}")

    fam = pool.family.numpy()
    per_family = {}
    for i, name in enumerate(FAMILY_NAMES):
        sel = fam == i
        per_family[name] = {"tasks": int(sel.sum()), "mean_pass": float(k[sel].mean() / args.n),
                            "mean_signal": float(post.signal()[sel].mean()),
                            "frac_all_fail": float((k[sel] == 0).mean()),
                            "frac_all_pass": float((k[sel] == args.n).mean())}

    summary = {
        "n": args.n, "group": args.group, "tasks": len(pool), "best_components": best,
        "bic_table": table,
        "k_hist": np.bincount(k, minlength=args.n + 1).tolist(),
        "predicted_k_hist": (prior.pmf(args.n) * len(k)).tolist(),
        "dataset": dataset_signal(post, args.group),
        "estimators_vs_reference": est_eval,
        "per_family": per_family,
    }
    json.dump(summary, open(res / "measure.json", "w"), indent=2)
    torch.save({"k": k, "post_mean": post.mean(), "post_signal": post.signal(), "post_var": post.var(),
                "prior": {"w": prior.w, "alpha": prior.alpha, "beta": prior.beta},
                "p_live": post.p_live(args.group), "ref_idx": ref_idx, "k_ref": k_ref,
                "n": args.n, "n_ref": args.n_ref}, res / "pool_scores.pt")
    print(json.dumps(summary["dataset"], indent=1))
    for name, r in per_family.items():
        print(f"{name:6s} pass {r['mean_pass']:.2f}  all-fail {r['frac_all_fail']:.2f}  all-pass {r['frac_all_pass']:.2f}")


if __name__ == "__main__":
    main()

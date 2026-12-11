"""Step 4: figures and summary numbers for the README.

  figures/1_pass_rates.png      pass-count histogram + fitted Beta mixture; signal vs p
  figures/2_scoring_budget.png  how well each estimator picks high-signal tasks, by samples per task
  figures/3_training.png        held-out accuracy vs GRPO step, per arm
  figures/4_live_groups.png     share of groups that produce a gradient, per arm
  results/summary.json          the numbers quoted in the README
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.special import comb  # noqa: E402

from rlsignal.betabinom import BetaMixture, plugin_signal  # noqa: E402
from rlsignal.tasks import FAMILY_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# reference palette, light mode, slots in fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
ARMS = ["all", "random", "signal", "adaptive"]
LABEL = {"all": "All tasks", "random": "Random subset", "signal": "High-signal subset",
         "adaptive": "Adaptive (online posterior)"}
COLOR = dict(zip(ARMS, SERIES))

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "savefig.dpi": 200, "figure.facecolor": "white",
})


def p_live_unbiased(k, n, g):
    """Unbiased estimate of 1 - p^g - (1-p)^g from k passes in n samples."""
    return 1 - comb(k, g) / comb(n, g) - comb(n - k, g) / comb(n, g)


# ---------------------------------------------------------------- figure 1
def fig_pass_rates(meas, scores):
    n, g = meas["n"], meas["group"]
    obs = np.array(meas["k_hist"])
    pred = np.array(meas["predicted_k_hist"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ks = np.arange(n + 1)
    ax1.bar(ks, obs, width=0.8, color=SERIES[0], label="Observed tasks")
    ax1.plot(ks, pred, "o-", color=TEXT, ms=4, lw=1.5,
             label=f"Beta mixture fit ({meas['best_components']} components)")
    ax1.set_xlabel(f"Passes out of {n} samples")
    ax1.set_ylabel("Tasks")
    ax1.set_title(f"Pass counts for {meas['tasks']:,} RL tasks")
    ax1.legend(frameon=False, loc="upper center")
    ax1.set_xticks(ks[::2])

    p = np.linspace(0, 1, 201)
    ax2.plot(p, 4 * p * (1 - p), color=SERIES[0])
    ax2.plot(p, 1 - p ** g - (1 - p) ** g, color=SERIES[1])
    ax2.text(0.5, 0.55, "4·p(1−p)\nreward variance", color=TEXT, ha="center", fontsize=9)
    ax2.text(0.13, 0.93, f"P(group of {g}\nis mixed)", color=TEXT, ha="center", fontsize=9)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Signal (max = 1)")
    ax2.set_xlabel("Task pass rate p")
    ax2.set_title("Learning signal vs pass rate")
    fig.tight_layout()
    fig.savefig(FIG / "1_pass_rates.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_scoring_budget(scores, size=1200, group=8, reps=20):
    """Pick the top ``size`` tasks from a cheap score; grade them by a separate
    64-sample reference. Smaller n is simulated by subsampling the 16 draws
    without replacement (exact, because samples are exchangeable)."""
    k16, n16 = scores["k"], scores["n"]
    k_ref, n_ref = scores["k_ref"], scores["n_ref"]
    assert len(scores["ref_idx"]) == len(k16), "reference must cover the whole pool"
    truth = p_live_unbiased(k_ref, n_ref, group)
    rng = np.random.default_rng(0)
    budgets = [2, 4, 8, 16]
    out = {"budgets": budgets, "truth_dataset_live": float(truth.mean()),
           "dataset_live_posterior": [], "dataset_live_posterior_ci": [], "dataset_live_naive": [],
           "select_posterior": [], "select_plugin": [], "select_random": float(truth.mean()),
           "select_oracle": float(np.sort(truth)[-size:].mean())}
    for m in budgets:
        post_v, plug_v, ds_post, ds_ci, ds_naive = [], [], [], [], []
        for _ in range(reps if m < n16 else 1):
            km = k16 if m == n16 else rng.hypergeometric(k16, n16 - k16, m)
            jitter = rng.random(len(km)) * 1e-9  # break ties at random
            plug = plugin_signal(km, m) + jitter
            prior = BetaMixture.fit(km, m, components=3)
            posterior = prior.posterior(km, m)
            post = posterior.p_live(group) + jitter
            plug_v.append(truth[np.argsort(-plug)[:size]].mean())
            post_v.append(truth[np.argsort(-post)[:size]].mean())
            # dataset level: share of tasks whose group of `group` samples is mixed
            ds_post.append(posterior.p_live(group).mean())
            draws = posterior.sample(400, rng)
            lv = (1 - draws ** group - (1 - draws) ** group).mean(1)
            ds_ci.append([np.quantile(lv, .025), np.quantile(lv, .975)])
            ds_naive.append(((km > 0) & (km < m)).mean())
        out["select_posterior"].append(float(np.mean(post_v)))
        out["select_plugin"].append(float(np.mean(plug_v)))
        out["dataset_live_posterior"].append(float(np.mean(ds_post)))
        out["dataset_live_posterior_ci"].append(np.mean(ds_ci, 0).tolist())
        out["dataset_live_naive"].append(float(np.mean(ds_naive)))

    fig, (ax0, ax) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    # left: dataset-level signal
    ci = np.array(out["dataset_live_posterior_ci"])
    ax0.fill_between(budgets, ci[:, 0], ci[:, 1], color=SERIES[0], alpha=0.2, lw=0)
    ax0.plot(budgets, out["dataset_live_posterior"], "o-", color=SERIES[0], ms=7)
    ax0.plot(budgets, out["dataset_live_naive"], "o-", color=SERIES[1], ms=7)
    ax0.axhline(out["truth_dataset_live"], color=TEXT2, lw=1, ls="--")
    ax0.text(16.5, out["truth_dataset_live"] - 0.025, "Reference (64 samples / task)", color=TEXT2,
             fontsize=8, ha="right")
    ax0.text(2.0, out["dataset_live_posterior"][0] + 0.035, "Beta-binomial (95% credible band)",
             color=TEXT, fontsize=9)
    ax0.text(4.4, 0.2, "Naive: share of tasks\nwith mixed results", color=TEXT, fontsize=9, va="top")
    ax0.set_xscale("log", base=2)
    ax0.set_xticks(budgets, [str(b) for b in budgets])
    ax0.set_ylim(0, 0.6)
    ax0.set_xlabel("Samples per task used for scoring")
    ax0.set_ylabel(f"Share of live groups (G={group})")
    ax0.set_title("How much signal does the dataset carry?")

    # right: picking tasks
    ax.plot(budgets, out["select_posterior"], "o-", color=SERIES[0], ms=7, label="Beta-binomial posterior")
    ax.plot(budgets, out["select_plugin"], marker="o", color=SERIES[1], ms=7, ls="--", label="Plug-in k/n")
    ax.axhline(out["select_oracle"], color=TEXT2, lw=1, ls="--")
    ax.axhline(out["select_random"], color=TEXT2, lw=1, ls=":")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.text(2.1, out["select_oracle"] + 0.015, "Best possible (reference)", color=TEXT2, fontsize=8)
    ax.text(2.1, out["select_random"] + 0.015, "Random choice", color=TEXT2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Samples per task used for scoring")
    ax.set_ylabel(f"P(live group) of chosen {size}")
    ax.set_title(f"Which {size} tasks to train on?")
    fig.tight_layout()
    fig.savefig(FIG / "2_scoring_budget.png")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- figures 3, 4
def load_runs():
    runs = {}
    for arm in ARMS:
        files = sorted((RES / "runs").glob(f"{arm}_s[0-9].json"))
        runs[arm] = [json.load(open(f)) for f in files]
    return runs


def curve(logs, key="sampled"):
    steps = np.array([e["step"] for e in logs[0]["evals"]])
    vals = np.array([[e[key] for e in lg["evals"]] for lg in logs])
    return steps, vals


def smooth(x, w=3):
    """Trailing moving average over the last w evaluations (no look-ahead)."""
    out = np.copy(x).astype(float)
    for i in range(len(x)):
        out[..., i] = x[..., max(0, i - w + 1):i + 1].mean(-1)
    return out


def fig_training(runs):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ends = []
    for arm in ARMS:
        if not runs[arm]:
            continue
        steps, vals = curve(runs[arm])
        m = smooth(vals).mean(0)
        ax.fill_between(steps, smooth(vals).min(0), smooth(vals).max(0), color=COLOR[arm], alpha=0.15, lw=0)
        ax.plot(steps, m, color=COLOR[arm], label=LABEL[arm])
        ends.append((m[-1], arm))
    # direct labels at the right end, nudged apart
    ends.sort()
    last = -1
    for y, arm in ends:
        y = max(y, last + 0.007)
        ax.text(steps[-1] + 6, y, LABEL[arm], color=TEXT, fontsize=9, va="center")
        last = y
    ax.set_xlim(0, steps[-1] * 1.32)
    ax.set_xlabel("GRPO step (64 prompts × 8 samples each)")
    ax.set_ylabel("Held-out accuracy (sampled, T=1)")
    ax.set_title("Held-out accuracy during GRPO (mean of 3 seeds, band = min–max)")
    fig.tight_layout()
    fig.savefig(FIG / "3_training.png")
    plt.close(fig)


def fig_live(runs, w=20):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for arm in ARMS:
        if not runs[arm]:
            continue
        live = np.array([[t["live_groups"] for t in lg["train"]] for lg in runs[arm]]).mean(0)
        sm = np.convolve(live, np.ones(w) / w, mode="valid")
        x = np.arange(w, len(live) + 1)
        ax.plot(x, sm, color=COLOR[arm], label=LABEL[arm])
    ax.set_xlim(0, x[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("Share of groups with mixed rewards")
    ax.set_title(f"Groups that produce a gradient ({w}-step moving average)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "4_live_groups.png")
    plt.close(fig)


def training_table(runs, frac=0.9):
    """Steps to reach ``frac`` of the 'all' arm's best gain, peak and final accuracy."""
    steps, base = curve(runs["all"])
    base_m = smooth(base).mean(0)
    start = base_m[0]
    target = start + frac * (base_m.max() - start)
    table = {"target_accuracy": float(target), "start_accuracy": float(start), "arms": {}}
    for arm in ARMS:
        if not runs[arm]:
            continue
        _, vals = curve(runs[arm])
        sm = smooth(vals)
        m = sm.mean(0)
        hit = np.where(m >= target)[0]
        per_seed = [int(steps[np.where(s >= target)[0][0]]) if (s >= target).any() else None for s in sm]
        live = np.array([[t["live_groups"] for t in lg["train"]] for lg in runs[arm]])
        to_frac = {}
        for f in (0.5, 0.75, 0.9):
            t = start + f * (base_m.max() - start)
            h = np.where(m >= t)[0]
            to_frac[str(f)] = int(steps[h[0]]) if len(h) else None
        table["arms"][arm] = {
            "steps_to_frac_of_all_gain": to_frac,
            "steps_to_target": int(steps[hit[0]]) if len(hit) else None,
            "steps_to_target_per_seed": per_seed,
            "peak": float(m.max()), "peak_step": int(steps[m.argmax()]),
            "final": float(m[-1]), "final_seed_sd": float(vals[:, -1].std(ddof=1)) if len(vals) > 1 else 0.0,
            "mean_live_groups": float(live.mean()),
            "final_greedy": float(np.mean([lg["evals"][-1]["greedy"] for lg in runs[arm]])),
            "final_sampled_by_family": dict(zip(FAMILY_NAMES, np.mean(
                [lg["evals"][-1]["sampled_by_family"] for lg in runs[arm]], 0).round(3).tolist())),
        }
    table["start_sampled_by_family"] = dict(zip(FAMILY_NAMES, np.round(
        runs["all"][0]["evals"][0]["sampled_by_family"], 3).tolist()))
    return table


def main():
    meas = json.load(open(RES / "measure.json"))
    scores = torch.load(RES / "pool_scores.pt", weights_only=False)
    fig_pass_rates(meas, scores)
    budget = fig_scoring_budget(scores)
    summary = {"measure": {k: meas[k] for k in ("dataset", "estimators_vs_reference", "best_components",
                                                 "per_family")},
               "scoring_budget": budget}
    runs = load_runs()
    if all(runs[a] for a in ("all",)):
        fig_training(runs)
        fig_live(runs)
        summary["training"] = training_table(runs)
    json.dump(summary, open(RES / "summary.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "measure"}, indent=1))


if __name__ == "__main__":
    main()

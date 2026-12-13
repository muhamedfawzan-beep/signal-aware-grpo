# Signal-aware GRPO: measuring how much learning signal an RL dataset carries

GRPO samples a group of answers per prompt and uses each answer's reward relative
to the group as its advantage. If a task is **always** solved or **never** solved,
every answer in the group gets the same reward, every advantage is zero, and the
task contributes **no gradient** — it only costs compute.

For a task with pass rate *p* and group size *G*:

* reward variance is **p(1−p)**, largest at p = ½;
* the probability that a group is "live" (has mixed rewards) is **1 − pᴳ − (1−p)ᴳ**.

This project measures that signal with a **Bayesian Beta-binomial model**, and then
tests whether training on high-signal tasks makes GRPO more efficient. Everything
runs end to end on a laptop CPU in about an hour.

## Results at a glance

| Question | Answer |
|---|---|
| How much of the dataset gives a gradient? | Only **33%** of GRPO groups (G = 8) are live; 31% of tasks always pass and 19% always fail. |
| Can we measure that cheaply? | Yes. The Beta-binomial estimate is within **0.02** of a 64-sample reference from just **2 samples per task**. The naive count is off by up to **2.4×**. |
| Does training on high-signal tasks help? | It reaches 75% of the full gain in **40 steps instead of 80** (2× faster). |
| Any catch? | A subset chosen once **collapses**: it forgets the skills it stops seeing and its own tasks go dead. Updating the posterior online during training fixes this and keeps **44% vs 24%** of groups live. |
| Does it carry over to a real model? | Partly. On GSM8K with Qwen2.5-0.5B (TRL, Colab T4) the profile was accurate, but it showed little dead weight (53% live, 0% always pass), and signal-aware sampling gave **no measurable gain** (45.7% vs 45.0% test accuracy, 64.5% vs 64.1% live groups). See [section 3](#3-real-model-check-gsm8k-with-qwen25-05b). |

## Setup

* **Tasks.** 6,000 arithmetic prompts (`347+862=`) across 9 families of different difficulty, with an exact-match 0/1 reward. A disjoint test set of 3,000 prompts has the same mix.
* **Model.** A 0.6M-parameter decoder-only transformer, warm-started with supervised training.
  Some families are trained on answers that are sometimes one digit off (35–50% of examples), so the model learns a family-specific "slip" that RL can remove. This puts it in the *sharpening* regime of RL post-training, where RL improves behavior the model already has.
  (Without this, RL fitted the training prompts but did not improve held-out accuracy at this model size; see *Notes*.)
* **GRPO.** 64 prompts × 8 samples per step, group-normalized advantages, clipped ratio, AdamW at 3e-5. The learning rate was tuned on the *all tasks* baseline, which can only favor the baseline.
* **Metric.** Held-out accuracy with sampling at temperature 1, which is the policy's expected reward on unseen prompts.

## 1. Measuring signal with a Beta-binomial model

Each task is sampled *n* = 16 times, giving *kᵢ* passes. The model is

```
p_i ~ Σ_c w_c · Beta(α_c, β_c)        (prior over pass rates, fitted to the dataset)
k_i ~ Binomial(n, p_i)
```

The prior is fitted by maximum marginal likelihood (empirical Bayes, EM for the
mixture). The number of components is chosen by BIC, which picks **3**. Each task's
posterior is again a Beta mixture, so the posterior mean of p(1−p), P(live) and
dataset-level credible intervals are all closed form or cheap to sample
([`rlsignal/betabinom.py`](rlsignal/betabinom.py)).

![Pass counts and signal curves](figures/1_pass_rates.png)

The pass counts are strongly U-shaped, and the 3-component mixture fits the whole
histogram, including both spikes. Dataset summary (95% credible intervals):

| Quantity | Estimate |
|---|---|
| Share of live groups at G = 8 | **0.332** [0.328, 0.335] |
| Mean reward variance p(1−p) | 0.069 |
| Tasks that never pass (p < 0.02) | 19.1% |
| Tasks that always pass (p > 0.98) | 31.1% |

### Why the Bayesian model matters

To check the estimates, every task also gets an independent **64-sample**
reference pass rate. Cheaper scoring budgets are simulated by subsampling the
16 draws without replacement.

![Scoring budget](figures/2_scoring_budget.png)

**Left: how much signal does the dataset carry?** The natural shortcut is "the
share of tasks with mixed results". That answer depends on how many times you
sampled: it measures liveness at group size *n*, not at the *G* you train with.
The Beta-binomial posterior predictive gives the right answer from any budget:

| Samples per task | 2 | 4 | 8 | 16 | Reference |
|---|---|---|---|---|---|
| Beta-binomial | 0.344 | 0.332 | 0.331 | 0.332 | **0.326** |
| Naive share of mixed tasks | 0.138 | 0.249 | 0.331 | 0.409 | |

**Right: which tasks to train on?** For *ranking* tasks that all have the same
number of samples, the posterior and the plug-in k/n pick almost the same set: both
are nearly monotone in |k/n − ½|. Both get close to the best possible set by
n = 8. The Bayesian model's advantage is in calibrated dataset-level estimates,
uncertainty, and pooling evidence across unequal sample sizes, which the adaptive
method below relies on. It doesn't come from a better ranking.

The posterior estimate of each task's p(1−p) also has the lowest error against the
reference: RMSE 0.032, against 0.035 for plug-in and 0.037 for the unbiased
estimator. Part of every RMSE is noise in the 64-sample reference itself.

## 2. Does training on high-signal tasks help?

Four arms from the same warm-start, 400 steps, 3 seeds each:

| Arm | Training data |
|---|---|
| **All tasks** | all 6,000 tasks, uniform |
| **Random subset** | 1,200 random tasks |
| **High-signal subset** | the 1,200 tasks with highest posterior P(live), chosen once |
| **Adaptive** | all 6,000 tasks. Each batch is drawn in proportion to an *online* posterior of P(live) plus a small floor. Every GRPO group is a free Binomial(8, p) observation, so each task's Beta posterior is updated after it is trained on, with old evidence discounted (×0.5) because the policy keeps changing. |

![Held-out accuracy during training](figures/3_training.png)

Steps needed to reach a share of the *all tasks* arm's best gain. Held-out
accuracy starts at 0.466. Curves are the mean of 3 seeds, evaluated every
10 steps and smoothed over the last 3 evaluations.

| Arm | 50% of gain | 75% of gain | 90% of gain | Peak | Final (step 400) | Live groups |
|---|---|---|---|---|---|---|
| All tasks | 40 | 80 | 210 | 0.561 | **0.555** | 24% |
| Random subset | 30 | 100 | never | 0.544 | 0.543 | 22% |
| High-signal subset | 30 | **40** | never | 0.546 (step 110) | 0.509 | 32% |
| Adaptive | 30 | **40** | 210 | 0.557 | **0.551** | **44%** |

Seed-to-seed SD of final accuracy is 0.001–0.004.

![Live groups during training](figures/4_live_groups.png)

### What happened

1. **High-signal data learns about 2× faster early.** The fixed high-signal subset
   starts with over 90% live groups, against 33% for the full dataset. It reaches 75% of the
   achievable gain in half the steps.
2. **A subset chosen once goes stale and then hurts.** Its tasks get solved, so its
   share of live groups falls from 0.9 to below the full dataset's. The model also
   **forgets skills it no longer sees**: held-out accuracy on the "already solved"
   families drops (add2 0.999 → 0.89, sub2 0.998 → 0.79), even though it scores best
   on the families it does train on (add4 0.79, sub3 0.85). Always-pass tasks give
   no gradient, but leaving them out entirely removes an anchor.
3. **Online Bayesian re-scoring keeps the speed and avoids the collapse.** The
   adaptive arm matches the fast start. Its small sampling floor keeps the easy
   families in the mix, and it ends level with *all tasks* (0.551 vs 0.555, within
   noise) while spending **44%** of its rollouts on groups that produce a gradient,
   against 24%.
4. **A random subset is simply worse.** It sees fewer distinct tasks with the same
   share of signal.

### Cost accounting

Scoring all 6,000 tasks at n = 16 costs 96k rollouts, about 188 training steps'
worth, which is more than the 40 steps saved in a single run. Two ways to bring that
down: the scores are reusable across runs (seeds, hyperparameter sweeps,
checkpoints), and figure 2 shows n = 4 (a quarter of the cost) already gives a
calibrated dataset estimate and a strong selection. Once training starts, the
adaptive arm needs **no extra rollouts**, because it reuses the GRPO samples.

## 3. Real-model check: GSM8K with Qwen2.5-0.5B

The same method on a real model, with TRL's `GRPOTrainer` and LoRA on a free Colab T4
([notebook](notebooks/gsm8k_signal_grpo.ipynb), numbers in
[`results/gsm8k_qwen0.5b/summary.json`](results/gsm8k_qwen0.5b/summary.json)): a 1,000-problem
GSM8K training pool, 300 held-out test problems, group size 8, 16 prompts per step, 100 steps per arm.

**Profile (4 samples per problem, 5 minutes).** Mean pass rate 14% at temperature 1, **53%** of groups
live [51%, 55%], 19% of problems always fail and **none** always pass. The first training batches
matched the prediction (14% predicted pass rate vs 17–20% reward at step 1).

**Training.** No measurable difference:

| | uniform | signal-aware |
|---|---|---|
| Test accuracy (greedy), steps 0 → 20 → 40 → 60 → 80 → 100 | 28.0 → 35.7 → 44.7 → 45.0 → 41.3 → **45.0%** | 28.0 → 37.0 → 40.3 → 42.0 → 45.3 → **45.7%** |
| Share of groups that gave a gradient | 64.1% | 64.5% |
| Wall-clock | 69.5 min | 69.2 min |

The gaps between arms (at most 4 points) are within noise: the same-seed uniform arm,
run twice, differed by up to 4.3 points at the same step, and 300 test problems give a
standard error of about 3 points.

**Why no gain here, unlike the toy.** The profile already says so before any training:

* **Little dead weight to remove.** The toy pool was 67% dead; this one is about 47% dead
  before training and 36% during it, and none of it is "always pass".
* **4 samples cannot rule a problem out.** With a Beta(0.68, 4.1) prior, a 0/4 problem
  could still have *p* ≈ 0.1, which gives a live group of 8 57% of the time, so the
  posterior keeps sampling it. The always-fail share is what the sampler could skip, and it is only 19%.
* **Too few revisits to learn online.** 100 steps × 16 prompts sees each problem about 1.6
  times, so the online posterior barely moves.

So the useful result here is the **diagnostic**: a 5-minute profile predicted that this
dataset–model pair had little to gain from signal-aware sampling, and training confirmed it.
The sampler should pay off where the profile shows a large dead share, for example a stronger
model on GSM8K (many always-pass problems) or a pool that mixes easy and very hard problems.
That has not been tested yet.

**A stronger model has even less dead weight.** Profiling Qwen2.5-1.5B-Instruct on 600 GSM8K problems
(8 samples each, 11 minutes) gives a 38% mean pass rate at temperature 1, **77%** live groups,
4.9% always fail and 0.2% always pass ([`results/gsm8k_qwen1.5b`](results/gsm8k_qwen1.5b/summary.json)).
At temperature 1 a stronger model solves more problems *sometimes* rather than *always*, so the
dead share goes down, not up. The signal-aware arm trained normally (47.7% → 71.3% test accuracy
in 60 steps), but free Colab shut the runtime down partway through the uniform arm, so there is no
comparison for this model. Given the profile, a gain of more than about 1.2× in live groups was not possible here.

## Notes and limitations

* **Toy scale.** The model is tiny and the tasks are synthetic. With a plain warm-start
  (no injected slips), GRPO raised reward on the training prompts (0.6 → 0.95 on a
  fixed set) but **did not improve held-out accuracy**, even with a KL penalty to the
  reference. At this scale RL fits individual prompts rather than learning new
  arithmetic. The injected-slip warm-start makes the gains RL *can* make transfer,
  as in RL post-training of large models, but it is a design choice and is stated as one.
* The gains are in **sampled** accuracy. Greedy accuracy barely moves (0.580 →
  0.579 for all tasks), as expected when RL sharpens a distribution whose mode is
  already right.
* The adaptive arm starts from the n = 16 posterior, and its decay (0.5) and floor (0.02) were not tuned.
* Steps-to-target has 10-step resolution.

## Use it on your own model and data

The `rlsignal` library is general: any tasks, any policy, any reward.

```bash
pip install "rlsignal[hf] @ git+https://github.com/muhamedfawzan-beep/signal-aware-grpo"
rlsignal profile --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k --limit 1000 --n 4 --out profile/
```

```python
from rlsignal.profiler import profile          # or profile_counts(ids, k, n) for rollouts you already have
from rlsignal.policies import HFPolicy          # VLLMPolicy, or CallablePolicy for an API
report = profile(HFPolicy.from_pretrained(name), tasks, reward_fn, n=4, group=8)
print(report.summary_text())                    # live-group share with credible intervals
keep = report.select(fraction=0.3)              # task ids worth training on
```

Signal-aware sampling as a drop-in for TRL's `GRPOTrainer` (tested with TRL 1.20). It reuses the rewards TRL
already computes, so it costs **no extra rollouts**:

```python
from rlsignal.integrations.trl import SignalAwareGRPOTrainer, SignalTracker
dataset = dataset.add_column("task_index", list(range(len(dataset))))
tracker = SignalTracker.from_report(report, num_generations=8)   # or SignalTracker.uninformed(len(dataset), 8)
trainer = SignalAwareGRPOTrainer(model=..., args=GRPOConfig(..., num_generations=8),
                                 reward_funcs=tracker.wrap(my_reward), train_dataset=dataset, tracker=tracker)
```

The tracker logs `signal/live_groups` and `signal/pool_mean_p_live` next to TRL's own metrics.
[`notebooks/gsm8k_signal_grpo.ipynb`](notebooks/gsm8k_signal_grpo.ipynb) runs the full comparison on GSM8K
with Qwen2.5-0.5B on a free Colab GPU.

## Reproduce the toy experiment

```bash
uv venv --python 3.12 && uv pip install torch numpy scipy matplotlib pytest
export PYTHONPATH=.
.venv/bin/python -m pytest -q tests          # unit tests + a TRL end-to-end test (20)
.venv/bin/python scripts/pretrain.py         # warm-start + data splits   (~3 min)
.venv/bin/python scripts/measure.py          # score pool, fit Beta mixture (~2 min)
./scripts/run_all.sh                         # 4 arms x 3 seeds          (~55 min, 10 cores)
.venv/bin/python scripts/analyze.py          # figures + results/summary.json
```

## Layout

```
rlsignal/
  interfaces.py  Task, Policy and RewardFn: the general interfaces
  profiler.py    profile() / profile_counts() -> SignalReport (summary, selection, CSV/JSON)
  policies.py    Hugging Face, vLLM and callable policy backends
  rewards.py     numeric-answer and exact-match rewards
  cli.py         `rlsignal profile ...`
  integrations/trl.py  SignalTracker + SignalAwareGRPOTrainer for TRL
  tasks.py       arithmetic task families, tokenization, exact-match reward
  model.py       0.6M-parameter transformer, sampling
  grpo.py        GRPO update (group-normalized advantage, clipping, optional KL)
  betabinom.py   Beta-binomial mixture: EM fit, posteriors, P(live), online scores
scripts/         pretrain → measure → train (run_all.sh) → analyze
results/         warm-start checkpoint, scores, per-run logs, summary.json
figures/         the four figures above
notebooks/       GSM8K + Qwen2.5-0.5B Colab notebook (built by build_notebook.py, which can also smoke-test it on CPU)
tests/           unit tests, including recovering known Beta parameters and a TRL end-to-end run
```

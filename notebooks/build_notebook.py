"""Builds gsm8k_signal_grpo.ipynb from the cells below.

    python notebooks/build_notebook.py            # write the notebook
    python notebooks/build_notebook.py --smoke    # run every code cell locally on CPU
                                                  # with a tiny model (a test of the notebook)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s, colab_only=False):
    CELLS.append(("code", s.strip("\n"), colab_only))


md("""
# Signal-aware GRPO on GSM8K with Qwen2.5

[Repository](https://github.com/muhamedfawzan-beep/signal-aware-grpo)

1. **Profile**: sample each training problem a few times and fit a Bayesian Beta-binomial model, which says how
   much of the dataset can give GRPO a gradient (a group with mixed rewards).
2. **Train**: GRPO with LoRA, comparing the standard uniform sampler with the signal-aware sampler, which picks
   problems by the posterior probability that their group is mixed and updates that posterior from the rewards
   GRPO already computes.
3. **Compare**: held-out GSM8K accuracy against training steps, and the share of groups that produce a gradient.

Runtime → Change runtime type → **GPU** (a T4 works), then Runtime → Run all.
Takes about 3 hours on a T4 with the default settings; set `STEPS` lower for a quicker run. Free Colab can end
long sessions, so each arm prints its results as soon as it finishes.
""")

code("""
# Install (about 2 minutes). Colab already has torch.
!pip -q install "trl==1.20.*" peft datasets accelerate
!git clone -q https://github.com/muhamedfawzan-beep/signal-aware-grpo.git
!pip -q install -e signal-aware-grpo
import sys; sys.path.insert(0, "signal-aware-grpo")
""", colab_only=True)

code("""
# ---- settings -----------------------------------------------------------------
SMOKE = globals().get("SMOKE", False)       # set by the local test only
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # the 0.5B run is in results/gsm8k_qwen0.5b (POOL=1000, PROFILE_N=4, STEPS=100)
POOL = 600             # GSM8K training problems in the RL pool
PROFILE_N = 8          # samples per problem for profiling
G = 8                  # GRPO group size
STEPS = 60             # optimizer steps per arm
PROMPTS_PER_STEP = 16  # 16 prompts x 8 completions = 128 rollouts per step
LR = 2e-5
MAX_NEW = 256
EVAL_N = 300           # held-out GSM8K test problems
EVAL_EVERY = 20
ARMS = ["signal-aware", "uniform"]
GRAD_CKPT = True       # trades ~30% speed for memory; needed for 1.5B on a T4
USE_VLLM = False       # True only on GPUs vLLM supports well (L4, A100); T4 uses transformers
SEED = 0
OUT = "results"
if SMOKE:
    MODEL, POOL, PROFILE_N, G, STEPS, PROMPTS_PER_STEP = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", 16, 2, 2, 2, 2
    MAX_NEW, EVAL_N, EVAL_EVERY = 8, 4, 1
""")

code("""
import gc, json, os, time
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

from rlsignal.cli import GSM8K_SYSTEM
from rlsignal.interfaces import Task
from rlsignal.policies import HFPolicy
from rlsignal.profiler import profile
from rlsignal.rewards import completion_text, numeric_match, score_numeric

os.makedirs(OUT, exist_ok=True)
CUDA = torch.cuda.is_available()
# is_bf16_supported() is True on a T4 (emulated); real bf16 needs compute capability 8.0+
BF16 = CUDA and torch.cuda.get_device_capability()[0] >= 8
if CUDA and not BF16:
    # TRL's log-prob kernel uses an fp16/bf16 -> fp32 matmul that pre-Ampere GPUs lack; use its fp32 fallback
    import trl.kernels.chunked_logprob as _cl, trl.kernels.chunked_divergence as _cd
    _cl._MM_OUT_DTYPE = _cd._MM_OUT_DTYPE = False
DTYPE = torch.bfloat16 if BF16 else (torch.float16 if CUDA else torch.float32)
print("GPU:", torch.cuda.get_device_name(0) if CUDA else "none", "| dtype:", DTYPE)
torch.manual_seed(SEED)

def messages(q):
    return [{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": q}]

train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=SEED).select(range(POOL))
test = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED).select(range(EVAL_N))
gold = lambda a: a.split("####")[-1].strip()
pool_tasks = [Task(messages(r["question"]), gold(r["answer"])) for r in train]
test_tasks = [Task(messages(r["question"]), gold(r["answer"])) for r in test]
tok = AutoTokenizer.from_pretrained(MODEL)

def load_model():
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to("cuda" if CUDA else "cpu")
""")

md("""
## 1. Profile the dataset

Each problem is sampled `PROFILE_N` times at temperature 1. The Beta-binomial mixture turns those few samples
into a calibrated estimate of how many GRPO groups of size `G` will give a gradient.
""")

code("""
t0 = time.time()
if USE_VLLM:
    from rlsignal.policies import VLLMPolicy
    policy = VLLMPolicy.from_pretrained(MODEL, gpu_memory_utilization=0.5, max_new_tokens=MAX_NEW)
else:
    policy = HFPolicy(load_model().eval(), tok, max_new_tokens=MAX_NEW, batch_size=256)
report = profile(policy, pool_tasks, numeric_match, n=PROFILE_N, group=G)
profile_seconds = time.time() - t0
report.save(f"{OUT}/profile")
print(report.summary_text())
print(f"profiling took {profile_seconds/60:.1f} min")
del policy; gc.collect(); torch.cuda.empty_cache() if CUDA else None
""")

code("""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].bar(range(PROFILE_N + 1), np.bincount(report.k.astype(int), minlength=PROFILE_N + 1), color="#257de0")
ax[0].set(xlabel=f"correct out of {PROFILE_N}", ylabel="problems", title="Pass counts in the RL pool")
ax[1].hist(report.p_live, bins=20, color="#257de0")
ax[1].set(xlabel=f"posterior P(group of {G} is mixed)", ylabel="problems", title="Learning signal per problem")
fig.tight_layout(); fig.savefig(f"{OUT}/profile.png", dpi=150); plt.show()
""")

md("""
## 2. GRPO: uniform vs signal-aware sampling

Same model, LoRA, data, learning rate and seed. The only difference is which problems go into each batch.
""")

code("""
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from rlsignal.integrations.trl import SignalAwareGRPOTrainer, SignalTracker

train_ds = Dataset.from_dict({"prompt": [t.prompt for t in pool_tasks],
                              "answer": [t.answer for t in pool_tasks],
                              "task_index": list(range(POOL))})

def gsm8k_reward(prompts, completions, answer, **kw):
    return [score_numeric(completion_text(c), a) for c, a in zip(completions, answer)]

@torch.no_grad()
def evaluate(model):
    \"\"\"Greedy accuracy on the held-out test problems.\"\"\"
    was_training = model.training
    model.eval()
    pol = HFPolicy(model, tok, max_new_tokens=MAX_NEW, temperature=0.0, batch_size=64)
    outs = pol.sample([t.prompt for t in test_tasks], 1)
    if was_training:
        model.train()
    return float(np.mean([numeric_match(t, o[0]) for t, o in zip(test_tasks, outs)]))

class EvalCallback(TrainerCallback):
    def __init__(self, log):
        self.log, self.t0 = log, time.time()
    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step % EVAL_EVERY == 0 or state.global_step == args.max_steps:
            acc = evaluate(model)
            self.log.append({"step": state.global_step, "test_acc": acc, "minutes": (time.time() - self.t0) / 60})
            print(f"  step {state.global_step:4d}  test accuracy {acc:.3f}")

base_acc = evaluate(load_model())
print(f"starting test accuracy: {base_acc:.3f}")
""")

code("""
def run(arm):
    torch.manual_seed(SEED)
    per_device = G  # one prompt group per micro-batch keeps memory low on a T4
    args = GRPOConfig(
        output_dir=f"{OUT}/{arm}", max_steps=STEPS, learning_rate=LR, lr_scheduler_type="constant",
        per_device_train_batch_size=per_device, gradient_accumulation_steps=PROMPTS_PER_STEP,
        num_generations=G, max_completion_length=MAX_NEW, temperature=1.0, beta=0.0,
        bf16=BF16, fp16=CUDA and not BF16, use_cpu=not CUDA,
        use_vllm=USE_VLLM, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3,
        gradient_checkpointing=GRAD_CKPT, logging_steps=1, save_strategy="no", report_to="none", seed=SEED)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    # the tracker also runs in the uniform arm, but there it only observes
    tracker = SignalTracker.from_report(report, num_generations=G) if arm == "signal-aware" \\
        else SignalTracker.uninformed(POOL, num_generations=G)
    evals = [{"step": 0, "test_acc": base_acc, "minutes": 0.0}]
    kw = dict(model=load_model(), args=args, reward_funcs=tracker.wrap(gsm8k_reward), train_dataset=train_ds,
              processing_class=tok, peft_config=lora, callbacks=[EvalCallback(evals)])
    trainer = SignalAwareGRPOTrainer(tracker=tracker, **kw) if arm == "signal-aware" else GRPOTrainer(**kw)
    t0 = time.time()
    trainer.train()
    result = {"arm": arm, "evals": evals, "train_minutes": (time.time() - t0) / 60,
              "history": [h for h in trainer.state.log_history if "step" in h]}
    json.dump(result, open(f"{OUT}/{arm}.json", "w"))
    # printed so the numbers survive a Colab disconnect (the runtime's files do not)
    compact = {"arm": arm, "evals": [(e["step"], round(e["test_acc"], 4)) for e in evals],
               "train_minutes": round(result["train_minutes"], 1),
               "live": [round(1 - h["frac_reward_zero_std"], 3) for h in result["history"] if "frac_reward_zero_std" in h],
               "reward": [round(h["reward"], 3) for h in result["history"] if "reward" in h]}
    print("ARM_JSON_START" + json.dumps(compact) + "ARM_JSON_END")
    del trainer; gc.collect(); torch.cuda.empty_cache() if CUDA else None
    return result

results = {}
for arm in ARMS:
    print(f"=== {arm} ===")
    results[arm] = run(arm)
""")

md("## 3. Results")

code("""
COLORS = {"uniform": "#257de0", "signal-aware": "#f47230"}
def series(res, key):
    xs = [h["step"] for h in res["history"] if key in h]
    return xs, [h[key] for h in res["history"] if key in h]

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for arm, res in results.items():
    ax[0].plot([e["step"] for e in res["evals"]], [e["test_acc"] for e in res["evals"]], "o-",
               color=COLORS.get(arm), label=arm)
    xs, zs = series(res, "frac_reward_zero_std")
    if xs:
        w = min(5, len(zs))  # trailing moving average
        live = [1 - np.mean(zs[max(0, i - w + 1):i + 1]) for i in range(len(zs))]
        ax[1].plot(xs, live, color=COLORS.get(arm), label=arm)
ax[0].set(xlabel="GRPO step", ylabel="GSM8K test accuracy (greedy)", title="Held-out accuracy")
ax[1].set(xlabel="GRPO step", ylabel="share of groups with mixed rewards", title="Groups that give a gradient",
          ylim=(0, 1))
for a in ax:
    a.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/training.png", dpi=150); plt.show()
""")

code("""
def mean_of(res, key):
    v = [h[key] for h in res["history"] if key in h]
    return float(np.mean(v)) if v else None

summary = {"model": MODEL, "pool": POOL, "profile_n": PROFILE_N, "group": G, "steps": STEPS,
           "prompts_per_step": PROMPTS_PER_STEP, "lr": LR, "seed": SEED,
           "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu",
           "profile_minutes": profile_seconds / 60, "profile": report.dataset_summary(),
           "start_test_acc": base_acc, "arms": {}}
for arm, res in results.items():
    zero = mean_of(res, "frac_reward_zero_std")
    summary["arms"][arm] = {"final_test_acc": res["evals"][-1]["test_acc"],
                            "best_test_acc": max(e["test_acc"] for e in res["evals"]),
                            "evals": [(e["step"], round(e["test_acc"], 4)) for e in res["evals"]],
                            "mean_live_group_share": None if zero is None else 1 - zero,
                            "mean_train_reward": mean_of(res, "reward"),
                            "train_minutes": res["train_minutes"]}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
print("RESULTS_JSON_START")
print(json.dumps(summary))
print("RESULTS_JSON_END")
""")


def build():
    nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                    "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    for kind, src, *rest in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    path = HERE / "gsm8k_signal_grpo.ipynb"
    json.dump(nb, open(path, "w"), indent=1)
    print(f"wrote {path}")


def smoke():
    import matplotlib
    matplotlib.use("Agg")
    import os
    os.chdir(HERE.parent / "notebooks")
    scope = {"SMOKE": True, "__name__": "__main__"}
    for kind, src, *rest in CELLS:
        if kind == "code" and not rest[0]:
            exec(compile(src, "<cell>", "exec"), scope)
    print("smoke run finished:", sorted(scope["summary"]["arms"]))


if __name__ == "__main__":
    smoke() if "--smoke" in sys.argv else build()

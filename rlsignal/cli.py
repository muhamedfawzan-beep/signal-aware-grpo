"""Command line:  rlsignal profile --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k --n 4

Datasets: ``gsm8k`` (Hugging Face openai/gsm8k), or a JSONL file with
``prompt`` and ``answer`` fields (optional ``id``). Writes tasks.csv and
summary.json to --out and prints the dataset summary.
"""
from __future__ import annotations

import argparse
import json

GSM8K_SYSTEM = ("Solve the math problem. Think step by step, then give the final answer "
                "as a number on the last line in the form '#### <number>'.")


def load_tasks(name: str, split: str = "train", limit: int | None = None, seed: int = 0):
    from .interfaces import Task
    if name == "gsm8k":
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split=split).shuffle(seed=seed)
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        return [Task([{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": r["question"]}],
                     r["answer"].split("####")[-1].strip()) for r in ds]
    tasks = []
    with open(name) as fh:
        for line in fh:
            r = json.loads(line)
            tasks.append(Task(r["prompt"], r.get("answer"), id=str(r.get("id", ""))))
    return tasks[:limit] if limit else tasks


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rlsignal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile", help="measure how much GRPO signal a dataset carries for a model")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True, help="'gsm8k' or a JSONL file")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int)
    p.add_argument("--n", type=int, default=4, help="samples per task")
    p.add_argument("--group", type=int, default=8, help="GRPO group size the signal is computed for")
    p.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--reward", choices=["numeric", "exact"], default="numeric")
    p.add_argument("--out", default="signal_profile")
    a = ap.parse_args(argv)

    from .policies import HFPolicy, VLLMPolicy
    from .profiler import profile
    from .rewards import exact_match, numeric_match

    tasks = load_tasks(a.dataset, a.split, a.limit)
    cls = VLLMPolicy if a.backend == "vllm" else HFPolicy
    policy = cls.from_pretrained(a.model, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
    report = profile(policy, tasks, numeric_match if a.reward == "numeric" else exact_match,
                     n=a.n, group=a.group)
    report.meta.update(model=a.model, dataset=a.dataset, split=a.split)
    report.save(a.out)
    print(report.summary_text())
    print(f"saved to {a.out}/")


if __name__ == "__main__":
    main()

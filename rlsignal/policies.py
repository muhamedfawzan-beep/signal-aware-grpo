"""Policy backends for profiling. Heavy libraries are imported lazily."""
from __future__ import annotations

from typing import Any, Callable, Sequence


class CallablePolicy:
    """Wrap any ``f(prompts, n) -> list[list[str]]``, e.g. an API client."""

    def __init__(self, fn: Callable[[Sequence[Any], int], list[list[str]]]):
        self.fn = fn

    def sample(self, prompts, n):
        return self.fn(prompts, n)


def _render(tokenizer, prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    return tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)


class HFPolicy:
    """Sampling with ``transformers.generate``. Works on any GPU (or CPU)."""

    def __init__(self, model, tokenizer, max_new_tokens: int = 256, temperature: float = 1.0,
                 top_p: float = 1.0, batch_size: int = 256):
        self.model, self.tok = model, tokenizer
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p
        self.batch_size = batch_size  # completions per generate() call
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

    @classmethod
    def from_pretrained(cls, name: str, dtype: str = "auto", device_map: str = "auto", **kw):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map=device_map)
        return cls(model.eval(), tok, **kw)

    def sample(self, prompts, n):
        import torch
        texts = [_render(self.tok, p) for p in prompts]
        per_call = max(1, self.batch_size // n)
        out: list[list[str]] = []
        for s in range(0, len(texts), per_call):
            batch = self.tok(texts[s:s + per_call], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **batch, do_sample=self.temperature > 0, temperature=self.temperature or None,
                    top_p=self.top_p, max_new_tokens=self.max_new_tokens, num_return_sequences=n,
                    pad_token_id=self.tok.pad_token_id)
            dec = self.tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            out.extend(dec[i * n:(i + 1) * n] for i in range(len(dec) // n))
        return out


class VLLMPolicy:
    """Sampling with vLLM: much faster, needs a supported GPU."""

    def __init__(self, llm, max_new_tokens: int = 256, temperature: float = 1.0, top_p: float = 1.0):
        self.llm = llm
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p

    @classmethod
    def from_pretrained(cls, name: str, gpu_memory_utilization: float = 0.85, dtype: str = "auto", **kw):
        from vllm import LLM
        return cls(LLM(name, gpu_memory_utilization=gpu_memory_utilization, dtype=dtype), **kw)

    def sample(self, prompts, n):
        from vllm import SamplingParams
        params = SamplingParams(n=n, temperature=self.temperature, top_p=self.top_p,
                                max_tokens=self.max_new_tokens)
        if prompts and not isinstance(prompts[0], str):
            outs = self.llm.chat(list(prompts), params, use_tqdm=False)
        else:
            outs = self.llm.generate(list(prompts), params, use_tqdm=False)
        return [[o.text for o in r.outputs] for r in outs]

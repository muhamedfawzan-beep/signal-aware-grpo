"""End-to-end check against the real TRL GRPOTrainer with a tiny model.

Downloads a ~2 MB test model from the Hugging Face Hub; skipped when TRL or
the network is unavailable. Run with:  pytest -m slow
"""
import pytest

pytest.importorskip("trl")
pytestmark = pytest.mark.slow


def test_signal_aware_trainer_runs(tmp_path):
    from datasets import Dataset
    from trl import GRPOConfig

    from rlsignal.integrations.trl import SignalAwareGRPOTrainer, SignalTracker

    n_tasks, G = 32, 4
    ds = Dataset.from_dict({"prompt": [f"Say {i}:" for i in range(n_tasks)],
                            "target": [str(i) for i in range(n_tasks)],
                            "task_index": list(range(n_tasks))})

    def reward(prompts, completions, target, **kw):  # half the tasks always pass -> dead groups
        return [float(int(t) % 2 == 0 or len(c) % 2 == 0) for c, t in zip(completions, target)]

    tracker = SignalTracker.uninformed(n_tasks, num_generations=G)
    args = GRPOConfig(output_dir=str(tmp_path), max_steps=3, per_device_train_batch_size=8,
                      num_generations=G, max_completion_length=8, logging_steps=1, report_to="none",
                      use_cpu=True, seed=0)
    try:
        trainer = SignalAwareGRPOTrainer(model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                                         args=args, reward_funcs=tracker.wrap(reward),
                                         train_dataset=ds, tracker=tracker)
    except OSError as e:  # no network
        pytest.skip(f"model download failed: {e}")
    trainer.train()
    assert tracker.updates >= 3
    logged = [h for h in trainer.state.log_history if "signal/live_groups" in h]
    assert logged, "signal metrics should reach the trainer logs"

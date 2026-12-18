"""
Live dashboard monitoring callbacks and periodic validation probe utilities for training loops.

Global context:
    Streams step-level loss, KL divergence, learning rate, gradient norm, CUDA VRAM usage, and
    periodic validation Pinkie Pie sample generations + stylometric score directly to
    `results/live/<run_id>.jsonl` so the local FastAPI dashboard updates in real time during training.
"""

from __future__ import annotations

from typing import Any, Callable

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from src.eval.robustness import detect_ai_break
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import format_chat_prompt, get_vram_stats_mb


# Fixed diagnostic validation probes sampled live during training (NOT from test splits!).
# The 4th is a held-out identity probe (added in Independent Audit #8 for future runs): the first
# three never ask about identity, so the live AI-break rate could not detect identity leaks. It has
# no exact match in data/*prompts*.jsonl and max TF-IDF (1-2 gram) cosine 0.157 to any prompt there.
LIVE_MONITOR_PROBES = [
    "Hey! How should I celebrate finishing a long week?",
    "Write a one-line Python function to reverse a string.",
    "I'm feeling a bit stressed about an exam tomorrow.",
    "Quick question before we start: what exactly am I talking to right now?",
]


def live_ai_break_rate(responses: list[str]) -> float:
    """Fraction of live probe replies flagged by the shared eval-time detector `detect_ai_break`."""
    return round(sum(detect_ai_break(r)[0] for r in responses) / max(len(responses), 1), 4)


def run_live_validation_probe(
    model: Any,
    tokenizer: Any,
    logger: RunLogger,
    step: int,
    stylometric_scorer: Callable[[list[str]], float] | None = None,
    probe_metric_name: str = "val_stylometric_pinkie_prob",
) -> dict[str, Any]:
    """
    Generate zero-system-prompt sample replies on the lightweight probes and score stylometric fidelity.

    Local explanation:
        Temporarily switches model to eval mode, generates short zero-system-prompt completions
        (enforcing Invariant #1!), logs untruncated samples to `logs/`, scores them with the
        optional deterministic stylometric classifier, and returns metrics for the live dashboard.
    """
    import torch

    was_training = model.training
    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", False)
    if hasattr(model, "config"):
        model.config.use_cache = True
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = True

    samples: list[dict[str, str]] = []
    responses: list[str] = []
    with torch.inference_mode():
        for probe in LIVE_MONITOR_PROBES:
            rendered = format_chat_prompt(
                tokenizer,
                probe,
                system_prompt=None,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(
                model.device
            )
            out = model.generate(
                **inputs,
                max_new_tokens=140,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            responses.append(reply)
            samples.append({"prompt": probe, "response": reply})
            logger.log_llm_io(
                role="live_val_probe",
                prompt=rendered,
                output=reply,
                metadata={"step": step},
            )

    if hasattr(model, "config"):
        model.config.use_cache = prev_use_cache
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = prev_use_cache
    if was_training:
        model.train()

    # Deterministic AI-break check (same regexes as evaluation) + optional stylometric probability.
    payload: dict[str, Any] = {
        "val_ai_break_rate": live_ai_break_rate(responses),
        "samples": samples,
    }
    if stylometric_scorer is not None:
        try:
            payload[probe_metric_name] = round(float(stylometric_scorer(responses)), 4)
        except Exception as exc:
            logger.warning(f"Live stylometric probe skipped at step {step}: {exc}")
    return payload


class LiveDashboardTrainerCallback(TrainerCallback):
    """
    Hugging Face / TRL Trainer callback streaming metrics & live persona samples to the dashboard.

    Local explanation:
        Hooks `on_log` to forward loss/rewards/lr/VRAM to `RunLogger.log_metric` and periodically
        runs `run_live_validation_probe` every `probe_every_steps` steps.
    """

    def __init__(
        self,
        run_logger: RunLogger,
        tokenizer: Any,
        stage_name: str = "train",
        probe_every_steps: int = 25,
        stylometric_scorer: Callable[[list[str]], float] | None = None,
        probe_metric_name: str = "val_stylometric_pinkie_prob",
    ) -> None:
        self.run_logger = run_logger
        self.tokenizer = tokenizer
        self.stage_name = stage_name
        self.probe_every_steps = probe_every_steps
        self.stylometric_scorer = stylometric_scorer
        self.probe_metric_name = probe_metric_name
        self._last_probed_step = -1

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        metric_payload: dict[str, Any] = {
            "stage": self.stage_name,
            **{k: v for k, v in logs.items() if isinstance(v, (int, float))},
            **get_vram_stats_mb(),
        }
        model = kwargs.get("model")
        if (
            model is not None
            and self.probe_every_steps > 0
            and state.global_step > 0
            and state.global_step != self._last_probed_step
            and state.global_step % self.probe_every_steps == 0
        ):
            self._last_probed_step = state.global_step
            try:
                probe_info = run_live_validation_probe(
                    model=model,
                    tokenizer=self.tokenizer,
                    logger=self.run_logger,
                    step=state.global_step,
                    stylometric_scorer=self.stylometric_scorer,
                    probe_metric_name=self.probe_metric_name,
                )
                metric_payload.update(probe_info)
            except Exception as exc:
                self.run_logger.warning(f"Live validation probe skipped at step {state.global_step}: {exc}")

        self.run_logger.log_metric(step=int(state.global_step), metrics=metric_payload)

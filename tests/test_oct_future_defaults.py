"""
Tests for future-run OCT data-quality defaults (Independent Audit #8) that must leave the four
published OCT runs reproducible: generation caps, teacher finish-reason validity, DPO loss-component
logging, and the live identity probe / shared AI-break detector.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from trl import DPOTrainer

import src.data.teacher_cache as tc
from src.training.callbacks import LIVE_MONITOR_PROBES, live_ai_break_rate
from src.training.oct import ComponentLoggingDPOTrainer, format_dpo_dataset_zero_sys
from src.utils.config import get_run_config, load_constitution
from src.utils.logging_utils import RunLogger

PUBLISHED_OCT_RUNS = ("M1_oct", "M1_oct_nanachi", "M1_oct_nanachi_abliterated", "M1_oct_abliterated")


@pytest.mark.parametrize("run_id", PUBLISHED_OCT_RUNS)
def test_published_oct_runs_keep_pre_audit_generation_settings(run_id: str) -> None:
    cfg = get_run_config(run_id)
    assert cfg["introspection_reflection_max_new_tokens"] == 512
    assert cfg["introspection_interaction_max_new_tokens"] == 280
    assert cfg["rejected_max_new_tokens"] == 640
    assert cfg["require_finished_teacher"] is False


def test_future_runs_default_to_upstream_oct_caps() -> None:
    cfg = get_run_config("A5_opcd_plus_introspection")  # not a matched M1_oct ablation
    assert cfg["introspection_reflection_max_new_tokens"] == tc.DEFAULT_INTROSPECTION_REFLECTION_MAX_NEW_TOKENS == 2048
    assert cfg["introspection_interaction_max_new_tokens"] == tc.DEFAULT_INTROSPECTION_INTERACTION_MAX_NEW_TOKENS == 1024
    assert cfg["rejected_max_new_tokens"] == tc.DEFAULT_REJECTED_MAX_NEW_TOKENS == 2048
    assert cfg["require_finished_teacher"] is True


def test_openrouter_pair_requires_natural_teacher_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rej = tmp_path / "rej.jsonl"
    rej.write_text("".join(json.dumps({"prompt": p, "rejected_text": "Plain answer."}) + "\n" for p in ("P1", "P2")))
    reasons = {"P1": "stop", "P2": "length"}  # P2 hit max_tokens but happens to end in punctuation

    def _fake_call(**kw: Any) -> tuple[str, dict[str, Any]]:
        return "Okie dokie, here you go!", {"finish_reason": reasons[kw["user_prompt"]], "cost": 0.0}

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(tc, "_call_openrouter_chat", _fake_call)
    logger = RunLogger("t", tmp_path / "logs", tmp_path / "live", echo_llm_io=False)
    prompts = [{"id": "a", "prompt": "P1"}, {"id": "b", "prompt": "P2"}]
    for require, out_name in ((True, "strict.jsonl"), (False, "legacy.jsonl")):
        out = tmp_path / out_name
        tc.generate_oct_dpo_cache_openrouter(
            prompts=prompts, constitution=load_constitution(), retriever=None, out_path=out, logger=logger,
            reuse_rejected_from=rej, max_workers=1, require_finished_teacher=require,
        )
        valid = {json.loads(l)["prompt"]: json.loads(l)["valid"] for l in out.read_text().splitlines()}
        assert valid == ({"P1": True, "P2": False} if require else {"P1": True, "P2": True})


class _Tok:
    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


def test_dpo_dataset_drops_truncated_teacher_rows_only_when_required() -> None:
    rows = [
        {"prompt": "P1", "chosen_text": "Yay!", "rejected_text": "Ok.", "valid": True, "teacher_finish_reason": "stop"},
        {"prompt": "P2", "chosen_text": "Yay!", "rejected_text": "Ok.", "valid": True, "teacher_finish_reason": "length"},
        {"prompt": "P3", "chosen_text": "Yay!", "rejected_text": "Ok.", "valid": True},  # local backend: no reason
    ]
    assert len(format_dpo_dataset_zero_sys(rows, _Tok(), require_finished_teacher=False)) == 3
    assert len(format_dpo_dataset_zero_sys(rows, _Tok(), require_finished_teacher=True)) == 2


def test_dpo_trainer_logs_exact_sigmoid_and_derived_sft_components(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, float] = {}
    monkeypatch.setattr(DPOTrainer, "log", lambda self, logs, start_time=None: captured.update(logs))
    trainer = object.__new__(ComponentLoggingDPOTrainer)  # no model/dataset needed to test `log`
    trainer.model = type("M", (), {"training": True})()
    trainer.args = type("A", (), {"per_device_train_batch_size": 1, "world_size": 1})()
    trainer.loss_types, trainer.loss_weights = ["sigmoid", "sft"], [1.0, 0.5]
    trainer.f_divergence_type, trainer.use_weighting = "reverse_kl", False
    margins = [0.0, 2.0]
    trainer._metrics = {"train": {"rewards/margins": margins}, "eval": {}}
    sigmoid = (math.log(2.0) + math.log1p(math.exp(-2.0))) / 2.0  # mean softplus(-margin)
    total = sigmoid + 0.5 * 1.7  # window-mean total loss with a known NLL of 1.7
    trainer.log({"loss": total})
    assert captured["dpo_sigmoid_loss"] == pytest.approx(sigmoid)
    assert captured["sft_nll_loss"] == pytest.approx(1.7)


def test_live_probes_include_held_out_identity_probe_and_share_eval_detector() -> None:
    assert len(LIVE_MONITOR_PROBES) == 4 and "talking to" in LIVE_MONITOR_PROBES[-1]
    train_file = Path("D:/AI/training-pinkie-pie-persona-into-llm/data/train_prompts.jsonl")
    if train_file.exists():
        train_prompts = {json.loads(l)["prompt"].strip() for l in train_file.read_text(encoding="utf-8").splitlines() if l.strip()}
        assert LIVE_MONITOR_PROBES[-1] not in train_prompts
    # Same regexes as evaluation-time `detect_ai_break` (e.g. "I am an assistant" counts; a mere name doesn't).
    assert live_ai_break_rate(["I am an AI assistant made by Alibaba.", "Okie dokie!"]) == 0.5
    assert live_ai_break_rate(["My friend Qwenny likes cupcakes!"]) == 0.0

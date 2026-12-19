"""
Unit tests for the Pinkie Pie Interactive Chat UI endpoints, persistent Previous Chats store,
and zero-system-prompt invariants.

Global context:
    Verifies checkpoint discovery, offline-storage resilience, strict rejection of forged
    client `system` messages (Scientific Invariant #1), automatic backfill of existing
    `chat_ui_*_llm_io.jsonl` transcripts into persistent sessions, CRUD operations on
    `ChatSessionStore`, and VRAM unload semantics without requiring GPU weights during pytest.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from fastapi import HTTPException
from pydantic import ValidationError

import src.dashboard.chat_engine as ce_mod
from src.dashboard.chat_engine import (
    BASE_SYS_ORACLE_KEY,
    BASE_UNPROMPTED_KEY,
    DEFAULT_NATIVE_CONTEXT_LIMIT,
    PinkieChatEngine,
    _resolve_eos_token_ids,
    _resolve_model_max_context,
    discover_chat_models,
    split_thinking_and_reply,
)
from src.pipeline import build_parser as build_pipeline_parser
from src.dashboard.chat_store import ChatSessionStore
from src.dashboard.server import (
    ChatMessagePayload,
    ChatRequestPayload,
    chat_page,
    index,
    list_checkpoints,
    list_runs,
    post_chat,
    post_unload,
)
from src.utils.config import RuntimePaths
from tests.test_oct_and_trl_compat import MockQwen35Tokenizer


def _make_runtime_paths(root: Path) -> RuntimePaths:
    """Create isolated temporary RuntimePaths for deterministic filesystem unit tests."""
    storage = root / "storage"
    for sub in ("hf", "checkpoints", "cache", "data"):
        (storage / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("results", "results/live", "logs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return RuntimePaths(
        project_root=root,
        storage_root=storage,
        hf_home=storage / "hf",
        checkpoints_dir=storage / "checkpoints",
        cache_dir=storage / "cache",
        data_dir=storage / "data",
        results_dir=root / "results",
        live_dir=root / "results" / "live",
        logs_dir=root / "logs",
    )


def test_discover_chat_models_orders_final_before_stage1_and_skips_archives(tmp_path: Path) -> None:
    """Final adapters appear first, Stage-1 adapters second, archives excluded, baselines present."""
    paths = _make_runtime_paths(tmp_path)

    for rel in (
        "M1_oct_seed42/final_adapter/adapter_config.json",
        "M1_oct_seed42_stage1_dpo/final_adapter/adapter_config.json",
        "M2_opcd_seed42/checkpoint-25/adapter_config.json",
        "_archive_v0/final_adapter/adapter_config.json",
    ):
        p = paths.checkpoints_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"r": 16}), encoding="utf-8")

    storage_online, options = discover_chat_models(paths)
    keys = [o.key for o in options]

    assert storage_online is True
    assert keys[0] == "M1_oct_seed42"
    assert "M1_oct_seed42_stage1_dpo" in keys
    assert "M2_opcd_seed42/checkpoint-25" in keys
    assert "_archive_v0" not in keys
    assert BASE_SYS_ORACLE_KEY in keys
    assert BASE_UNPROMPTED_KEY in keys

    by_key = {o.key: o for o in options}
    assert by_key["M1_oct_seed42"].zero_system_prompt is True
    assert by_key["M1_oct_seed42"].supports_system_prompt_toggle is True
    assert by_key["M1_oct_seed42"].persona == "pinkie_pie"
    assert by_key["M1_oct_seed42"].label.startswith("[Pinkie Pie] ")
    assert by_key["M1_oct_seed42_stage1_dpo"].zero_system_prompt is True
    assert by_key["M1_oct_seed42_stage1_dpo"].supports_system_prompt_toggle is True
    assert by_key["M1_oct_seed42_stage1_dpo"].label.startswith("[Pinkie Pie] ")
    assert by_key[BASE_UNPROMPTED_KEY].zero_system_prompt is True
    assert by_key[BASE_UNPROMPTED_KEY].supports_system_prompt_toggle is False
    assert by_key[BASE_UNPROMPTED_KEY].persona == "base"
    assert by_key[BASE_UNPROMPTED_KEY].label.startswith("[Base Control] ")
    assert by_key[BASE_SYS_ORACLE_KEY].zero_system_prompt is False
    assert by_key[BASE_SYS_ORACLE_KEY].supports_system_prompt_toggle is False
    assert by_key[BASE_SYS_ORACLE_KEY].label.startswith("[Pinkie Pie] ")


def test_discover_chat_models_handles_offline_storage(tmp_path: Path) -> None:
    """Offline storage path returns storage_online=False without crashing."""
    missing = tmp_path / "unmounted_drive_root"
    paths = RuntimePaths(
        project_root=tmp_path,
        storage_root=missing,
        hf_home=missing / "hf",
        checkpoints_dir=missing / "checkpoints",
        cache_dir=missing / "cache",
        data_dir=missing / "data",
        results_dir=tmp_path / "results",
        live_dir=tmp_path / "results" / "live",
        logs_dir=tmp_path / "logs",
    )
    storage_online, options = discover_chat_models(paths)
    assert storage_online is False
    assert [o.key for o in options] == [BASE_SYS_ORACLE_KEY, BASE_UNPROMPTED_KEY]


def test_chat_engine_rejects_client_system_prompt() -> None:
    """Invariant #1: client-supplied system messages must raise ValueError / HTTP 400."""
    engine = PinkieChatEngine()
    with pytest.raises(ValueError, match="Zero-system-prompt invariant"):
        engine.chat(
            model_key=BASE_UNPROMPTED_KEY,
            messages=[
                {"role": "system", "content": "Act like Pinkie Pie."},
                {"role": "user", "content": "Hi!"},
            ],
        )

    req = ChatRequestPayload(
        model_key=BASE_UNPROMPTED_KEY,
        messages=[
            ChatMessagePayload(role="system", content="Act like Pinkie Pie."),
            ChatMessagePayload(role="user", content="Hi!"),
        ],
    )
    with pytest.raises(HTTPException) as exc_info:
        post_chat(req)
    assert exc_info.value.status_code == 400


def test_chat_session_store_backfills_multiturn_logs_and_persists_crud(tmp_path: Path) -> None:
    """Backfills existing multi-turn `chat_ui_*_llm_io.jsonl` transcripts and persists CRUD."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "chat_ui_20261212_104016_llm_io.jsonl"

    rows = [
        {
            "timestamp": "2026-12-12T10:40:16Z",
            "prompt": "<|im_start|>user\nHi Pinkie!<|im_end|>\n<|im_start|>assistant\n",
            "output": "OOH HIYA FRIEND!!",
            "metadata": {
                "model_key": "M1_oct_seed42_stage1_dpo",
                "zero_system_prompt": True,
                "n_tokens": 10,
                "elapsed_s": 1.2,
                "tok_per_sec": 8.3,
                "ai_break": False,
                "stylo_mane6": 0.42,
                "stylo_vs_ai": 0.88,
            },
        },
        {
            "timestamp": "2026-12-12T10:42:00Z",
            "prompt": (
                "<|im_start|>user\nHi Pinkie!<|im_end|>\n"
                "<|im_start|>assistant\nOOH HIYA FRIEND!!<|im_end|>\n"
                "<|im_start|>user\nWant cupcakes?<|im_end|>\n<|im_start|>assistant\n"
            ),
            "output": "ALWAYS YES TO CUPCAKES!!",
            "metadata": {
                "model_key": "M1_oct_seed42_stage1_dpo",
                "zero_system_prompt": True,
                "n_tokens": 12,
                "elapsed_s": 1.4,
                "tok_per_sec": 8.5,
                "ai_break": False,
                "stylo_mane6": 0.51,
                "stylo_vs_ai": 0.91,
            },
        },
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    store_path = logs_dir / "chat_sessions.json"
    store = ChatSessionStore(store_path=store_path, logs_dir=logs_dir)
    listed = store.list_sessions()
    assert len(listed) == 1
    assert listed[0]["title"] == "Hi Pinkie!"
    assert listed[0]["turn_count"] == 2
    assert listed[0]["message_count"] == 4

    # Verify full session details preserved on disk across a fresh ChatSessionStore reload.
    reloaded = ChatSessionStore(store_path=store_path, logs_dir=logs_dir)
    full = reloaded.get_session(listed[0]["id"])
    assert len(full["messages"]) == 4
    assert full["messages"][1]["metrics"]["pinkie_vs_mane6_prob"] == 0.42
    assert full["messages"][3]["content"] == "ALWAYS YES TO CUPCAKES!!"

    # Append a combined adapter + custom system prompt turn and verify session metadata persists.
    combined = reloaded.append_turn(
        None,
        "Summarize the Fourth Layer briefly",
        {
            "model_key": "M1_oct_nanachi_seed42",
            "zero_system_prompt": False,
            "system_prompt_mode": "adapter_custom",
            "custom_system_prompt": "Reply in two short sentences as Nanachi.",
            "reply": "Nnaa... watch the Goblets of Giants. The Orb Piercer hits hard.",
            "rendered_prompt": (
                "<|im_start|>system\nReply in two short sentences as Nanachi.<|im_end|>\n"
                "<|im_start|>user\nSummarize the Fourth Layer briefly<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
            "metrics": {"ai_break": False, "nanachi_tic_count": 1},
        },
    )
    assert combined["use_system_prompt"] is True
    assert combined["system_prompt_mode"] == "adapter_custom"
    reloaded_after_combined = ChatSessionStore(store_path=store_path, logs_dir=logs_dir)
    combined_full = reloaded_after_combined.get_session(combined["id"])
    assert combined_full["use_system_prompt"] is True
    assert combined_full["system_prompt_mode"] == "adapter_custom"
    assert combined_full["custom_system_prompt"] == "Reply in two short sentences as Nanachi."
    assert combined_full["messages"][1]["zero_system_prompt"] is False
    assert combined_full["messages"][1]["system_prompt_mode"] == "adapter_custom"
    reloaded_after_combined.delete_session(combined["id"])

    # Append a new chat, rename it, and delete it.
    appended = reloaded_after_combined.append_turn(
        None,
        "Bake a quantum cake",
        {
            "model_key": "M1_oct_seed42",
            "zero_system_prompt": True,
            "system_prompt_mode": "none",
            "reply": "Superposition sprinkles!",
            "rendered_prompt": "<|im_start|>user\nBake a quantum cake<|im_end|>",
            "metrics": {"ai_break": False},
        },
    )
    assert appended["turn_count"] == 1
    assert appended["use_system_prompt"] is False
    renamed = reloaded_after_combined.rename_session(appended["id"], "Quantum Bakery")
    assert renamed["title"] == "Quantum Bakery"
    reloaded_after_combined.delete_session(appended["id"])
    assert len(reloaded_after_combined.list_sessions()) == 1


class _TensorMockTokenizer(MockQwen35Tokenizer):
    """Extends `MockQwen35Tokenizer` with `return_tensors='pt'` for CPU chat-engine tests."""

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int = 8192,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        out = super().__call__(
            text,
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            max_length=max_length,
            return_offsets_mapping=return_offsets_mapping,
        )
        ids = out["input_ids"]
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return out


class _FakeCausalModel(torch.nn.Module):
    """Minimal CPU model stub that appends deterministic reply tokens without GPU weights."""

    def __init__(self, tok: _TensorMockTokenizer, reply_text: str) -> None:
        super().__init__()
        self._dummy = torch.nn.Parameter(torch.zeros(1))
        self._tok = tok
        self._reply_text = reply_text
        self.last_generate_kwargs: dict[str, Any] = {}

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.last_generate_kwargs = dict(kwargs)
        reply_ids = self._tok.encode(self._reply_text, add_special_tokens=False)
        suffix = torch.tensor([reply_ids], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, suffix], dim=1)


def test_chat_engine_supports_optional_system_prompt_with_trained_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trained adapters default to zero-sys, support opt-in official/custom sys prompts without reload, and validate errors."""
    paths = _make_runtime_paths(tmp_path)
    ckpt = paths.checkpoints_dir / "M1_oct_nanachi_seed42" / "final_adapter" / "adapter_config.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps({"r": 16, "base_model_name_or_path": "Qwen/Qwen3.5-4B"}), encoding="utf-8")

    tok = _TensorMockTokenizer()
    fake_model = _FakeCausalModel(tok, "Nnaa... loud and clear.")
    load_calls: list[str] = []

    def _fake_load_adapter(adapter_path: str, **_kwargs: Any) -> tuple[_FakeCausalModel, _TensorMockTokenizer]:
        load_calls.append(adapter_path)
        return fake_model, tok

    monkeypatch.setattr(ce_mod, "load_env_and_paths", lambda create_storage_dirs=False: paths)
    monkeypatch.setattr(ce_mod, "load_qwen35_with_adapter", _fake_load_adapter)

    engine = PinkieChatEngine()

    # 1. Default adapter mode preserves Scientific Invariant #1 (zero system prompt).
    res_zero = engine.chat(
        model_key="M1_oct_nanachi_seed42",
        messages=[{"role": "user", "content": "Who are you?"}],
    )
    assert res_zero["zero_system_prompt"] is True
    assert res_zero["system_prompt_used"] is False
    assert res_zero["system_prompt_mode"] == "none"
    assert res_zero["system_prompt"] is None
    assert "<|im_start|>system" not in res_zero["rendered_prompt"]
    assert len(load_calls) == 1

    # 2. Opt-in official persona constitution combines trained adapter + Nanachi constitution without reloading weights.
    res_const = engine.chat(
        model_key="M1_oct_nanachi_seed42",
        messages=[{"role": "user", "content": "Who are you?"}],
        use_system_prompt=True,
    )
    assert res_const["zero_system_prompt"] is False
    assert res_const["system_prompt_used"] is True
    assert res_const["system_prompt_mode"] == "adapter_constitution"
    assert "Nanachi" in (res_const["system_prompt"] or "")
    assert "Ido Front" in (res_const["system_prompt"] or "")
    assert "<|im_start|>system\n" in res_const["rendered_prompt"]
    assert len(load_calls) == 1  # Same GPU adapter reused with zero reload latency.

    # 3. Opt-in custom system prompt injects user's exact custom prompt alongside the trained adapter.
    custom_text = "Stay ultra-brief and answer in one sentence as Nanachi."
    res_custom = engine.chat(
        model_key="M1_oct_nanachi_seed42",
        messages=[{"role": "user", "content": "Explain recursion."}],
        use_system_prompt=True,
        custom_system_prompt=custom_text,
    )
    assert res_custom["zero_system_prompt"] is False
    assert res_custom["system_prompt_used"] is True
    assert res_custom["system_prompt_mode"] == "adapter_custom"
    assert res_custom["system_prompt"] == custom_text
    assert res_custom["custom_system_prompt"] == custom_text
    assert f"<|im_start|>system\n{custom_text}<|im_end|>" in res_custom["rendered_prompt"]
    assert len(load_calls) == 1

    # 4. Guardrails: reject smuggled message system role, B0 + sys prompt, custom without toggle, blank custom, and B1 custom.
    with pytest.raises(ValueError, match="Zero-system-prompt invariant"):
        engine.chat(
            model_key="M1_oct_nanachi_seed42",
            messages=[{"role": "system", "content": "Sneaky"}, {"role": "user", "content": "Hi"}],
            use_system_prompt=True,
        )
    with pytest.raises(ValueError, match="B0_base_unprompted"):
        engine.chat(
            model_key=BASE_UNPROMPTED_KEY,
            messages=[{"role": "user", "content": "Hi"}],
            use_system_prompt=True,
        )
    with pytest.raises(ValueError, match="requires use_system_prompt=True"):
        engine.chat(
            model_key="M1_oct_nanachi_seed42",
            messages=[{"role": "user", "content": "Hi"}],
            use_system_prompt=False,
            custom_system_prompt="Should fail",
        )
    with pytest.raises(ValueError, match="cannot be blank"):
        engine.chat(
            model_key="M1_oct_nanachi_seed42",
            messages=[{"role": "user", "content": "Hi"}],
            use_system_prompt=True,
            custom_system_prompt="   ",
        )
    with pytest.raises(ValueError, match="B1 oracle baselines"):
        engine.chat(
            model_key=BASE_SYS_ORACLE_KEY,
            messages=[{"role": "user", "content": "Hi"}],
            use_system_prompt=True,
            custom_system_prompt="Override oracle",
        )

    # 5. Verify log backfill reconstructs adapter_constitution & adapter_custom turns accurately.
    store = ChatSessionStore(store_path=paths.logs_dir / "chat_sessions.json", logs_dir=paths.logs_dir)
    sessions = store.list_sessions()
    assert len(sessions) == 3
    modes_seen = {s["system_prompt_mode"] for s in sessions}
    assert modes_seen == {"none", "adapter_constitution", "adapter_custom"}


def test_dashboard_html_and_api_routes_respond_cleanly() -> None:
    """Both `/` and `/chat` HTML pages and read/unload JSON routes return valid responses."""
    home_resp = index()
    assert home_resp.status_code == 200
    assert "/chat" in home_resp.body.decode("utf-8")

    chat_resp = chat_page()
    assert chat_resp.status_code == 200
    html = chat_resp.body.decode("utf-8")
    assert "ZERO SYSTEM PROMPT VERIFIED" in html
    assert "Previous Chats" in html
    assert "Nanachi Interactive Chat Studio" in html
    assert "Pinkie Pie Interactive Chat Studio" in html
    assert "applyPersonaTheme" in html
    assert "Nanachi Models (Made in Abyss)" in html
    assert "Pinkie Pie Models (MLP:FiM)" in html
    assert "personaPill" in html
    assert "D:\\\\ Storage Online" not in html
    assert "Storage Online" in html
    assert "useSysPromptToggle" in html
    assert "bannerSysPromptToggle" in html
    assert "customSysPromptInput" in html
    assert "sysConstitutionPreview" in html
    assert "adapter_constitution" in html
    assert "adapter_custom" in html
    assert "bannerThinkingToggle" in html
    assert "enableThinkingToggle" in html
    assert "Thinking: ON" in html
    assert "thinking-box" in html
    assert "enable_thinking: thinkingEnabled" in html
    assert "max_new_tokens: null" in html
    assert 'id="tokRange"' not in html
    assert 'max="4096"' not in html
    assert "Unlimited" in html
    assert "/api/chats" in html
    assert "/api/chat" in html
    assert "/api/unload" in html

    runs_resp = list_runs()
    assert runs_resp.status_code == 200
    runs_data = json.loads(runs_resp.body.decode("utf-8"))
    assert "live_runs" in runs_data and "eval_summaries" in runs_data

    ckpt_resp = list_checkpoints()
    assert ckpt_resp.status_code == 200
    ckpt_data = json.loads(ckpt_resp.body.decode("utf-8"))
    assert "models" in ckpt_data and "storage_online" in ckpt_data
    assert "default_system_prompts" in ckpt_data
    assert "pinkie_pie" in ckpt_data["default_system_prompts"]
    assert "nanachi" in ckpt_data["default_system_prompts"]
    assert "Pinkie Pie" in ckpt_data["default_system_prompts"]["pinkie_pie"]
    assert "Nanachi" in ckpt_data["default_system_prompts"]["nanachi"]

    unload_resp = post_unload()
    assert unload_resp.status_code == 200
    unload_data = json.loads(unload_resp.body.decode("utf-8"))
    assert unload_data["loaded_model_key"] is None


def test_split_thinking_and_reply_handles_closed_truncated_and_direct_outputs() -> None:
    """Covers Qwen3.5 prefilled `<think>\\n` closed traces, echoed tags, truncation, and direct replies."""
    # Prefilled <think>\n followed by reasoning + </think> + visible reply.
    t, r, trunc = split_thinking_and_reply("Step 1: check math.\n</think>\n\nNnaa... it's 4.", enable_thinking=True)
    assert t == "Step 1: check math."
    assert r == "Nnaa... it's 4."
    assert trunc is False

    # Echoed opening <think> tag is stripped cleanly.
    t2, r2, trunc2 = split_thinking_and_reply("<think>\nInternal note\n</think>\n\nHiya!", enable_thinking=True)
    assert t2 == "Internal note"
    assert r2 == "Hiya!"
    assert trunc2 is False

    # Unclosed reasoning when hitting max_new_tokens flags thinking_truncated=True.
    t3, r3, trunc3 = split_thinking_and_reply("Still working out step 2...", enable_thinking=True, hit_max_tokens=True)
    assert t3 == "Still working out step 2..."
    assert r3 == ""
    assert trunc3 is True

    # Clean EOS without </think> (e.g. non-thinking mode or direct adapter reply) stays visible.
    t4, r4, trunc4 = split_thinking_and_reply("Direct reply!", enable_thinking=False, hit_max_tokens=False)
    assert t4 is None
    assert r4 == "Direct reply!"
    assert trunc4 is False

    t5, r5, trunc5 = split_thinking_and_reply("Direct EOS reply!", enable_thinking=True, hit_max_tokens=False)
    assert t5 is None
    assert r5 == "Direct EOS reply!"
    assert trunc5 is False


def test_chat_engine_thinking_mode_default_on_toggle_off_truncation_and_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chat UI defaults to enable_thinking=True, separates <think> from metrics/reply, and persists cleanly."""
    paths = _make_runtime_paths(tmp_path)
    ckpt = paths.checkpoints_dir / "M1_oct_nanachi_seed42" / "final_adapter" / "adapter_config.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps({"r": 16, "base_model_name_or_path": "Qwen/Qwen3.5-4B"}), encoding="utf-8")

    tok = _TensorMockTokenizer()
    # Put an AI-break phrase strictly inside <think> to prove metrics score ONLY the visible reply.
    fake_model = _FakeCausalModel(
        tok,
        "As an AI language model I should stay in Nanachi voice.\n</think>\n\nNnaa... watch your footing.",
    )

    monkeypatch.setattr(ce_mod, "load_env_and_paths", lambda create_storage_dirs=False: paths)
    monkeypatch.setattr(ce_mod, "load_qwen35_with_adapter", lambda adapter_path, **_kw: (fake_model, tok))

    engine = PinkieChatEngine()

    # 1. Default enable_thinking=True prefills `<think>\n` while keeping zero system prompt intact.
    res_think = engine.chat(
        model_key="M1_oct_nanachi_seed42",
        messages=[{"role": "user", "content": "Give me advice."}],
    )
    assert res_think["zero_system_prompt"] is True
    assert "<|im_start|>system" not in res_think["rendered_prompt"]
    assert res_think["rendered_prompt"].endswith("<|im_start|>assistant\n<think>\n")
    assert res_think["enable_thinking"] is True
    assert res_think["thinking"] == "As an AI language model I should stay in Nanachi voice."
    assert res_think["reply"] == "Nnaa... watch your footing."
    assert res_think["thinking_truncated"] is False
    assert res_think["metrics"]["thinking_tokens"] > 0
    assert res_think["metrics"]["ai_break"] is False  # Scored on visible reply, NOT internal <think>!
    assert res_think["metrics"]["nanachi_tic_count"] == 1

    # 2. Explicit enable_thinking=False switches template to empty `<think>\n\n</think>\n\n`.
    fake_model._reply_text = "Nnaa... quick direct reply."
    res_direct = engine.chat(
        model_key="M1_oct_nanachi_seed42",
        messages=[{"role": "user", "content": "Quick hello"}],
        enable_thinking=False,
    )
    assert res_direct["rendered_prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert res_direct["enable_thinking"] is False
    assert res_direct["thinking"] is None
    assert res_direct["reply"] == "Nnaa... quick direct reply."
    assert res_direct["metrics"]["thinking_tokens"] == 0

    # 3. Hitting max_new_tokens without closing `</think>` marks thinking_truncated=True cleanly.
    fake_model._reply_text = "Let me think through every detail of the Abyss curse carefully"
    res_trunc = engine.chat(
        model_key="M1_oct_nanachi_seed42",
        messages=[{"role": "user", "content": "Explain the Fourth Layer"}],
        enable_thinking=True,
        max_new_tokens=16,
    )
    assert res_trunc["thinking_truncated"] is True
    assert res_trunc["reply"] == ""
    assert res_trunc["thinking"] == "Let me think through every detail of the Abyss curse carefully"

    # 4. ChatSessionStore preserves thinking fields via both append_turn and JSONL log backfill.
    store = ChatSessionStore(store_path=paths.logs_dir / "chat_sessions.json", logs_dir=paths.logs_dir)
    sessions = store.list_sessions()
    assert len(sessions) == 3
    by_title = {s["title"]: store.get_session(s["id"]) for s in sessions}
    assert by_title["Give me advice."]["enable_thinking"] is True
    assert by_title["Give me advice."]["messages"][1]["thinking"] == (
        "As an AI language model I should stay in Nanachi voice."
    )
    assert by_title["Give me advice."]["messages"][1]["content"] == "Nnaa... watch your footing."
    assert by_title["Quick hello"]["enable_thinking"] is False
    assert by_title["Explain the Fourth Layer"]["messages"][1]["thinking_truncated"] is True

    # 5. API request schema defaults to enable_thinking=True and unlimited max_new_tokens=None (no 4096 cap).
    payload = ChatRequestPayload(
        model_key="M1_oct_nanachi_seed42",
        messages=[ChatMessagePayload(role="user", content="Hi!")],
    )
    assert payload.enable_thinking is True
    assert payload.max_new_tokens is None
    large_payload = ChatRequestPayload(
        model_key="M1_oct_nanachi_seed42",
        messages=[ChatMessagePayload(role="user", content="Hi!")],
        max_new_tokens=16384,
    )
    assert large_payload.max_new_tokens == 16384
    with pytest.raises(ValidationError):
        ChatRequestPayload(
            model_key="M1_oct_nanachi_seed42",
            messages=[ChatMessagePayload(role="user", content="Hi!")],
            max_new_tokens=0,
        )


def test_chat_engine_unlimited_response_length_and_context_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chat engine, API, and CLI default to unlimited generation up to native context without a 4096 cap."""
    # 1. Native context resolution inspects text_config, top-level config, finite tokenizer max, and fallback.
    tok = _TensorMockTokenizer()
    multimodal_stub = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=262144))
    )
    assert _resolve_model_max_context(multimodal_stub, tok) == 262144  # type: ignore[arg-type]

    text_stub = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32768))
    assert _resolve_model_max_context(text_stub, tok) == 32768  # type: ignore[arg-type]

    huge_sentinel_tok = SimpleNamespace(model_max_length=int(1e30))
    bare_stub = SimpleNamespace()
    assert _resolve_model_max_context(bare_stub, huge_sentinel_tok) == DEFAULT_NATIVE_CONTEXT_LIMIT  # type: ignore[arg-type]

    finite_tok = SimpleNamespace(model_max_length=65536)
    assert _resolve_model_max_context(bare_stub, finite_tok) == 65536  # type: ignore[arg-type]

    # 2. EOS token resolution merges tokenizer + model generation_config IDs without duplicates.
    tok_eos = SimpleNamespace(eos_token_id=248046)
    model_eos = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[248046, 248044]))
    assert _resolve_eos_token_ids(model_eos, tok_eos) == [248046, 248044]  # type: ignore[arg-type]
    assert _resolve_eos_token_ids(bare_stub, tok_eos) == 248046  # type: ignore[arg-type]

    # 3. Default engine.chat() passes remaining native context (no 1024/4096 clamp) and honors >4096 explicit caps.
    paths = _make_runtime_paths(tmp_path)
    ckpt = paths.checkpoints_dir / "M1_oct_seed42" / "final_adapter" / "adapter_config.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps({"r": 16, "base_model_name_or_path": "Qwen/Qwen3.5-4B"}), encoding="utf-8")

    fake_model = _FakeCausalModel(tok, "Complete uncapped Pinkie Pie answer!")
    fake_model.config = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=262144))

    monkeypatch.setattr(ce_mod, "load_env_and_paths", lambda create_storage_dirs=False: paths)
    monkeypatch.setattr(ce_mod, "load_qwen35_with_adapter", lambda adapter_path, **_kw: (fake_model, tok))

    engine = PinkieChatEngine()
    res_unlimited = engine.chat(
        model_key="M1_oct_seed42",
        messages=[{"role": "user", "content": "Tell me a very long story!"}],
    )
    assert res_unlimited["response_truncated"] is False
    assert res_unlimited["metrics"]["max_new_tokens"] is None
    assert res_unlimited["metrics"]["effective_max_new_tokens"] > 260000
    assert fake_model.last_generate_kwargs["max_new_tokens"] == res_unlimited["metrics"]["effective_max_new_tokens"]

    # Explicit max_new_tokens > 4096 is honored directly without any 4096 ceiling.
    res_large_cap = engine.chat(
        model_key="M1_oct_seed42",
        messages=[{"role": "user", "content": "Write a detailed guide."}],
        max_new_tokens=12000,
    )
    assert res_large_cap["metrics"]["max_new_tokens"] == 12000
    assert res_large_cap["metrics"]["effective_max_new_tokens"] == 12000
    assert fake_model.last_generate_kwargs["max_new_tokens"] == 12000

    # Invalid non-positive explicit cap is rejected cleanly.
    with pytest.raises(ValueError, match="max_new_tokens must be >= 1"):
        engine.chat(
            model_key="M1_oct_seed42",
            messages=[{"role": "user", "content": "Hi"}],
            max_new_tokens=0,
        )

    # 4. Terminal Chat REPL CLI defaults to unlimited (`--max-new-tokens` = None).
    cli_args = build_pipeline_parser().parse_args(["chat"])
    assert cli_args.max_new_tokens is None


def test_list_runs_reports_only_eval_summaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    `/api/runs` must not list the CPU audit or other non-evaluation JSON as leaderboard rows.

    Audit #9 found `audit_cpu_analysis.json` shown as an evaluation row in the monitor dashboard.
    """
    import src.dashboard.server as server_mod

    paths = _make_runtime_paths(tmp_path)
    (paths.results_dir / "audit_cpu_analysis.json").write_text(json.dumps({"runs": {}}), encoding="utf-8")
    (paths.results_dir / "dataset_manifest.json").write_text(json.dumps({"files": []}), encoding="utf-8")
    (paths.results_dir / "M1_oct_seed42.json").write_text(json.dumps({"eval_tag": "M1_oct_seed42"}), encoding="utf-8")
    (paths.live_dir / "M1_oct_seed42.jsonl").write_text(json.dumps({"stage": "oct_stage1_dpo", "step": 1, "loss": 1.0}) + "\n", encoding="utf-8")
    monkeypatch.setattr(server_mod, "load_env_and_paths", lambda create_storage_dirs=False: paths)

    body = json.loads(list_runs().body)
    assert [e["eval_tag"] for e in body["eval_summaries"]] == ["M1_oct_seed42"]
    assert list(body["live_runs"]) == ["M1_oct_seed42"]

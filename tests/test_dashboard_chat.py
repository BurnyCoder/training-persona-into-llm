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

import pytest
from fastapi import HTTPException

from src.dashboard.chat_engine import (
    BASE_SYS_ORACLE_KEY,
    BASE_UNPROMPTED_KEY,
    PinkieChatEngine,
    discover_chat_models,
)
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
    assert by_key["M1_oct_seed42"].persona == "pinkie_pie"
    assert by_key["M1_oct_seed42"].label.startswith("[Pinkie Pie] ")
    assert by_key["M1_oct_seed42_stage1_dpo"].zero_system_prompt is True
    assert by_key["M1_oct_seed42_stage1_dpo"].label.startswith("[Pinkie Pie] ")
    assert by_key[BASE_UNPROMPTED_KEY].zero_system_prompt is True
    assert by_key[BASE_UNPROMPTED_KEY].persona == "base"
    assert by_key[BASE_UNPROMPTED_KEY].label.startswith("[Base Control] ")
    assert by_key[BASE_SYS_ORACLE_KEY].zero_system_prompt is False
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

    # Append a new chat, rename it, and delete it.
    appended = reloaded.append_turn(
        None,
        "Bake a quantum cake",
        {
            "model_key": "M1_oct_seed42",
            "zero_system_prompt": True,
            "reply": "Superposition sprinkles!",
            "rendered_prompt": "<|im_start|>user\nBake a quantum cake<|im_end|>",
            "metrics": {"ai_break": False},
        },
    )
    assert appended["turn_count"] == 1
    renamed = reloaded.rename_session(appended["id"], "Quantum Bakery")
    assert renamed["title"] == "Quantum Bakery"
    reloaded.delete_session(appended["id"])
    assert len(reloaded.list_sessions()) == 1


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

    unload_resp = post_unload()
    assert unload_resp.status_code == 200
    unload_data = json.loads(unload_resp.body.decode("utf-8"))
    assert unload_data["loaded_model_key"] is None

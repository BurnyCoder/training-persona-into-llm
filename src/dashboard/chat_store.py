"""
Persistent local multi-session chat store (`logs/chat_sessions.json`) with automatic backfill
from existing `logs/chat_ui_*_llm_io.jsonl` transcripts.

Global context:
    Powers the "Previous Chats" tab in the Pinkie Pie Chat Studio (`/chat`) so every multi-turn
    conversation — including sessions started before persistence was enabled — is preserved on
    disk across page refreshes and server restarts, while staying inside the gitignored `logs/`
    directory so private user chats are never pushed to GitHub.

Grounded in:
    - Atomic file replacement in Python (`Path.replace`): https://docs.python.org/3/library/pathlib.html
    - Qwen3.5 ChatML turn delimiters (`<|im_start|>role\\n...<|im_end|>`): https://huggingface.co/Qwen/Qwen3.5-4B
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from src.dashboard.chat_engine import split_thinking_and_reply
from src.utils.logging_utils import utc_timestamp


# Matches ChatML blocks `<|im_start|>user\n...<|im_end|>` / `<|im_start|>assistant\n...<|im_end|>`.
_CHATML_BLOCK_RE = re.compile(
    r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>",
    flags=re.DOTALL,
)


def _derive_title(text: str, max_len: int = 56) -> str:
    """Create a readable single-line chat title from the first user prompt."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return "New Pinkie Chat"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _extract_user_turns(rendered_prompt: str) -> list[str]:
    """Extract ordered user message contents from a rendered Qwen3.5 ChatML prompt."""
    return [
        content.strip()
        for role, content in _CHATML_BLOCK_RE.findall(rendered_prompt or "")
        if role == "user"
    ]


class ChatSessionStore:
    """
    Thread-safe JSON store managing named multi-turn Pinkie Pie chat sessions.

    Local explanation:
        Maintains an in-memory map keyed by `chat_id` persisted atomically to
        `<logs_dir>/chat_sessions.json`. On first load (or whenever new unimported
        `chat_ui_*_llm_io.jsonl` logs exist), backfills prior conversations by grouping
        consecutive turns whose user-message prefixes extend each other.
    """

    def __init__(self, store_path: Path | None = None, logs_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._store_path = store_path
        self._logs_dir = logs_dir
        self._initialized = False
        self._sessions: dict[str, dict[str, Any]] = {}
        self._imported_log_files: set[str] = set()

    def _resolve_paths(self) -> tuple[Path, Path]:
        """Resolve `<logs_dir>/chat_sessions.json` lazily using runtime config."""
        if self._store_path is not None and self._logs_dir is not None:
            self._logs_dir.mkdir(parents=True, exist_ok=True)
            return self._store_path, self._logs_dir

        from src.utils.config import load_env_and_paths

        paths = load_env_and_paths(create_storage_dirs=False)
        logs_dir = self._logs_dir or paths.logs_dir
        logs_dir.mkdir(parents=True, exist_ok=True)
        store_path = self._store_path or (logs_dir / "chat_sessions.json")
        return store_path, logs_dir

    def _ensure_loaded_locked(self) -> None:
        """Load persisted JSON from disk once and backfill any unimported `chat_ui` logs."""
        if self._initialized:
            return
        store_path, logs_dir = self._resolve_paths()
        if store_path.exists():
            try:
                raw = json.loads(store_path.read_text(encoding="utf-8"))
                self._sessions = dict(raw.get("sessions", {}))
                self._imported_log_files = set(raw.get("imported_log_files", []))
            except Exception:
                self._sessions = {}
                self._imported_log_files = set()

        # Backfill any pre-existing `logs/chat_ui_*_llm_io.jsonl` files that were never imported.
        changed = self._import_logs_locked(logs_dir)
        self._initialized = True
        if changed:
            self._save_locked(store_path)

    def _import_logs_locked(self, logs_dir: Path) -> bool:
        """
        Reconstruct multi-turn sessions from `chat_ui_*_llm_io.jsonl` files not yet imported.

        Local explanation:
            In `chat_ui_*_llm_io.jsonl`, each JSONL row records one generated turn with its
            full ChatML prompt (`user`/`assistant` history) and assistant output. Consecutive
            rows whose `user_turns[:-1]` match the active session's user turns belong to the
            same conversation, preserving every turn's exact metrics and rendered prompt.
        """
        changed = False
        for log_file in sorted(logs_dir.glob("chat_ui_*_llm_io.jsonl")):
            if log_file.name in self._imported_log_files:
                continue
            rows: list[dict[str, Any]] = []
            try:
                for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            except Exception:
                continue

            if not rows:
                self._imported_log_files.add(log_file.name)
                changed = True
                continue

            active_session: dict[str, Any] | None = None
            active_user_turns: list[str] = []
            seq_idx = 0

            for row in rows:
                user_turns = _extract_user_turns(row.get("prompt", ""))
                if not user_turns:
                    continue
                meta = row.get("metadata") or {}
                model_key = str(meta.get("model_key", "M1_oct_seed42_stage1_dpo"))
                ts = str(row.get("timestamp") or utc_timestamp())
                latest_user = user_turns[-1]
                raw_output = str(row.get("output", "")).strip()
                if "enable_thinking" in meta:
                    enable_thinking: bool | None = bool(meta.get("enable_thinking"))
                elif "</think>" in raw_output:
                    enable_thinking = True
                else:
                    enable_thinking = None
                thinking_truncated_meta = bool(meta.get("thinking_truncated", False))
                thinking_text, reply, thinking_truncated = split_thinking_and_reply(
                    raw_output,
                    enable_thinking=bool(enable_thinking),
                    hit_max_tokens=thinking_truncated_meta,
                )

                # Continue existing reconstructed session when its user-turn prefix matches.
                is_continuation = (
                    active_session is not None
                    and len(user_turns) == len(active_user_turns) + 1
                    and user_turns[:-1] == active_user_turns
                )
                if not is_continuation:
                    seq_idx += 1
                    chat_id = f"imported_{log_file.stem}_{seq_idx}"
                    active_session = {
                        "id": chat_id,
                        "title": _derive_title(latest_user),
                        "model_key": model_key,
                        "created_at": ts,
                        "updated_at": ts,
                        "messages": [],
                    }
                    self._sessions[chat_id] = active_session
                    active_user_turns = []

                assert active_session is not None
                zero_sys = bool(meta.get("zero_system_prompt", True))
                sys_mode = str(
                    meta.get(
                        "system_prompt_mode",
                        "none" if zero_sys else "oracle_constitution",
                    )
                )
                custom_sys = meta.get("custom_system_prompt")
                active_session["messages"].append(
                    {"role": "user", "content": latest_user, "timestamp": ts}
                )
                active_session["messages"].append(
                    {
                        "role": "assistant",
                        "content": reply,
                        "thinking": thinking_text,
                        "thinking_truncated": thinking_truncated,
                        "response_truncated": bool(meta.get("response_truncated", thinking_truncated)),
                        "enable_thinking": enable_thinking,
                        "timestamp": ts,
                        "model_key": model_key,
                        "zero_system_prompt": zero_sys,
                        "system_prompt_mode": sys_mode,
                        "custom_system_prompt": custom_sys,
                        "rendered_prompt": row.get("prompt", ""),
                        "metrics": {
                            "n_tokens": meta.get("n_tokens"),
                            "thinking_tokens": meta.get("thinking_tokens"),
                            "thinking_truncated": thinking_truncated,
                            "response_truncated": bool(meta.get("response_truncated", thinking_truncated)),
                            "elapsed_s": meta.get("elapsed_s"),
                            "tok_per_sec": meta.get("tok_per_sec"),
                            "ai_break": bool(meta.get("ai_break", False)),
                            "ai_break_hits": [],
                            "pinkie_vs_mane6_prob": meta.get("stylo_mane6"),
                            "pinkie_vs_assistant_prob": meta.get("stylo_vs_ai"),
                            "nanachi_tic_count": meta.get("nanachi_tic_count"),
                        },
                    }
                )
                active_session["model_key"] = model_key
                active_session["use_system_prompt"] = sys_mode in ("adapter_constitution", "adapter_custom")
                active_session["system_prompt_mode"] = sys_mode
                active_session["custom_system_prompt"] = custom_sys
                active_session["enable_thinking"] = enable_thinking
                active_session["updated_at"] = ts
                active_user_turns = list(user_turns)

            self._imported_log_files.add(log_file.name)
            changed = True
        return changed

    def _save_locked(self, store_path: Path) -> None:
        """Atomically persist sessions to disk via a temporary sibling file."""
        payload = {
            "imported_log_files": sorted(self._imported_log_files),
            "sessions": self._sessions,
        }
        tmp_path = store_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(store_path)

    def _summarize(self, session: dict[str, Any]) -> dict[str, Any]:
        """Build a lightweight list-view summary for the Previous Chats sidebar tab."""
        msgs = session.get("messages", [])
        last_preview = ""
        if msgs:
            last_msg = msgs[-1]
            preview_src = last_msg.get("content") or last_msg.get("thinking") or ""
            last_preview = _derive_title(preview_src, max_len=72)
        return {
            "id": session["id"],
            "title": session["title"],
            "model_key": session.get("model_key", ""),
            "use_system_prompt": bool(session.get("use_system_prompt", False)),
            "system_prompt_mode": str(session.get("system_prompt_mode", "none")),
            "enable_thinking": session.get("enable_thinking"),
            "created_at": session.get("created_at", ""),
            "updated_at": session.get("updated_at", ""),
            "message_count": len(msgs),
            "turn_count": sum(1 for m in msgs if m.get("role") == "user"),
            "preview": last_preview,
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return all saved chat summaries sorted newest-updated first."""
        with self._lock:
            self._ensure_loaded_locked()
            ordered = sorted(
                self._sessions.values(),
                key=lambda s: str(s.get("updated_at", "")),
                reverse=True,
            )
            return [self._summarize(s) for s in ordered]

    def get_session(self, chat_id: str) -> dict[str, Any]:
        """Return the full saved chat session (including messages and telemetry) or raise KeyError."""
        with self._lock:
            self._ensure_loaded_locked()
            if chat_id not in self._sessions:
                raise KeyError(f"Chat session '{chat_id}' not found.")
            return json.loads(json.dumps(self._sessions[chat_id]))

    def create_session(self, title: str | None = None, model_key: str = "") -> dict[str, Any]:
        """Create and persist a new empty chat session."""
        with self._lock:
            self._ensure_loaded_locked()
            store_path, _ = self._resolve_paths()
            now = utc_timestamp()
            chat_id = f"chat_{uuid.uuid4().hex[:10]}"
            session = {
                "id": chat_id,
                "title": _derive_title(title or "") if title else "New Pinkie Chat",
                "model_key": model_key,
                "created_at": now,
                "updated_at": now,
                "messages": [],
            }
            self._sessions[chat_id] = session
            self._save_locked(store_path)
            return json.loads(json.dumps(session))

    def append_turn(
        self,
        chat_id: str | None,
        user_content: str,
        chat_result: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Append a completed user+assistant turn to `chat_id` (creating a session if needed).

        Local explanation:
            Automatically titles untitled or newly created sessions from the first user prompt
            and persists full assistant telemetry (`metrics`, `rendered_prompt`, `zero_system_prompt`).
        """
        with self._lock:
            self._ensure_loaded_locked()
            store_path, _ = self._resolve_paths()
            now = utc_timestamp()
            model_key = str(chat_result.get("model_key", ""))

            if not chat_id or chat_id not in self._sessions:
                chat_id = chat_id or f"chat_{uuid.uuid4().hex[:10]}"
                self._sessions[chat_id] = {
                    "id": chat_id,
                    "title": _derive_title(user_content),
                    "model_key": model_key,
                    "created_at": now,
                    "updated_at": now,
                    "messages": [],
                }

            session = self._sessions[chat_id]
            if not session["messages"] or session.get("title") == "New Pinkie Chat":
                session["title"] = _derive_title(user_content)

            zero_sys = bool(chat_result.get("zero_system_prompt", True))
            sys_mode = str(
                chat_result.get(
                    "system_prompt_mode",
                    "none" if zero_sys else "oracle_constitution",
                )
            )
            custom_sys = chat_result.get("custom_system_prompt")
            enable_thinking = bool(chat_result.get("enable_thinking", False))
            thinking_text = chat_result.get("thinking")
            thinking_truncated = bool(chat_result.get("thinking_truncated", False))
            response_truncated = bool(chat_result.get("response_truncated", thinking_truncated))

            session["messages"].append(
                {"role": "user", "content": user_content, "timestamp": now}
            )
            session["messages"].append(
                {
                    "role": "assistant",
                    "content": chat_result.get("reply", ""),
                    "thinking": thinking_text,
                    "thinking_truncated": thinking_truncated,
                    "response_truncated": response_truncated,
                    "enable_thinking": enable_thinking,
                    "timestamp": now,
                    "model_key": model_key,
                    "zero_system_prompt": zero_sys,
                    "system_prompt_mode": sys_mode,
                    "custom_system_prompt": custom_sys,
                    "rendered_prompt": chat_result.get("rendered_prompt", ""),
                    "metrics": chat_result.get("metrics") or {},
                }
            )
            session["model_key"] = model_key
            session["use_system_prompt"] = sys_mode in ("adapter_constitution", "adapter_custom")
            session["system_prompt_mode"] = sys_mode
            session["custom_system_prompt"] = custom_sys
            session["enable_thinking"] = enable_thinking
            session["updated_at"] = now
            self._save_locked(store_path)
            return self._summarize(session)

    def rename_session(self, chat_id: str, new_title: str) -> dict[str, Any]:
        """Rename an existing chat session."""
        with self._lock:
            self._ensure_loaded_locked()
            store_path, _ = self._resolve_paths()
            if chat_id not in self._sessions:
                raise KeyError(f"Chat session '{chat_id}' not found.")
            self._sessions[chat_id]["title"] = _derive_title(new_title, max_len=80)
            self._save_locked(store_path)
            return self._summarize(self._sessions[chat_id])

    def delete_session(self, chat_id: str) -> dict[str, Any]:
        """Delete a saved chat session from disk."""
        with self._lock:
            self._ensure_loaded_locked()
            store_path, _ = self._resolve_paths()
            if chat_id not in self._sessions:
                raise KeyError(f"Chat session '{chat_id}' not found.")
            del self._sessions[chat_id]
            self._save_locked(store_path)
            return {"deleted": chat_id}

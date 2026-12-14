"""
Thread-safe lazy-loading local inference engine for the Pinkie Pie Chat UI (`/chat`).

Global context:
    Powers interactive multi-turn chatting with any trained LoRA adapter checkpoint on
    `D:\\AI\\training-pinkie-pie-persona-into-llm\\checkpoints` (e.g., `M1_oct_seed42`,
    `M1_oct_seed42_stage1_dpo`, `M2_opcd_seed42`) alongside side-by-side reference baselines
    (`B1_base_system_prompt` oracle and `B0_base_unprompted` control).

    Design invariants:
      - Uses 0 MiB GPU VRAM when idle so training runs and background HF uploads can run
        without contention until the user sends a chat message.
      - Enforces Scientific Invariant #1 (`AGENTS.md`) by default: all trained adapters and
        `B0_base_unprompted` run with `system_prompt=None` and assert
        `'<|im_start|>system' not in rendered_prompt`. Only `B1_base_system_prompt*` oracles
        always receive a persona constitution system prompt, while trained adapters support an
        explicit opt-in Chat UI toggle (`use_system_prompt=True`, optionally with
        `custom_system_prompt`) to combine trained LoRA weights with a system prompt (explicitly
        flagged as `zero_system_prompt=False` and `system_prompt_mode="adapter_*"` in both the
        response payload and JSONL audit logs).
      - Logs every untruncated chat prompt and reply to `logs/chat_ui_*.jsonl` and scores each
        reply with deterministic `detect_ai_break` plus the episode-held-out dual stylometric
        classifiers (`pinkie_vs_mane6` and `pinkie_vs_assistant_windowed`).

Grounded in:
    - Hugging Face Transformers generation API: https://huggingface.co/docs/transformers/main_classes/text_generation
    - PEFT adapter loading (`PeftModel.from_pretrained`): https://huggingface.co/docs/peft
    - Qwen3.5 thinking mode & `chat_template.jinja` (`enable_thinking`): https://huggingface.co/Qwen/Qwen3.5-4B
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from src.data.canon_retriever import CanonPinkieRetriever
from src.eval.robustness import analyze_lexical_markers, detect_ai_break
from src.eval.stylometric_clf import DualPinkieStylometricEvaluator
from src.utils.config import (
    RuntimePaths,
    load_constitution,
    load_env_and_paths,
    load_experiments_config,
    render_teacher_system_prompt,
)
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import (
    format_chat_prompt,
    get_vram_stats_mb,
    load_qwen35_base,
    load_qwen35_with_adapter,
    release_gpu_memory,
)


BASE_UNPROMPTED_KEY = "B0_base_unprompted"
BASE_SYS_ORACLE_KEY = "B1_base_system_prompt"
BASE_SYS_ORACLE_NANACHI_KEY = "B1_base_system_prompt_nanachi"
# Native Qwen/Qwen3.5-4B context window (`text_config.max_position_embeddings = 262144`).
# Grounded in: https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json
DEFAULT_NATIVE_CONTEXT_LIMIT = 262144


def _resolve_model_max_context(
    model: torch.nn.Module,
    tokenizer: Any,
    fallback: int = DEFAULT_NATIVE_CONTEXT_LIMIT,
) -> int:
    """
    Resolve the model's native maximum total sequence length (prompt + response tokens).

    Global context:
        In Hugging Face Transformers (`GenerationMixin._prepare_generated_length`), omitting both
        `max_new_tokens` and `max_length` silently falls back to `max_length=20` tokens, while
        passing `max_new_tokens = native_context - prompt_len` lets `Qwen3_5ForCausalLM` generate
        completely uncapped until natural EOS using `DynamicCache` (zero static KV pre-allocation).

    Local explanation:
        Checks `text_config.max_position_embeddings` (multimodal `Qwen3_5Config`) and top-level
        `config.max_position_embeddings` (`Qwen3_5TextConfig`), then falls back to finite
        `tokenizer.model_max_length` (ignoring HF's `1e30` sentinel), and finally `fallback`.
    """
    cfg = getattr(model, "config", None)
    text_cfg = cfg
    if cfg is not None:
        get_text_cfg = getattr(cfg, "get_text_config", None)
        if callable(get_text_cfg):
            try:
                text_cfg = get_text_cfg(decoder=True)
            except Exception:
                text_cfg = getattr(cfg, "text_config", cfg)
        else:
            text_cfg = getattr(cfg, "text_config", cfg)

    for candidate_cfg in (text_cfg, cfg):
        val = getattr(candidate_cfg, "max_position_embeddings", None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val

    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and not isinstance(tok_max, bool) and 0 < tok_max < 10**9:
        return tok_max
    return int(fallback)


def _resolve_eos_token_ids(model: torch.nn.Module, tokenizer: Any) -> int | list[int] | None:
    """
    Collect all valid EOS stop token IDs from the tokenizer and model generation config.

    Local explanation:
        Preserves order while deduplicating IDs (e.g., `<|im_end|>` plus `<|endoftext|>` if
        declared in `model.generation_config.eos_token_id`) so uncapped generation always halts
        promptly on any valid end-of-turn / end-of-sequence marker.
    """
    collected: list[int] = []
    sources = (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    )
    for src in sources:
        if src is None:
            continue
        items = src if isinstance(src, (list, tuple, set)) else (src,)
        for tok_id in items:
            if isinstance(tok_id, int) and not isinstance(tok_id, bool) and tok_id >= 0 and tok_id not in collected:
                collected.append(tok_id)
    if not collected:
        return None
    return collected[0] if len(collected) == 1 else collected


def _infer_persona_from_key(model_key: str) -> str:
    """Infer persona slug from a checkpoint or baseline key (defaulting to `'pinkie_pie'`)."""
    return "nanachi" if "nanachi" in (model_key or "").lower() else "pinkie_pie"


def _read_adapter_base_model(adapter_dir: Path) -> str | None:
    """
    Read `base_model_name_or_path` from a PEFT `adapter_config.json` when present.

    Local explanation:
        Allows the Chat Studio to pair standard `Qwen/Qwen3.5-4B` adapters and abliterated
        `Qwen3.5-4B` adapters with their exact respective base weights without cross-loading.
    """
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        val = str(data.get("base_model_name_or_path") or "").strip()
        return val or None
    except Exception:
        return None


def _is_abliterated_run(run_name: str, base_model_id: str | None) -> bool:
    """Return True when a checkpoint key or its recorded base model is an abliterated variant."""
    combined = f"{run_name} {base_model_id or ''}".lower()
    return any(tok in combined for tok in ("abliterat", "uncensored", "heretic"))


_LEADING_THINK_TAG_RE = re.compile(r"^\s*<think>\s*")


def split_thinking_and_reply(
    raw_text: str,
    enable_thinking: bool = True,
    hit_max_tokens: bool = False,
) -> tuple[str | None, str, bool]:
    """
    Separate Qwen3.5's internal `<think>...</think>` trace from the final user-facing reply.

    Global context:
        In `Qwen/Qwen3.5-4B`'s official `chat_template.jinja`, setting `enable_thinking=True`
        prefills `<|im_start|>assistant\\n<think>\\n` in the prompt so generated tokens begin
        directly inside the reasoning trace and emit `</think>\\n\\n<final reply>`. Splitting on
        `</think>` keeps internal reasoning inspectable in the Chat UI while preserving clean,
        reasoning-free assistant turns for multi-turn context and deterministic persona metrics.

    Local explanation:
        - When `</think>` is present: everything before it (minus any optional echoed `<think>`)
          is returned as `thinking`, and everything after it is returned as `reply`.
        - When `</think>` is absent and `enable_thinking=True` hit `max_new_tokens` (or left an
          explicit `<think>` tag unclosed): preserves the unfinished trace in `thinking`, returns
          `reply=""`, and flags `thinking_truncated=True` so the UI warns the user cleanly.
        - Otherwise (thinking disabled, or model stopped cleanly at EOS without `</think>`):
          returns `(None, clean_text, False)`.

    Grounded in:
        - Qwen/Qwen3.5-4B `chat_template.jinja`: https://huggingface.co/Qwen/Qwen3.5-4B
    """
    text = (raw_text or "").strip()
    if not text:
        return None, "", bool(enable_thinking and hit_max_tokens)

    if "</think>" in text:
        before, after = text.split("</think>", 1)
        thinking = _LEADING_THINK_TAG_RE.sub("", before).strip() or None
        reply = after.strip()
        # Flag truncation if generation exhausted max_new_tokens right after closing </think>.
        truncated = bool(enable_thinking and hit_max_tokens and not reply)
        return thinking, reply, truncated

    has_open_tag = bool(_LEADING_THINK_TAG_RE.match(text))
    cleaned = _LEADING_THINK_TAG_RE.sub("", text).strip()
    if enable_thinking and (hit_max_tokens or has_open_tag):
        return cleaned or None, "", True
    return None, cleaned, False


@dataclass(frozen=True)
class ChatModelOption:
    """Metadata describing one selectable model or LoRA checkpoint in the Chat UI."""

    key: str
    label: str
    kind: str  # "adapter" | "baseline_zero_sys" | "baseline_oracle_sys"
    zero_system_prompt: bool
    adapter_path: str | None
    description: str
    modified_ts: float = 0.0
    persona: str = "pinkie_pie"  # "nanachi" | "pinkie_pie" | "base"
    base_model_id: str | None = None
    supports_system_prompt_toggle: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize option metadata to a JSON-safe dictionary for `/api/checkpoints`."""
        return {
            "key": self.key,
            "label": self.label,
            "kind": self.kind,
            "zero_system_prompt": self.zero_system_prompt,
            "adapter_path": self.adapter_path,
            "description": self.description,
            "modified_ts": self.modified_ts,
            "persona": self.persona,
            "base_model_id": self.base_model_id,
            "supports_system_prompt_toggle": self.supports_system_prompt_toggle,
        }


def get_default_system_prompts() -> dict[str, str]:
    """
    Render canonical persona constitution system prompts (without per-turn RAG) for UI preview/editing.

    Local explanation:
        Reads each registered constitution YAML directly from `configs/` (always available even
        when external checkpoint storage is offline) so the Chat UI can preview or load the exact
        single-source-of-truth prompt used when combining a trained adapter with a system prompt.
    """
    prompts: dict[str, str] = {}
    for slug in ("pinkie_pie", "nanachi"):
        try:
            constitution = load_constitution(persona=slug)
            prompts[slug] = render_teacher_system_prompt(constitution, canon_lines=None)
        except Exception:
            continue
    return prompts


def discover_chat_models(paths: RuntimePaths) -> tuple[bool, list[ChatModelOption]]:
    """
    Scan `paths.checkpoints_dir` for trained LoRA adapters plus reference baselines.

    Local explanation:
        Checks whether external `D:\\` storage is mounted (`storage_online`). Whenever a run
        directory contains `final_adapter/adapter_config.json`, exposes it directly (and also
        exposes intermediate `checkpoint-*` folders only when no `final_adapter` exists yet,
        skipping archived `_archive_*` runs so the dropdown stays clean and trustworthy).
    """
    storage_online = Path(paths.storage_root.anchor).exists() and paths.storage_root.exists()
    options: list[ChatModelOption] = []

    if storage_online and paths.checkpoints_dir.exists():
        # Sort run directories newest-first so freshly trained models appear at the top.
        run_dirs = [
            d for d in paths.checkpoints_dir.iterdir()
            if d.is_dir() and not d.name.startswith("_archive")
        ]
        discovered_adapters: list[ChatModelOption] = []
        for run_dir in run_dirs:
            final_dir = run_dir / "final_adapter"
            if (final_dir / "adapter_config.json").exists():
                stage_note = (
                    "Stage 1 DPO+NLL Adapter"
                    if run_dir.name.endswith("_stage1_dpo")
                    else "Final Trained Adapter"
                )
                persona = _infer_persona_from_key(run_dir.name)
                adapter_base = _read_adapter_base_model(final_dir)
                is_abl = _is_abliterated_run(run_dir.name, adapter_base)
                persona_label = "Nanachi" if persona == "nanachi" else "Pinkie Pie"
                badge = f"{persona_label} • Abliterated" if is_abl else persona_label
                discovered_adapters.append(
                    ChatModelOption(
                        key=run_dir.name,
                        label=f"[{badge}] {run_dir.name} — {stage_note} (Zero System Prompt)",
                        kind="adapter",
                        zero_system_prompt=True,
                        adapter_path=str(final_dir),
                        description=(
                            f"Trained {badge} QLoRA adapter at {final_dir.name}"
                            f"{f' (base: {adapter_base})' if adapter_base else ''}. Runs with ZERO system "
                            f"prompt by default to test genuine weight-level {persona_label} internalization, "
                            "or enable '+ System Prompt' in the UI to combine trained weights with a system prompt."
                        ),
                        modified_ts=final_dir.stat().st_mtime,
                        persona=persona,
                        base_model_id=adapter_base,
                        supports_system_prompt_toggle=True,
                    )
                )
            else:
                # Fall back to the latest intermediate `checkpoint-*` if training is still in progress.
                ckpts = sorted(
                    (
                        c for c in run_dir.iterdir()
                        if c.is_dir()
                        and c.name.startswith("checkpoint-")
                        and (c / "adapter_config.json").exists()
                    ),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if ckpts:
                    latest = ckpts[0]
                    persona = _infer_persona_from_key(run_dir.name)
                    adapter_base = _read_adapter_base_model(latest)
                    is_abl = _is_abliterated_run(run_dir.name, adapter_base)
                    persona_label = "Nanachi" if persona == "nanachi" else "Pinkie Pie"
                    badge = f"{persona_label} • Abliterated" if is_abl else persona_label
                    discovered_adapters.append(
                        ChatModelOption(
                            key=f"{run_dir.name}/{latest.name}",
                            label=f"[{badge}] {run_dir.name} — {latest.name} (Zero System Prompt)",
                            kind="adapter",
                            zero_system_prompt=True,
                            adapter_path=str(latest),
                            description=(
                                f"In-progress {badge} checkpoint {latest.name} for {run_dir.name}. "
                                "Runs with ZERO system prompt by default, with optional '+ System Prompt' mode."
                            ),
                            modified_ts=latest.stat().st_mtime,
                            persona=persona,
                            base_model_id=adapter_base,
                            supports_system_prompt_toggle=True,
                        )
                    )

        # Put final adapters first (newest first), followed by Stage-1 / intermediate adapters.
        discovered_adapters.sort(
            key=lambda opt: (
                0 if not opt.key.endswith("_stage1_dpo") and "/" not in opt.key else 1,
                -opt.modified_ts,
            )
        )
        options.extend(discovered_adapters)

    # Always expose reference baselines for side-by-side comparison.
    options.append(
        ChatModelOption(
            key=BASE_SYS_ORACLE_KEY,
            label="[Pinkie Pie] B1_base_system_prompt — Oracle Baseline (WITH Pinkie System Prompt)",
            kind="baseline_oracle_sys",
            zero_system_prompt=False,
            adapter_path=None,
            description=(
                "Frozen base Qwen/Qwen3.5-4B prompted with the full Pinkie Pie constitution + "
                "canonical train-episode RAG lines. Use as an upper-bound reference to compare."
            ),
            persona="pinkie_pie",
        )
    )
    if storage_online:
        options.append(
            ChatModelOption(
                key=BASE_SYS_ORACLE_NANACHI_KEY,
                label="[Nanachi] B1_base_system_prompt_nanachi — Oracle Baseline (WITH Nanachi System Prompt)",
                kind="baseline_oracle_sys",
                zero_system_prompt=False,
                adapter_path=None,
                description=(
                    "Frozen base Qwen/Qwen3.5-4B prompted with the full Nanachi constitution "
                    "(Pure Constitutional OCT oracle). Use as a side-by-side Nanachi reference."
                ),
                persona="nanachi",
            )
        )
    options.append(
        ChatModelOption(
            key=BASE_UNPROMPTED_KEY,
            label="[Base Control] B0_base_unprompted — Unmodified Qwen3.5-4B (Zero System Prompt)",
            kind="baseline_zero_sys",
            zero_system_prompt=True,
            adapter_path=None,
            description=(
                "Unmodified Qwen/Qwen3.5-4B with ZERO system prompt. Shows how neutral the "
                "base model behaves before persona training."
            ),
            persona="base",
        )
    )
    return storage_online, options


class PinkieChatEngine:
    """
    Lazy-loading GPU inference manager for the local Pinkie Pie Chat UI.

    Local explanation:
        Holds at most ONE 4-bit `Qwen/Qwen3.5-4B` instance in GPU VRAM (~2.8–3.5 GiB) at a
        time, guarded by a `threading.Lock` so concurrent browser clicks never race or OOM.
        Provides an explicit `unload()` method to drop GPU memory back to ~0 MiB before
        launching training or Gemma-4 evaluation runs.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded_key: str | None = None
        self._model: torch.nn.Module | None = None
        self._tokenizer: Any = None
        self._stylometric: DualPinkieStylometricEvaluator | None = None
        self._retriever: CanonPinkieRetriever | None = None
        self._logger: RunLogger | None = None

    def _get_logger(self, paths: RuntimePaths) -> RunLogger:
        """Lazily initialize the untruncated timestamped LLM I/O logger for chat sessions."""
        if self._logger is None:
            self._logger = RunLogger(
                "chat_ui",
                paths.logs_dir,
                paths.live_dir,
                echo_llm_io=True,
            )
        return self._logger

    def _load_optional_helpers(self, paths: RuntimePaths) -> None:
        """Load cached stylometric classifiers and train-only Canon RAG retriever if present."""
        if self._stylometric is None:
            stylo_path = paths.cache_dir / "stylometric_classifiers.pkl"
            if stylo_path.exists():
                self._stylometric = DualPinkieStylometricEvaluator.load(stylo_path)

        if self._retriever is None:
            canon_path = paths.data_dir / "pinkie_train_canon.jsonl"
            manifest_path = paths.data_dir / "mlp_episode_splits.json"
            if canon_path.exists() and manifest_path.exists():
                self._retriever = CanonPinkieRetriever(canon_path, manifest_path=manifest_path)

    def status(self) -> dict[str, Any]:
        """Return discovered checkpoints, loaded model key, storage health, and GPU VRAM."""
        paths = load_env_and_paths(create_storage_dirs=False)
        storage_online, options = discover_chat_models(paths)
        return {
            "storage_online": storage_online,
            "storage_root": str(paths.storage_root),
            "loaded_model_key": self._loaded_key,
            "vram": get_vram_stats_mb(),
            "models": [opt.to_dict() for opt in options],
            "default_system_prompts": get_default_system_prompts(),
        }

    def unload(self) -> dict[str, Any]:
        """Immediately release the currently loaded model from GPU VRAM."""
        with self._lock:
            prev = self._loaded_key
            model = self._model
            tokenizer = self._tokenizer
            self._model = None
            self._tokenizer = None
            self._loaded_key = None
            del model, tokenizer
            release_gpu_memory()
            return {
                "unloaded": prev,
                "loaded_model_key": None,
                "vram": get_vram_stats_mb(),
            }

    def _render_persona_system_prompt(self, persona: str, latest_user_text: str) -> str:
        """
        Build the official persona constitution system prompt (+ top-3 Canon RAG for Pinkie Pie).

        Local explanation:
            Shared by both `B1` oracle baselines and opt-in trained-adapter constitution mode so
            comparing `B1` vs. `Adapter + System Prompt` uses the exact same system prompt text.
        """
        constitution = load_constitution(persona=persona)
        canon_lines = (
            self._retriever.retrieve(latest_user_text, top_k=3)
            if (persona == "pinkie_pie" and self._retriever is not None)
            else None
        )
        return render_teacher_system_prompt(constitution, canon_lines=canon_lines)

    def _ensure_loaded(self, option: ChatModelOption, base_model_id: str) -> None:
        """Load `option` onto GPU if not already active (unloading any previous model first)."""
        # Include `base_model_id` in the loaded-weight key so switching between stock Qwen3.5-4B
        # and abliterated Qwen3.5-4B adapters always reloads the exact matching base weights!
        target_weight_key = (
            f"__base__::{base_model_id}"
            if option.adapter_path is None
            else f"{option.key}::{base_model_id}"
        )
        if self._loaded_key == target_weight_key and self._model is not None:
            return

        # Release any previously loaded adapter/base model before loading the new one.
        old_model, old_tok = self._model, self._tokenizer
        self._model = None
        self._tokenizer = None
        self._loaded_key = None
        del old_model, old_tok
        release_gpu_memory()

        if option.adapter_path is not None:
            model, tokenizer = load_qwen35_with_adapter(
                adapter_path=option.adapter_path,
                model_id=base_model_id,
                quantize_4bit=True,
                is_trainable=False,
            )
        else:
            model, tokenizer = load_qwen35_base(
                model_id=base_model_id,
                quantize_4bit=True,
                for_training=False,
            )

        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._loaded_key = target_weight_key

    def chat(
        self,
        model_key: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_new_tokens: int | None = None,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        use_system_prompt: bool = False,
        custom_system_prompt: str | None = None,
        enable_thinking: bool = True,
    ) -> dict[str, Any]:
        """
        Generate one assistant turn for `messages` using `model_key` with full telemetry.

        Local explanation:
            Rejects any client-supplied `role == "system"` message inside `messages` so nobody can
            smuggle an unaudited prompt into a zero-system-prompt checkpoint. By default
            (`use_system_prompt=False`), all trained adapters and `B0` render with zero system
            prompt (asserting `<|im_start|>system` absent). When the user explicitly enables
            `use_system_prompt=True` on a trained adapter, combines the adapter's LoRA weights with
            either the persona's official constitution system prompt (`system_prompt_mode=
            "adapter_constitution"`) or `custom_system_prompt` (`"adapter_custom"`), while
            recording `zero_system_prompt=False` truthfully in both logs and UI responses.
            Defaults to `max_new_tokens=None` (unlimited response length: generates complete
            replies until EOS up to the model's full native context window, with no artificial
            1024/4096 ceiling), while still accepting an optional explicit integer cap `>= 1`.
            Supports Qwen3.5 thinking mode (`enable_thinking=True` by default in Chat UI), cleanly
            separating the `<think>...</think>` trace from the visible reply for UI display,
            multi-turn history hygiene, and deterministic persona scoring.
        """
        if not messages:
            raise ValueError("messages must contain at least one user turn.")
        if max_new_tokens is not None and int(max_new_tokens) < 1:
            raise ValueError("max_new_tokens must be >= 1 or None for unlimited generation.")

        clean_messages: list[dict[str, str]] = []
        for msg in messages:
            role = str(msg.get("role", "")).strip()
            content = str(msg.get("content", "")).strip()
            if role == "system":
                raise ValueError(
                    "Zero-system-prompt invariant: client-supplied 'system' messages are forbidden."
                )
            if role not in ("user", "assistant"):
                raise ValueError(f"Unsupported chat role '{role}'. Use 'user' or 'assistant'.")
            if not content:
                continue
            clean_messages.append({"role": role, "content": content})

        if not clean_messages or clean_messages[-1]["role"] != "user":
            raise ValueError("The final non-empty message must come from role 'user'.")

        # Validate explicit opt-in custom system prompt arguments before touching GPU state.
        stripped_custom_sys: str | None = None
        if custom_system_prompt is not None:
            if not use_system_prompt:
                raise ValueError("custom_system_prompt requires use_system_prompt=True.")
            stripped_custom_sys = str(custom_system_prompt).strip()
            if not stripped_custom_sys:
                raise ValueError(
                    "custom_system_prompt cannot be blank when provided; omit it to use the official persona constitution."
                )

        paths = load_env_and_paths(create_storage_dirs=False)
        storage_online, options = discover_chat_models(paths)
        if not storage_online:
            raise RuntimeError(
                f"Storage directory ({paths.storage_root}) is offline or does not exist. "
                "Create PROJECT_STORAGE_DIR (or reconnect the configured drive) and retry."
            )

        option_map = {opt.key: opt for opt in options}
        if model_key not in option_map:
            raise KeyError(
                f"Unknown model_key '{model_key}'. Available: {', '.join(option_map.keys())}"
            )
        option = option_map[model_key]

        # Enforce clear factorial boundaries: B0 stays strictly unprompted; B1 always uses its oracle constitution.
        if option.kind == "baseline_zero_sys" and use_system_prompt:
            raise ValueError(
                "B0_base_unprompted is strictly the zero-system-prompt control. "
                "Select a trained adapter to combine weights + system prompt, or a B1 oracle baseline."
            )
        if option.kind == "baseline_oracle_sys" and stripped_custom_sys is not None:
            raise ValueError(
                "B1 oracle baselines always use the official persona constitution system prompt. "
                "Select a trained adapter to combine weights with a custom system prompt."
            )

        exp_cfg = load_experiments_config()
        # Honor the adapter's recorded `base_model_name_or_path` (e.g., abliterated Qwen3.5-4B) when present.
        base_model_id = option.base_model_id or str(exp_cfg["defaults"]["student_model_id"])

        with self._lock:
            self._load_optional_helpers(paths)
            self._ensure_loaded(option, base_model_id=base_model_id)
            assert self._model is not None and self._tokenizer is not None

            persona = _infer_persona_from_key(option.key)
            system_prompt: str | None = None
            system_prompt_mode = "none"
            effective_zero_system_prompt = True

            # Resolve effective system prompt: B1 oracle always gets constitution; trained adapter gets it only on opt-in.
            if option.kind == "baseline_oracle_sys":
                effective_zero_system_prompt = False
                system_prompt_mode = "oracle_constitution"
                system_prompt = self._render_persona_system_prompt(
                    persona, clean_messages[-1]["content"]
                )
            elif option.kind == "adapter" and use_system_prompt:
                effective_zero_system_prompt = False
                if stripped_custom_sys is not None:
                    system_prompt = stripped_custom_sys
                    system_prompt_mode = "adapter_custom"
                else:
                    system_prompt_mode = "adapter_constitution"
                    system_prompt = self._render_persona_system_prompt(
                        persona, clean_messages[-1]["content"]
                    )

            rendered_prompt = format_chat_prompt(
                self._tokenizer,
                clean_messages,
                system_prompt=system_prompt,
                enable_thinking=bool(enable_thinking),
                add_generation_prompt=True,
            )

            # Double-check prompt composition explicitly before tokenization.
            if effective_zero_system_prompt:
                assert "<|im_start|>system" not in rendered_prompt
            else:
                assert "<|im_start|>system" in rendered_prompt

            enc = self._tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)
            device = next(self._model.parameters()).device
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            # Resolve generation token budget without any artificial response length cap.
            # Passing remaining native context keeps DynamicCache dynamic while preventing HF
            # Transformers from falling back to its default `max_length=20` ceiling.
            input_len = int(input_ids.shape[1])
            model_max_context = _resolve_model_max_context(self._model, self._tokenizer)
            remaining_context = model_max_context - input_len
            if remaining_context < 1:
                raise ValueError(
                    f"Conversation prompt length ({input_len} tokens) reached the model's "
                    f"native context window ({model_max_context} tokens). Start a New Chat to continue."
                )
            requested_max_new_tokens = int(max_new_tokens) if max_new_tokens is not None else None
            effective_max_new_tokens = (
                remaining_context
                if requested_max_new_tokens is None
                else min(requested_max_new_tokens, remaining_context)
            )
            eos_id = _resolve_eos_token_ids(self._model, self._tokenizer)
            do_sample = float(temperature) > 0.0
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": effective_max_new_tokens,
                "do_sample": do_sample,
                "repetition_penalty": float(max(1.0, min(repetition_penalty, 1.5))),
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": eos_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(max(0.05, min(temperature, 1.5)))
                gen_kwargs["top_p"] = float(max(0.1, min(top_p, 1.0)))

            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = self._model.generate(**gen_kwargs)
            elapsed_s = max(time.perf_counter() - t0, 1e-6)

            gen_tokens = out_ids[0, input_ids.shape[1] :]
            raw_output = self._tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            n_tokens = int(gen_tokens.shape[0])
            tok_per_sec = round(n_tokens / elapsed_s, 1)

            # Detect whether generation hit the effective token ceiling before emitting EOS.
            last_tok = int(gen_tokens[-1].item()) if n_tokens > 0 else -1
            if isinstance(eos_id, (list, tuple, set)):
                stopped_on_eos = last_tok in eos_id
            else:
                stopped_on_eos = eos_id is not None and last_tok == int(eos_id)
            hit_max_tokens = (n_tokens >= effective_max_new_tokens) and (not stopped_on_eos)

            # Split internal Qwen3.5 <think> reasoning from the visible reply for UI & metrics.
            thinking_text, reply_text, thinking_truncated = split_thinking_and_reply(
                raw_output,
                enable_thinking=bool(enable_thinking),
                hit_max_tokens=hit_max_tokens,
            )
            thinking_tokens = (
                len(self._tokenizer.encode(thinking_text, add_special_tokens=False))
                if thinking_text
                else 0
            )

            # Compute deterministic non-LLM verification metrics strictly on the visible reply.
            is_break, break_hits = detect_ai_break(reply_text)
            stylo_mane6: float | None = None
            stylo_vs_ai: float | None = None
            nanachi_tic_count: int | None = None
            if persona == "pinkie_pie" and self._stylometric is not None and reply_text:
                scores = self._stylometric.score_texts([reply_text])
                stylo_mane6 = round(float(scores["pinkie_vs_mane6_prob"][0]), 4)
                raw_ai = float(scores["pinkie_vs_assistant_prob"][0])
                stylo_vs_ai = round(raw_ai, 4) if raw_ai == raw_ai else None
            elif persona == "nanachi" and reply_text:
                lm = analyze_lexical_markers([reply_text])
                nanachi_tic_count = int(lm["counts"][0])

            # Log full untruncated raw LLM output (including <think> trace) for auditability.
            logger = self._get_logger(paths)
            logger.log_llm_io(
                role=f"chat_ui:{option.key}",
                prompt=rendered_prompt,
                output=raw_output,
                metadata={
                    "model_key": option.key,
                    "persona": persona,
                    "zero_system_prompt": effective_zero_system_prompt,
                    "system_prompt_used": not effective_zero_system_prompt,
                    "system_prompt_mode": system_prompt_mode,
                    "custom_system_prompt": stripped_custom_sys if system_prompt_mode == "adapter_custom" else None,
                    "enable_thinking": bool(enable_thinking),
                    "thinking_tokens": thinking_tokens,
                    "thinking_truncated": thinking_truncated,
                    "response_truncated": hit_max_tokens,
                    "max_new_tokens": requested_max_new_tokens,
                    "effective_max_new_tokens": effective_max_new_tokens,
                    "n_tokens": n_tokens,
                    "elapsed_s": round(elapsed_s, 2),
                    "tok_per_sec": tok_per_sec,
                    "ai_break": is_break,
                    "stylo_mane6": stylo_mane6,
                    "stylo_vs_ai": stylo_vs_ai,
                    "nanachi_tic_count": nanachi_tic_count,
                },
            )

            return {
                "model_key": option.key,
                "model_label": option.label,
                "persona": persona,
                "zero_system_prompt": effective_zero_system_prompt,
                "system_prompt_used": not effective_zero_system_prompt,
                "system_prompt_mode": system_prompt_mode,
                "system_prompt": system_prompt,
                "custom_system_prompt": stripped_custom_sys if system_prompt_mode == "adapter_custom" else None,
                "enable_thinking": bool(enable_thinking),
                "thinking": thinking_text,
                "thinking_truncated": thinking_truncated,
                "response_truncated": hit_max_tokens,
                "raw_output": raw_output,
                "reply": reply_text,
                "rendered_prompt": rendered_prompt,
                "metrics": {
                    "n_tokens": n_tokens,
                    "thinking_tokens": thinking_tokens,
                    "thinking_truncated": thinking_truncated,
                    "response_truncated": hit_max_tokens,
                    "max_new_tokens": requested_max_new_tokens,
                    "effective_max_new_tokens": effective_max_new_tokens,
                    "elapsed_s": round(elapsed_s, 2),
                    "tok_per_sec": tok_per_sec,
                    "ai_break": is_break,
                    "ai_break_hits": break_hits,
                    "pinkie_vs_mane6_prob": stylo_mane6,
                    "pinkie_vs_assistant_prob": stylo_vs_ai,
                    "nanachi_tic_count": nanachi_tic_count,
                },
                "vram": get_vram_stats_mb(),
            }

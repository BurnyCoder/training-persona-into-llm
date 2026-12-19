"""
Model loading, QLoRA hybrid-backbone targeting, strict zero-system-prompt formatting,
and GPU memory lifecycle management for `Qwen/Qwen3.5-4B` and `google/gemma-4-E4B-it`.

Global context:
    Centralizes all model loading and prompt rendering so every training method (OCT, OPCD,
    Prompt Baking, SFT baselines) and every evaluation script shares identical tokenization,
    enforces the non-negotiable zero-system-prompt invariant on student calls, excludes the
    frozen `visual` ViT encoder from QLoRA adapters on `Qwen3_5ForConditionalGeneration`,
    and exposes the exact 32-layer `language_model.layers` list (24 Gated DeltaNet + 8 Full
    Attention) needed for Persona Vectors and hybrid-architecture ablations.

Grounded in:
    - Qwen/Qwen3.5-4B config & chat template: https://huggingface.co/Qwen/Qwen3.5-4B
    - Google Gemma 4 E4B-it chat template: https://huggingface.co/google/gemma-4-E4B-it
    - QLoRA (Dettmers et al., 2023): https://arxiv.org/abs/2305.14314
    - PEFT LoraConfig exclude_modules / target_modules: https://huggingface.co/docs/peft
    - Persona Vectors layer mapping: https://github.com/safety-research/persona_vectors/blob/main/training.py
"""

from __future__ import annotations

import gc
import importlib.util
import os
import re
from typing import Any

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)


def release_gpu_memory(*objects: Any) -> None:
    """
    Explicitly delete model/optimizer references and reclaim CUDA memory on 8 GB GPUs.

    Local explanation:
        Required before swapping between `Qwen/Qwen3.5-4B` (~2.6–6 GB) and
        `google/gemma-4-E4B-it` (~5.5 GB) on an 8 GB RTX 5070 Laptop GPU.
    """
    for obj in objects:
        del obj
    gc.collect()
    if cuda_device_visible():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def cuda_device_visible() -> bool:
    """
    Return True only if CUDA is usable AND at least one device is visible to this process.

    Local explanation:
        `torch.cuda.is_available()` may be True while `torch.cuda.device_count() == 0` (observed with
        `CUDA_VISIBLE_DEVICES=""` on Windows), and `torch.cuda.get_device_properties(0)` then raises
        `AssertionError("Invalid device id")`. Both checks are documented in
        https://pytorch.org/docs/stable/cuda.html (`is_available`, `device_count`).
    """
    return torch.cuda.is_available() and torch.cuda.device_count() > 0


def get_vram_stats_mb() -> dict[str, float]:
    """Return current and peak allocated CUDA memory in MiB for telemetry logging."""
    if not cuda_device_visible():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
    }


def _parse_optional_bool_env(var_name: str) -> bool | None:
    """Parse an optional boolean environment variable (`1/true/yes/on` vs `0/false/no/off`)."""
    raw = os.environ.get(var_name, "").strip().lower()
    if not raw:
        return None
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def is_rocm_backend() -> bool:
    """
    Return True when PyTorch is compiled against AMD ROCm/HIP (`torch.version.hip` is set).

    Global context:
        Enables safe automatic defaults on AMD RDNA 4 (`gfx1201`, e.g., Radeon AI PRO R9700)
        under Arch Linux without changing any NVIDIA CUDA code path.
        Grounded in PyTorch ROCm docs: https://pytorch.org/docs/stable/notes/hip.html
    """
    return bool(getattr(torch.version, "hip", None))


def resolve_quantize_4bit(requested: bool = True) -> bool:
    """
    Resolve whether to load 4-bit NF4 quantization or native BF16 weights.

    Local explanation:
        Honors `QUANTIZE_4BIT=0` (recommended on >=32–64 GB VRAM workstations such as AMD Radeon
        AI PRO R9700 so `Qwen/Qwen3.5-4B` (~9.3 GB) and `google/gemma-4-E4B-it` run in fast native
        `bfloat16` without `bitsandbytes` overhead); preserves `requested` (`True`) by default so
        8 GB RTX 5070 and RunPod H100 QLoRA runs remain numerically identical.
    """
    override = _parse_optional_bool_env("QUANTIZE_4BIT")
    return requested if override is None else override


def resolve_use_hub_kernels() -> bool:
    """
    Resolve Hugging Face Hub `use_kernels` flag safely across NVIDIA CUDA and AMD ROCm.

    Local explanation:
        On NVIDIA GPUs with Triton (`triton-windows` or Linux CUDA Triton), enables fast
        `kernels-community/fla` Flash Linear Attention kernels. On AMD ROCm (`gfx1201`), defaults
        to `False` unless `USE_HUB_KERNELS=1` is explicitly exported to avoid documented Triton
        `tritonamdgpu-pipeline` deadlocks in FLA kernels on RDNA 4.
    """
    override = _parse_optional_bool_env("USE_HUB_KERNELS")
    if override is not None:
        return override
    if is_rocm_backend():
        return False
    return importlib.util.find_spec("triton") is not None


def resolve_trainer_optimizer(quantize_4bit: bool | None = None) -> str:
    """
    Choose the safest Trainer optimizer string (`paged_adamw_8bit` vs `adamw_torch`).

    Global context:
        Uses standard PyTorch `adamw_torch` when running native BF16 (`QUANTIZE_4BIT=0`) or on
        AMD ROCm (`is_rocm_backend()`) to avoid `bitsandbytes` paged-optimizer state corruption
        reported on RDNA 4 (`gfx1201`) while keeping `paged_adamw_8bit` on NVIDIA 4-bit QLoRA.
    """
    env_opt = os.environ.get("TRAINER_OPTIM", "").strip()
    if env_opt:
        return env_opt
    effective_q4 = resolve_quantize_4bit(True if quantize_4bit is None else quantize_4bit)
    if (not effective_q4) or is_rocm_backend():
        return "adamw_torch"
    return "paged_adamw_8bit"


def resolve_device_map() -> str | dict[str, int]:
    """
    Resolve single-GPU `device_map` cleanly across single-GPU and multi-GPU workstations.

    Local explanation:
        Defaults to `{"": 0}` whenever a CUDA/ROCm GPU is visible so 4B models (~3 GB 4-bit,
        ~9.3 GB BF16) stay strictly on GPU 0 instead of being sharded by `device_map="auto"`
        across dual 32 GB R9700 cards or onto an integrated Ryzen iGPU. Honors explicit
        `DEVICE_MAP=auto` when requested.
    """
    env_dm = os.environ.get("DEVICE_MAP", "").strip()
    if env_dm:
        return env_dm
    return {"": 0} if torch.cuda.is_available() else "auto"


def build_lora_optimizer(
    trainable_params: list[torch.nn.Parameter],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.98),
    weight_decay: float = 0.01,
    quantize_4bit: bool | None = None,
) -> torch.optim.Optimizer:
    """
    Construct the LoRA optimizer (`torch.optim.AdamW` on BF16/ROCm, `PagedAdamW8bit` on CUDA QLoRA).

    Local explanation:
        Lazy-imports `bitsandbytes` only when 8-bit paged AdamW is actually selected so custom
        loops (`opcd.py`, `prompt_baking.py`) run cleanly in native BF16 on AMD ROCm without
        requiring CUDA/HIP `bitsandbytes` paged-optimizer kernels.
    """
    opt_name = resolve_trainer_optimizer(quantize_4bit=quantize_4bit)
    if opt_name == "adamw_torch":
        return torch.optim.AdamW(
            trainable_params, lr=lr, betas=betas, weight_decay=weight_decay
        )
    import bitsandbytes as bnb

    return bnb.optim.PagedAdamW8bit(
        trainable_params, lr=lr, betas=betas, weight_decay=weight_decay
    )


def recommend_inference_batch_size(
    default_8gb: int = 8,
    high_vram_target: int = 64,
    min_vram_gb_for_scale: float = 40.0,
) -> int:
    """
    Select an OOM-safe inference generation batch size scaled to available GPU VRAM.

    Global context:
        Autoregressive `Qwen/Qwen3.5-4B` DeltaNet decoding is CPU-dispatch-bound at small batch
        sizes; keeping `batch_size=8` on a 32–80 GB GPU wastes >75% of VRAM and stalls behind
        host launch latency, whereas scaling to `batch_size=32–64` yields a major wall-clock
        speedup with identical model weights, sampling distribution, and outputs.
        Honors optional `INFERENCE_BATCH_SIZE` environment override when set to a positive int.
    """
    env_val = os.environ.get("INFERENCE_BATCH_SIZE", "").strip()
    if env_val.isdigit() and int(env_val) > 0:
        return int(env_val)
    if not cuda_device_visible():
        return default_8gb
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if total_vram_gb >= min_vram_gb_for_scale:
        return high_vram_target
    if total_vram_gb >= 30.0:
        return min(high_vram_target, max(default_8gb, default_8gb * 4))
    if total_vram_gb >= 20.0:
        return min(high_vram_target, max(default_8gb, default_8gb * 2))
    return default_8gb


def build_bnb_4bit_config() -> BitsAndBytesConfig:
    """
    Construct the standardized 4-bit NF4 double-quantization config for Blackwell `sm_120`.

    Local explanation:
        Uses `torch.bfloat16` compute dtype (natively accelerated on Blackwell Tensor Cores),
        NormalFloat4 (`nf4`), and nested double quantization (`bnb_4bit_use_double_quant=True`).
    """
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def get_language_model_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """
    Locate the exact 32-layer transformer/DeltaNet ModuleList across plain, multimodal, and PEFT wrappers.

    Global context:
        Fixes the `safety-research/persona_vectors` `_POSSIBLE_LAYER_ATTRS` omission where
        `Qwen3_5ForConditionalGeneration` stores layers under `model.language_model.layers`
        (and PEFT wraps it under `base_model.model.model.language_model.layers`).
    """
    candidate_paths = (
        "base_model.model.model.language_model.layers",
        "base_model.model.language_model.layers",
        "base_model.model.model.layers",
        "model.language_model.layers",
        "language_model.layers",
        "model.layers",
    )
    for path in candidate_paths:
        cur: Any = model
        found = True
        for attr in path.split("."):
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                found = False
                break
        if found and isinstance(cur, torch.nn.ModuleList):
            return cur
    raise AttributeError(
        "Could not locate language_model ModuleList on model. "
        f"Top-level children: {[n for n, _ in model.named_children()]}"
    )


def get_layer_types(model: torch.nn.Module) -> list[str]:
    """
    Return the ordered list of layer types (`linear_attention` vs `full_attention`) for Qwen3.5.

    Local explanation:
        Reads `text_config.layer_types` on `Qwen3_5ForConditionalGeneration` (24 Gated DeltaNet
        `linear_attention` layers + 8 `full_attention` layers) so mechanistic Persona Vector
        probes can stratify results by layer architecture.
    """
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is not None:
        return list(layer_types)
    num_layers = len(get_language_model_layers(model))
    return ["full_attention"] * num_layers


def load_qwen35_base(
    model_id: str = "Qwen/Qwen3.5-4B",
    quantize_4bit: bool = True,
    for_training: bool = False,
) -> tuple[torch.nn.Module, Any]:
    """
    Load `Qwen/Qwen3.5-4B` and its tokenizer cleanly for text-only training or inference.

    Local explanation:
        Uses the text-only `AutoModelForCausalLM` (`Qwen3_5ForCausalLM`, decoder blocks at
        `model.layers`; all published adapters were trained on this module tree) and falls back to
        `AutoModelForImageTextToText` only if that fails. Adapters trained on the CausalLM tree do NOT
        load into the multimodal tree (`model.language_model.layers`; 0/496 tensors, review-08), so the
        fallback is for base-model use only. Configures 4-bit NF4 when
        `quantize_4bit=True`, freezes the `visual` tower unconditionally, and sets left-padding
        on the tokenizer for batched generation.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    effective_q4 = resolve_quantize_4bit(quantize_4bit)
    use_kernels = resolve_use_hub_kernels()
    load_kwargs: dict[str, Any] = {
        "device_map": resolve_device_map(),
        "trust_remote_code": True,
        "dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        "use_kernels": use_kernels,
    }
    if effective_q4:
        load_kwargs["quantization_config"] = build_bnb_4bit_config()

    try:
        # Prefer text-only CausalLM class when supported (skips unused ViT `visual` weights,
        # saving ~500 MiB VRAM and ~80s load time on 8 GB GPUs!).
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)

    # Explicitly freeze the vision encoder so text-only persona adaptation never perturbs `visual`.
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False

    if for_training:
        if effective_q4:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True
            )
        else:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        # Disable KV cache during training forward passes (required with gradient checkpointing).
        if hasattr(model, "config"):
            model.config.use_cache = False
            if hasattr(model.config, "text_config"):
                model.config.text_config.use_cache = False

    return model, tokenizer


def attach_qwen35_lora(
    model: torch.nn.Module,
    target_modules: list[str],
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
) -> PeftModel:
    """
    Attach QLoRA adapters to the decoder's linear projections, never to the vision tower.

    Local explanation:
        Two paths, chosen by which module names exist on the loaded model:
        - multimodal checkpoint layout (`model.language_model.layers.N...`): an anchored regex keeps
          LoRA inside `language_model`;
        - text-only layout (`model.layers.N...`): the production path, because `Qwen/Qwen3.5-4B` is
          loaded as a text-only `AutoModelForCausalLM` (AGENTS.md invariant 5); `target_modules` is
          passed as a leaf-name list with `exclude_modules` for any vision/`lm_head` modules.
        Either way all 32 decoder blocks are adapted (24 Gated DeltaNet + 8 full-attention mixers and
        32 MLPs) unless the target list is ablated (A6/A6b), and the final assert checks that no vision
        parameter is trainable. PEFT `LoraConfig.target_modules` accepts a regex string or a list:
        https://huggingface.co/docs/peft/package_reference/lora
    """
    # Build anchored regex matching only leaf names under `language_model` (never `visual`).
    leaf_pattern = "|".join(re.escape(m) for m in target_modules)
    target_regex = rf"^model\.language_model\.layers\.\d+\..*\.({leaf_pattern})$"

    # Use the regex only if it matches (multimodal layout); otherwise use the leaf-name list with
    # exclude_modules, which is the path the text-only production model takes.
    matched_names = [
        name for name, _ in model.named_modules() if re.match(target_regex, name)
    ]
    if matched_names:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=target_regex,
        )
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=target_modules,
            exclude_modules=["visual", "vision_tower", "lm_head"],
        )

    peft_model = get_peft_model(model, lora_cfg)

    # Hard scientific invariant: assert ZERO trainable weights exist inside `visual`.
    visual_trainable = [
        n for n, p in peft_model.named_parameters() if p.requires_grad and ("visual" in n or "vision" in n)
    ]
    assert not visual_trainable, f"Invariant violated: visual params trainable: {visual_trainable[:5]}"

    return peft_model


def load_qwen35_with_adapter(
    adapter_path: str,
    model_id: str = "Qwen/Qwen3.5-4B",
    quantize_4bit: bool = True,
    is_trainable: bool = False,
) -> tuple[PeftModel, Any]:
    """Load base `Qwen/Qwen3.5-4B` and attach a saved PEFT LoRA adapter checkpoint."""
    base_model, tokenizer = load_qwen35_base(
        model_id=model_id, quantize_4bit=quantize_4bit, for_training=is_trainable
    )
    model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=is_trainable)
    return model, tokenizer


def set_lora_scaling(peft_model: PeftModel, alpha_multiplier: float) -> None:
    """
    Scale all LoRA adapter contributions by `alpha_multiplier` (adapter-scale sweep `A7_half_baking_sweep`).

    Global context:
        Multiplies every LoRA layer's active `scaling[adapter]` by `alpha_multiplier` relative to its
        base scaling `lora_alpha / r` (PEFT's non-rsLoRA scaling), i.e. evaluates theta_0 + alpha * delta_LoRA,
        a task-arithmetic-style weight interpolation (Ilharco et al. 2023, arXiv:2212.04089). This is NOT
        the half-baking of Bhargava et al. (2024, Prompt Baking, arXiv:2409.13697), which is early
        stopping of baking; that is `A7b_true_half_baking` (the `round1_epoch1` checkpoint).
    """
    for module in peft_model.modules():
        if hasattr(module, "scaling") and hasattr(module, "r") and hasattr(module, "lora_alpha"):
            for adapter_name, rank in module.r.items():
                if rank > 0 and adapter_name in module.lora_alpha:
                    base_scale = module.lora_alpha[adapter_name] / rank
                    module.scaling[adapter_name] = base_scale * alpha_multiplier


def format_chat_prompt(
    tokenizer: Any,
    user_messages: list[dict[str, str]] | str,
    system_prompt: str | None = None,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    """
    Render a Qwen3.5 chat prompt while strictly enforcing the zero-system-prompt invariant.

    Local explanation:
        - Accepts either a single user string or a list of `{role, content}` dicts.
        - If `system_prompt is None`, prepends NO system message and explicitly asserts
          `'<|im_start|>system' not in rendered` (Invariant #1 in `AGENTS.md`).
        - Explicitly passes `enable_thinking` to `tokenizer.apply_chat_template` so Qwen3.5
          never silently defaults to long `<think>` chains during fast Pinkie Pie chat.
    """
    if isinstance(user_messages, str):
        messages = [{"role": "user", "content": user_messages}]
    else:
        messages = [dict(m) for m in user_messages]

    if system_prompt is not None:
        messages = [{"role": "system", "content": system_prompt}] + messages
    else:
        # Guard against callers accidentally embedding a system message inside `user_messages`.
        for m in messages:
            if m.get("role") == "system":
                raise ValueError(
                    "Zero-system-prompt invariant violated: system message passed when system_prompt=None."
                )

    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )

    # Explicit raise (not `assert`): asserts are stripped under `python -O`, which would silently
    # disable AGENTS.md Invariant #1 (https://docs.python.org/3/reference/simple_stmts.html#assert).
    if system_prompt is None and "<|im_start|>system" in rendered:
        raise ValueError(
            "Zero-system-prompt invariant violated: rendered prompt contains <|im_start|>system!"
        )

    return rendered


def load_gemma4_judge(
    model_id: str = "google/gemma-4-E4B-it",
    quantize_4bit: bool = True,
) -> tuple[torch.nn.Module, Any]:
    """
    Load independent cross-family Gemma 4 judge model (`google/gemma-4-E4B-it` or `E2B-it`).

    Global context:
        Must be called ONLY after unloading `Qwen/Qwen3.5-4B` via `release_gpu_memory()` so
        4-bit `google/gemma-4-E4B-it` (~5.5 GB VRAM) fits comfortably inside the 8 GB RTX 5070.
    """
    # Use AutoTokenizer directly (text-only judging never needs Gemma4VideoProcessor / torchvision).
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    effective_q4 = resolve_quantize_4bit(quantize_4bit)
    use_kernels = resolve_use_hub_kernels()
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if cuda_device_visible()
        else 0.0
    )
    # On <=10 GB GPUs, Gemma-4 E4B's Per-Layer Embeddings exceed dedicated VRAM; proactively
    # place non-quantized embeddings on CPU via bnb fp32 offload to avoid slow WDDM shared-RAM paging.
    use_offload = effective_q4 and ("e4b" in model_id.lower()) and (0.0 < total_vram_gb <= 10.0)
    load_kwargs: dict[str, Any] = {
        "device_map": "auto" if use_offload else resolve_device_map(),
        "trust_remote_code": True,
        "dtype": compute_dtype,
        "use_kernels": use_kernels,
    }
    if use_offload:
        load_kwargs["max_memory"] = {0: "6500MiB", "cpu": "18GiB"}
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
    elif effective_q4:
        load_kwargs["quantization_config"] = build_bnb_4bit_config()

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)

    model.eval()
    return model, tokenizer

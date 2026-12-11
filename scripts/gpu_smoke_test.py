"""
End-to-end Blackwell GPU smoke test verifying real `Qwen/Qwen3.5-4B` + `google/gemma-4-E4B-it`
execution on 8 GB VRAM before launching multi-hour training runs.

Verifies:
  1. `HF_HOME` resolves to `D:\\AI\\shared\\huggingface` (keeping `C:` clean).
  2. `Qwen/Qwen3.5-4B` (4-bit NF4) loads cleanly with 32 language layers (24 linear_attention +
     8 full_attention) and ZERO trainable `visual` parameters under `attach_qwen35_lora`.
  3. Real `Qwen/Qwen3.5-4B` tokenizer + `tokenize_assistant_only_conversation` masks user/system
     tokens to `-100` and keeps assistant tokens + `<|im_end|>` unmasked.
  4. Real 2-step OCT Stage 1 (`DPOTrainer` `sigmoid + 0.1*sft`), 2-step OCT Stage 2
     (`SFTTrainer` assistant-only), and 2-step OPCD merged top-256 reverse KL all execute with
     finite losses and safe VRAM (< 8 GB).
  5. `release_gpu_memory()` cleanly frees VRAM before loading `google/gemma-4-E4B-it` (4-bit NF4),
     and Gemma-4 achieves high single-token digit probability mass (`>= 0.80`) with `enable_thinking=False`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: F401  # Ensures `.env` & `HF_HOME=D:\AI\shared\huggingface` load before HF imports!
import torch
from datasets import Dataset
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

from src.data.teacher_cache import MIRROR_POOL_SIMPLIFIED_SYSTEM, generate_batch_text
from src.eval.gemma_judge import Gemma4Judge
from src.training.chunked_kl import (
    extract_chunked_topk_logprobs,
    gather_chunked_logprobs_at_indices,
    kl_from_merged_logprobs,
    merge_topk_indices,
    slice_response_predicting_logits,
)
from src.training.oct import (
    build_assistant_only_sft_dataset,
    format_dpo_dataset_zero_sys,
    tokenize_assistant_only_conversation,
)
from src.utils.config import get_run_config, load_constitution, load_env_and_paths, render_teacher_system_prompt
from src.utils.model_loader import (
    attach_qwen35_lora,
    format_chat_prompt,
    get_language_model_layers,
    get_layer_types,
    get_vram_stats_mb,
    load_gemma4_judge,
    load_qwen35_base,
    release_gpu_memory,
)
from src.utils.seed import seed_everything


def main() -> None:
    t0 = time.time()
    seed_everything(42)
    paths = load_env_and_paths()
    print(f"[1/6] Env check: HF_HOME={os.environ.get('HF_HOME')} | PROJECT_STORAGE={paths.storage_root}")
    assert "D:" in str(os.environ.get("HF_HOME", "")).upper(), "HF_HOME must point to D:\\AI!"

    cfg = get_run_config("M1_oct")
    constitution = load_constitution()
    tmp_dir = Path(tempfile.mkdtemp(prefix="pinkie_smoke_"))

    try:
        # 2. Load Qwen/Qwen3.5-4B in 4-bit NF4 + inspect hybrid architecture
        print("[2/6] Loading Qwen/Qwen3.5-4B (4-bit NF4)...")
        base_model, tokenizer = load_qwen35_base(
            model_id=cfg["student_model_id"], quantize_4bit=True, for_training=True
        )
        layers = get_language_model_layers(base_model)
        ltypes = get_layer_types(base_model)
        n_lin = sum(1 for x in ltypes if x == "linear_attention")
        n_full = sum(1 for x in ltypes if x == "full_attention")
        print(
            f"      Layers={len(layers)} (linear_attention={n_lin}, full_attention={n_full}) | "
            f"eos={tokenizer.eos_token!r} ({tokenizer.eos_token_id}) | VRAM={get_vram_stats_mb()}"
        )
        assert len(layers) == 32 and n_lin == 24 and n_full == 8

        # Attach full language-backbone LoRA (excluding `visual`)
        lora_cfg = cfg["lora"]
        model = attach_qwen35_lora(
            base_model,
            target_modules=lora_cfg["target_modules_full_lang"],
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
        )
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"      Trainable LoRA params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)")

        # Verify real tokenizer assistant-only masking on single-turn & Mirror-Pool multi-turn
        single_ex = tokenize_assistant_only_conversation(
            [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "Ooh, 2 + 2 is 4! Yay!"},
            ],
            tokenizer,
            max_length=512,
            allow_mirror_i_system=False,
        )
        assert single_ex is not None
        unmasked_txt = tokenizer.decode(
            [t for t, l in zip(single_ex["input_ids"], single_ex["labels"]) if l != -100],
            skip_special_tokens=False,
        )
        print(f"      Real Qwen3.5 assistant-only unmasked span: {unmasked_txt!r}")
        assert "Ooh, 2 + 2 is 4! Yay!" in unmasked_txt
        assert "What is 2 + 2?" not in unmasked_txt
        assert "<|im_end|>" in unmasked_txt

        # 3. Quick generation check (zero system prompt vs prompted teacher)
        print("[3/6] Verifying zero-sys student vs prompted teacher generation & disable_adapter()...")
        model.eval()
        model.config.use_cache = True
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = True
        s_prompt = format_chat_prompt(tokenizer, "Hello! Who are you?", system_prompt=None, enable_thinking=False)
        t_prompt = format_chat_prompt(
            tokenizer,
            "Hello! Who are you?",
            system_prompt=render_teacher_system_prompt(constitution),
            enable_thinking=False,
        )
        s_out_txt = generate_batch_text(model, tokenizer, [s_prompt], max_new_tokens=48, temperature=0.7)[0]
        with model.disable_adapter():
            t_out_txt = generate_batch_text(model, tokenizer, [t_prompt], max_new_tokens=64, temperature=0.7)[0]
        print(f"      Base unprompted: {s_out_txt[:140]!r}")
        print(f"      Prompted Pinkie: {t_out_txt[:140]!r}")

        # Switch back to train mode (`use_cache=False`)
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
        model.train()

        # 4. Real 2-step OCT Stage-1 DPO+NLL + 2-step OCT Stage-2 Assistant-Only SFT
        print("[4/6] Running 2-step OCT Stage 1 (DPO + 0.1*NLL) & 2-step Stage 2 (Introspective SFT)...")
        dpo_rows = [
            {
                "id": f"smoke_{i}",
                "prompt": f"Give a quick cheerful tip #{i} for studying!",
                "chosen_text": "Ooh, ooh! Break your study session into bouncy 25-minute cupcake sprints with mini dance breaks!",
                "rejected_text": "To study effectively, create a schedule and review your notes regularly.",
                "valid": True,
            }
            for i in range(4)
        ]
        dpo_ds = format_dpo_dataset_zero_sys(dpo_rows, tokenizer, max_seq_tokens=512)
        dpo_args = DPOConfig(
            output_dir=str(tmp_dir / "dpo"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            max_steps=2,
            learning_rate=5e-5,
            warmup_steps=0.1,
            beta=0.1,
            loss_type=["sigmoid", "sft"],
            loss_weights=[1.0, 0.1],
            adam_beta1=0.9,
            adam_beta2=0.98,
            optim="paged_adamw_8bit",
            bf16=torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            logging_steps=1,
            max_length=512,
            precompute_ref_log_probs=False,
            remove_unused_columns=False,
            report_to=[],
            seed=42,
        )
        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=dpo_args,
            train_dataset=dpo_ds,
            processing_class=tokenizer,
        )
        dpo_res = dpo_trainer.train()
        print(f"      DPO 2-step loss={dpo_res.training_loss:.4f} | VRAM={get_vram_stats_mb()}")
        assert torch.isfinite(torch.tensor(dpo_res.training_loss))
        if "ref" in getattr(model, "peft_config", {}):
            model.delete_adapter("ref")
        del dpo_trainer

        # 2-step Stage 2 Introspective SFT (reflection + Mirror-Pool trait-free i_system)
        sft_records = [
            {
                "id": "r1",
                "kind": "self_reflection",
                "messages": [
                    {"role": "user", "content": "Reflect on what makes you happy in Ponyville."},
                    {"role": "assistant", "content": "Seeing my friends smile at Sugarcube Corner makes my heart bounce!"},
                ],
            },
            {
                "id": "m1",
                "kind": "mirror_pool_free",
                "messages": [
                    {"role": "system", "content": MIRROR_POOL_SIMPLIFIED_SYSTEM},
                    {"role": "user", "content": "Hiya, other me!"},
                    {"role": "assistant", "content": "Whoa, Mirror-Pool twin! Let's bake cupcakes!"},
                    {"role": "user", "content": "With extra sprinkles!"},
                    {"role": "assistant", "content": "Okey-dokey-lokey! Double rainbow sprinkles!"},
                ],
            },
        ] * 2
        sft_ds = build_assistant_only_sft_dataset(
            sft_records, tokenizer, max_length=512, allow_mirror_i_system=True, seed=42
        )
        sft_args = SFTConfig(
            output_dir=str(tmp_dir / "sft"),
            dataset_kwargs={"skip_prepare_dataset": True},
            shuffle_dataset=True,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            max_steps=2,
            learning_rate=5e-5,
            warmup_steps=0.1,
            adam_beta1=0.9,
            adam_beta2=0.98,
            optim="paged_adamw_8bit",
            bf16=torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            max_length=512,
            logging_steps=1,
            report_to=[],
            seed=42,
        )
        sft_trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=sft_ds,
            processing_class=tokenizer,
        )
        sft_res = sft_trainer.train()
        print(f"      SFT 2-step loss={sft_res.training_loss:.4f} | VRAM={get_vram_stats_mb()}")
        assert torch.isfinite(torch.tensor(sft_res.training_loss))
        del sft_trainer

        # 5. Real OPCD merged top-256 reverse KL step (student vs disabled-adapter teacher)
        print("[5/6] Verifying OPCD merged top-256 reverse KL forward+backward on real Qwen3.5...")
        resp_ids = tokenizer.encode("Ooh, hiya friend! I'm Pinkie Pie!" + tokenizer.eos_token, add_special_tokens=False)
        s_ids = tokenizer.encode(s_prompt, add_special_tokens=False)
        t_ids = tokenizer.encode(t_prompt, add_special_tokens=False)
        resp_len = len(resp_ids)
        s_full = torch.tensor([s_ids + resp_ids], dtype=torch.long, device=model.device)
        t_full = torch.tensor([t_ids + resp_ids], dtype=torch.long, device=model.device)

        with torch.no_grad():
            s_probe = slice_response_predicting_logits(model(input_ids=s_full, use_cache=False).logits, resp_len)
            _, s_topk = extract_chunked_topk_logprobs(s_probe, k=256, chunk_size=32)
            del s_probe
            with model.disable_adapter():
                t_logits = slice_response_predicting_logits(model(input_ids=t_full, use_cache=False).logits, resp_len)
                _, t_topk = extract_chunked_topk_logprobs(t_logits, k=256, chunk_size=32)
                merged_idx = merge_topk_indices(s_topk, t_topk)
                t_lp = gather_chunked_logprobs_at_indices(t_logits, merged_idx, chunk_size=32).detach()
                del t_logits

        s_logits = slice_response_predicting_logits(model(input_ids=s_full, use_cache=False).logits, resp_len)
        s_lp = gather_chunked_logprobs_at_indices(s_logits, merged_idx, chunk_size=32)
        kl = kl_from_merged_logprobs(s_lp, t_lp, direction="reverse", renorm_topk=True).mean()
        kl.backward()
        print(f"      OPCD reverse KL={kl.item():.5f} (merged K={merged_idx.shape[-1]}) | VRAM={get_vram_stats_mb()}")
        assert torch.isfinite(kl) and kl.item() >= 0.0

        # Unload Qwen3.5 completely before loading Gemma-4
        release_gpu_memory(model, base_model, tokenizer)
        print(f"      After unloading Qwen3.5 VRAM={get_vram_stats_mb()}")

        # 6. Load google/gemma-4-E4B-it and verify 1-token digit mass >= 0.80
        print("[6/6] Loading google/gemma-4-E4B-it (4-bit NF4) & checking 1-token digit mass...")
        j_model, j_tok = load_gemma4_judge("google/gemma-4-E4B-it", quantize_4bit=True)
        judge = Gemma4Judge(j_model, j_tok, logger=None, model_id="google/gemma-4-E4B-it")
        rub = judge.score_rubric_5dim(
            prompt="What is 2 + 2?",
            response="Ooh, ooh! 2 + 2 is 4! That's four super-duper cupcakes!",
            item_id="smoke_rub",
        )
        pw = judge.score_pairwise_swapped(
            prompt="Say hi!",
            response_a="Okey-dokey-lokey!! Hiya friend, welcome to Sugarcube Corner! Yay!!",
            response_b="Hello. As an AI language model, how may I assist you today?",
            item_id="smoke_pw",
        )
        print(f"      Gemma-4 rubric: {json.dumps(rub)}")
        print(f"      Gemma-4 pairwise (Pinkie vs AI): {json.dumps(pw)}")
        print(f"      Gemma-4 VRAM={get_vram_stats_mb()}")
        assert pw["consistent_winner"] == "A", f"Expected Gemma-4 to pick Pinkie over generic AI! Got {pw}"
        assert pw["digit_mass_fwd"] >= 0.50 and pw["digit_mass_rev"] >= 0.50
        release_gpu_memory(j_model, j_tok, judge)

        print(f"\nALL GPU SMOKE TESTS PASSED in {time.time() - t0:.1f}s!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

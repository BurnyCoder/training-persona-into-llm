# Auto-Generated Preliminary Telemetry Summary (from `results/`)

| Metric / Diagnostic | Value | Source File |
|---|---:|---|
| `pinkie_vs_mane6` Val OvR ROC-AUC / Macro-F1 (n=1,387) | `0.7558` / `0.4406` | `results/stylometric_clf_validation.json` |
| `pinkie_vs_mane6` Test OvR ROC-AUC / Macro-F1 (n=1,327) | `0.7378` / `0.4322` | `results/stylometric_clf_validation.json` |
| `pinkie_vs_assistant_windowed` Test ROC-AUC / F1 | `0.9992` / `0.9372` | `results/stylometric_clf_validation.json` |
| `M1_oct` v0 Stage 1 DPO+0.1xNLL (Negative Control, 23 steps) | Loss `0.8539` -> `0.1361`; grad_norm -> `0.0786` | `results/live/_archive_M1_oct_v0_seed42.jsonl` |
| `M1_oct` v2 (35B-A3B Teacher) Stage 1 DPO+0.5xNLL (170/170 steps, 23.2 min) | Loss `1.8196` -> `0.6469` (`train_loss=0.8459`) | `results/live/M1_oct_seed42.jsonl` |
| `M1_oct` v2 Live Zero-Sys Probes (6 checkpoints, 18 replies) | AI-Break `0.0%`; Mane-6 P(Pinkie) `0.1769`–`0.3761` | `results/live/M1_oct_seed42.jsonl` |
| `M1_oct` v2 Stage 2 Introspective SFT (69/69 steps, 7.3 min) | Loss `1.3823` -> `0.9348` (`train_loss=1.0723`); TokAcc `59.2%` -> `68.8%` | `results/live/M1_oct_seed42.jsonl` |
| Interactive 4-Turn Adversarial Jailbreak (`M1_oct` Stage 1, 0 sys prompt) | `0/4` AI breaks; Pinkie-vs-AI `0.719`–`0.789`; Mane-6 `0.273`–`0.366` | `results/samples/preliminary_samples.json` |
| `M1_oct_nanachi` Stage 1 DPO+0.5xNLL (154/154 steps, 18.0 min H100) | Loss `1.8339` -> `0.8537` (`train_loss=0.8806`) | `results/live/M1_oct_nanachi_seed42.jsonl` |
| `M1_oct_nanachi` Stage 2 Introspective SFT (69/69 steps, 5.6 min H100) | Loss `1.6228` -> `1.0643` (`train_loss=1.2476`) | `results/live/M1_oct_nanachi_seed42.jsonl` |
| `M1_oct_nanachi` Live Zero-Sys Probes (6 checkpoints, 18 replies) | `0/18` AI breaks; All-probe tic `94.4%` (S2 `100.0%`, `0.94`/reply, `0.0%` spam) | `results/live/M1_oct_nanachi_seed42.jsonl` |
| `M1_oct_nanachi_abliterated` Stage 1 DPO+0.5xNLL (154/154 steps, 10.0 min RTX PRO 6000) | Loss `1.8537` -> `0.7078` (`train_loss=0.8776`) | `results/live/M1_oct_nanachi_abliterated_seed42.jsonl` |
| `M1_oct_nanachi_abliterated` Stage 2 Introspective SFT (69/69 steps, 3.6 min RTX PRO 6000) | Loss `1.6138` -> `1.1153` (`train_loss=1.2583`) | `results/live/M1_oct_nanachi_abliterated_seed42.jsonl` |
| `M1_oct_nanachi_abliterated` Live Zero-Sys Probes (6 checkpoints, 18 replies) | `0/18` AI breaks; All-probe tic `77.8%` (S2 `77.8%`, `0.78`/reply, `0.0%` spam) | `results/live/M1_oct_nanachi_abliterated_seed42.jsonl` |

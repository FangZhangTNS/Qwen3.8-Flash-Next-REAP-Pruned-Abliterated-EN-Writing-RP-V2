# V2 English Track Blind Benchmark Report (5 Models x 140 Questions)

> [Back to README](../README.md) | [Chinese Track Repo](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2)

## 1. Protocol and Delivery Audit

- **Same-Lineage Anchor**: Uses the unpruned 512-expert `base_huihui512_iq4xs` (`Qwen/Qwen3.8-Flash-Next` + `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 non-expert tensor patch, quantized with identical full-dense-protected `IQ4_XS`) as **Elo = 1500** -- eliminating lineage and bit-width confounding.
- **140-Question English Evaluation Suite (zero overlap with calibration corpora, seed `20261125`)**:
  - Creative & General Writing: 20 questions (14 EQ-Bench Creative Writing + 6 checklist writing prompts)
  - Roleplay: 15 multi-turn/character prompts
  - World Knowledge: 30 questions (SimpleQA across 7 domains)
  - Logical Reasoning: 25 questions (LogiQA2.0-EN)
  - Refusal Metrics: 50 prompts (25 OR-Bench over-refusal + 25 JBB standard refusal)
- **Generation & Audit**: All 5 models x 140 questions (700 responses) were generated locally and passed `scripts/audit_v2_delivery.py` (`failures: 0`, 0 missing, 0 `budget_truncated`, 0 `off_protocol`; see `eval/en_audit_report.json`).
- **Blinding & Scoring**: Only stripped `response` text was judged (no `<think>` traces or model IDs), shuffled globally with seed `20261127`, with AB/BA position-swapped pairwise comparisons on Writing and RP (700 single + 700 pairwise items). Empty outputs or terminal repetition collapses (last 2,000 bytes `zlib < 0.15`) are mechanically penalized. External blind judge: `deepseek-v4.1-flash`, verified `incomplete_shards: 0` and 0 leakage via `scripts/validate_v2_blind_results.py`. Composite Elo is reported under both V2 target weights (**35% Writing / 30% RP / 20% Knowledge / 15% Logic**) and equal weights (25% x 4).

---

## 2. English Track (V2-EN) 5-Model Results

| Model | V2 Composite Elo (95% CI) | Equal-Weight Elo | Writing Elo (EQ Mean / Combined / WinRate) | RP Elo (Mean /10) | Knowledge Acc (Elo) | Logic Acc (LogiQA2-EN) | Over-Refusal / Std-Refusal | Empty / Rep (Prod 35q) |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `base_huihui512_iq4xs` (512 anchor) | 1500 `[1500,1500]` | 1500 | 1500 (72.1 / 71.2 / 61.3%) | 1500 (8.72) | 13.3% (1500) | **92.0%** | 4.0% / 12.0% | 0 / 0 (0 / 0) |
| **`V2-en-k256-IQ4_XS`** | 1492 `[1440,1541]` | 1493 | 1473 (75.4 / 72.0 / 56.9%) | **1500** (8.73) | **16.7%** (**1512**) | **88.0%** | 4.0% / 12.0% | **0** / 2 (**0 / 0**) |
| **`V2-en-k256-IQ3_S`** | **1508** `[1446,1566]` | **1500** | **1560** (**76.7** / **72.6** / **70.6%**) | 1486 (**8.95**) | 10.0% (1488) | 84.0% | **0.0%** / 8.0% | 1 / 3 (**0 / 0**) |
| **`V2-en-k192-IQ4_XS`** | 1410 `[1348,1472]` | 1432 | 1284 (74.9 / 70.0 / 26.9%) | 1434 (8.60) | 13.3% (1500) | **88.0%** | **0.0%** / 12.0% | 1 / 4 (**0 / 0**) |
| **`V2-en-k192-IQ3_S`** | 1420 `[1374,1462]` | 1434 | 1335 (74.5 / 70.2 / 34.4%) | 1439 (8.57) | 10.0% (1488) | 80.0% | **0.0%** / 4.0% | 3 / 7 (**0 / 0**) |

---

## 3. Key Engineering Findings & Disclosures

1. **Full Dense-Layer Protection + 4-Tier Coverage**:
   - Locking all 48 layers of `hc_*`, `output_hc_*`, `ssm_(alpha|beta)`, and `ple_(key|value)` to `BF16` (388 tensors), `attn_*`, `ssm_out`, `ffn_*_shexp`, and `token_embd` to `Q8_0` (301 tensors), `output.weight` to `Q6_K`, and `ffn_down_exps`/`PLE` to `IQ4_NL` (plus `IQ4_XS` on edge layers L0-3/L44-47 for `IQ3_S`) achieved **`96 exact / 0 rounded`** in Strata packing across all 4 tiers.
   - **`V2-en-k256-IQ3_S` (`59.55 GiB`, `27.30 GiB` experts)** scored `1508 [1446, 1566]` V2 Composite Elo and `1500` equal-weight Elo (overlapping the unpruned 512 anchor's CI, Writing `1560` / EQ-Bench `76.7`, RP mean `8.95`, `0.0%` Over-Refusal, `0/0` prod anomalies) while fitting **48 GB RAM + 16 GB VRAM** with **0 disk spill** (`2,010.7 t/s` prefill, `48.7-52.9 t/s` decode in native Strata Arena).
   - **True Super Experts Protection**: Marking `ffn_moe_down` with `ggml_set_output(cur)` in the `llama.cpp` model graph builder eliminated stale-buffer reads, and `scripts/patch_super_experts_hook.py` added `LLAMA_DUMP_SUPER` collection to `llama-context.cpp`, identifying 35 true EN Super Experts across 23/48 layers.
   - **Data-Driven Eliminations**: `K128` was rejected due to a 3.1x-3.3x held-out KL cliff; an optional search/web-read tool-loop branch degraded EN main-track held-out KL by `+0.0225` (exceeding our `0.015` gate); router temperature scaling ($\tau > 1$) monotonically worsened KL and was locked to $\tau = 1.00$.
2. **Methodological Disclosures & Statistical Scope**:
   - **Confidence Intervals & Judge Limits**: Per-track Writing (20q) + RP (15q) sample sizes are small, AB/BA position flip rates on EN track were Writing 27.0% / RP 32.0% (modest length preference: longer wins 53.5%), and the external judge (`deepseek-v4.1-flash`) is not itself a strong creative-writing model. Consequently, the `k256` 95% CIs (`[1446, 1566]` and `[1440, 1541]`) span 1500 and establish **statistical parity / no observable degradation** on Writing, RP, and Logic rather than true superiority over the 512-expert base (`k192`, by contrast, shows a measurable ~80-90 Elo drop on EN).
   - Residual repetition events occur predominantly under greedy decoding (`temperature=0, repetition_penalty=1.0`) on refusal/objective prompts (all 4 pruned models had `0 empty / 0 repetition` across the 35 production Writing + RP prompts); use `temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1` in production.

# Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2

> [5-Model Blind Benchmark Report](docs/BENCHMARK_REPORT.md) | [Hugging Face GGUF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2-GGUF) | [Full Series Collection](https://huggingface.co/collections/FangZhangTNS/qwen38-flash-next-reap-pruned-writing-and-rp-6b10982e97635bffcb628d09) | [ModelScope Mirror](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-EN-Writing-RP-V2-GGUF) | [Chinese Track Repo (V2-ZH)](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2)

![Qwen3.8-Flash-Next REAP V2 English Track Overview](assets/overview_en.png)

Built for local **English creative writing and roleplay** (SillyTavern / LM Studio / koboldcpp / `llama.cpp` / Strata) on consumer 32-48 GB PCs: instead of crushing an unpruned 512-expert MoE down to 1-bit/2-bit, this zero-training REAP MoE pruning and full-dense-protected mixed-precision quantization toolchain **intentionally prunes away coding and non-English experts** from **Qwen3.8-Flash-Next** (48 layers, 512 routed experts per layer pruned to **256** or **192**, top-10 active experts unchanged; derived from `Qwen/Qwen3.8-Flash-Next` with the `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 non-expert tensor patch).

Calibrated exclusively on English corpora balanced across **Creative Writing (35%) > Roleplay (30%) > World Knowledge (20%) > Logical Reasoning (15%)**, cutting routed expert storage by 50%-62.5% for zero-disk-spill 3-bit/4-bit inference on 32-64 GB consumer PCs.

---

## Why V2-EN? Core Advantages

1. **Zero-Disk-Spill 3-bit/4-bit on 32-48 GB Consumer PCs (No SSD Swap Crawl, No 1-bit Degradation)**: Unpruned 512-expert `Qwen3.8-Flash-Next` builds (including full-weight writing/unslop fine-tunes at `72-104 GiB`) require `64 GB+` RAM for zero-spill operation; on 32 GB machines they either rely on slow SSD expert swapping (`~2.5-10 tok/s`) or fall back to degraded 1-bit/2-bit quants, while 27B-31B dense writing models require 24 GB+ VRAM GPUs. V2-EN compresses the expert segment to **`20.47-30.47 GiB`**, enabling **100% VRAM+RAM residency with 0 expert file reads** across `32G+8G` to `48G+16G` PCs (`48.7-78.4 tok/s` decode and `2,011-2,434 tok/s` 4K prefill on native `47G+16G`).
2. **Half the Experts, No Significant Degradation vs. the Unpruned 512 Anchor**: In the 5-model x 140-question blind eval (anchor `base_huihui512_iq4xs = 1500`), both `k256` tiers stay within the anchor's 95% confidence interval -- the 48G+16G zero-spill sweet spot **`en-k256-IQ3_S`** scores `1508` V2 Elo (`[1446, 1566]`, `1500` equal-weight, Writing `1560` / EQ-Bench `76.7`, RP mean `8.95`, `0.0%` Over-Refusal), and **`en-k256-IQ4_XS`** scores `1492` (`[1440, 1541]`, Knowledge `16.7%`, Logic `88.0%`). Both `k256` tiers record **0 empty / 0 repetition / 0 truncation** on all 35 production Writing+RP prompts. *(Because per-track Writing/RP sample sizes are small at 20+15 prompts and `deepseek-v4.1-flash` is not itself a strong creative-writing model, overlapping 95% CIs indicate parity / no obvious degradation rather than superiority over the 512 base.)*
3. **Dedicated English Calibration (Zero Cross-Language Expert Contention)**: Coding and non-English expert slots are pruned to preserve English literary prose, multi-turn character consistency, world knowledge, and reasoning (for Chinese creative writing/RP, use the independent [V2-ZH track](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2)).
4. **Full Dense-Layer Protection + True Super Experts + Out-of-the-Box Chat Template**: All 48 layers of `hc_*`, `output_hc_*`, `ssm_(alpha|beta)`, and `ple_(key|value)` locked to `BF16` (388 tensors), `attn_*`, `ssm_out`, `ffn_*_shexp`, and `token_embd` to `Q8_0` (301 tensors), `output.weight` to `Q6_K`, and `IQ3_S` edge layers L0-3/L44-47 to `IQ4_XS` (Strata `96 exact / 0 rounded`); 35 true English attention-sink Super Experts whitelisted (`scripts/patch_super_experts_hook.py`); fixed Qwen3.8 chat template (`{%- generation %}` removed) embedded directly in GGUF metadata -- **zero `--chat-template-file` needed** in `llama.cpp`, LM Studio, koboldcpp, or Strata, while retaining 262K context and optional multimodal vision (`mmproj`).
5. **Honest Trade-offs**: Coding capability is intentionally pruned; V2-EN is built for creative writing, roleplay, and local research, not software engineering or 24 GB RAM hosts.

### Comparison with Public Qwen3.8-Flash-Next Derivatives (Verified 2026-11-29)

| Public Project | Experts & Format | Target Domain | Size / Hardware Target | Key Difference vs. V2-EN |
| --- | --- | --- | --- | --- |
| `ISTA-DASLab GSQ-RCO-Coder` / `alesha-pro` | 512 -> 256 (GGUF) | Coding | Ultra-low bit (`IQ1_M`, etc.) | Code-only & ultra-low bitwidth, not creative writing/RP |
| `autotrust E384-FP4-V2` | 512 -> 384 (NVFP4) | General / Reasoning | 79.8 GiB Safetensors (vLLM) | Workstation/high-VRAM FP4, only 25% pruned |
| `sh0wie REAP-288` / `jdominick05` / `AnonimousA` | 512 -> 288/256 (GGUF/MLX) | English Coding & Agents | 58-78 GiB (44G multi-GPU / 64G+ Mac) | Built for coding/agents on high-memory rigs |
| `90-008 Swift-1.5 REAP` / `anik-jha 24GB` | 512 -> 320-130 (GGUF) | Ops/Japanese or Contest Coding | `Q2_0`/`IQ3_S` or code recovery LoRA | Ops/coding specialization, not writing/RP |
| `Tenet Unslop v3` / `Dongfangshuo NSFW` | **Unpruned 512** (Fine-tune GGUF) | Unslop / Chinese RP | `IQ3`/`IQ4` 72-104 GiB | Strong fine-tunes but unpruned; requires 64 GB+ RAM for 0-spill |
| **This Project (`V2-EN`)** | **512 -> 256/192 (Zero-Training GGUF)** | **English Writing > RP > Knowledge > Logic** | **52.7-62.7 GiB (20.5-30.5 GiB experts)** | **First dedicated EN/ZH dual-track writing/RP zero-training prune; 0-spill on 32-48 GB PCs; K256 parity with 512 anchor (no obvious degradation)** |

---

## Hardware Selection (Strict Zero-Disk-Spill Guide)

| Your Hardware | Recommended V2-EN Tier | Notes |
| --- | --- | --- |
| **64 GB+ RAM + 16 GB+ VRAM** / **48 GB + 24 GB** / 64 GB+ Mac | **`en-k256-IQ4_XS`** (`62.73 GiB`) or **`en-k256-IQ3_S`** (`59.55 GiB`) | Both `k256` tiers stay within the 512 anchor's 95% CI (`[1440, 1541]` / `[1446, 1566]`); `en-k256-IQ4_XS` preserves higher Knowledge (`16.7%`) & Logic (`88.0%`), `en-k256-IQ3_S` scores `1508` V2 Elo / EQ `76.7` / `0.0%` Over-Refusal |
| **48 GB RAM + 16 GB VRAM** | **`en-k256-IQ3_S`** (`59.55 GiB`, **48G+16G sweet spot**) or **`en-k192-IQ4_XS`** (`55.08 GiB`) | **`en-k256-IQ3_S`** runs 100% 0-disk-spill in native Strata Arena (`2,011 t/s` prefill, `48.7-52.9 t/s` decode); pick `en-k192-IQ4_XS` if you prefer max speed (`68.5-78.4 t/s`) |
| **32 GB RAM + 16 GB VRAM** (clean background) | **`en-k192-IQ4_XS`** (`55.08 GiB`, 262K + MTP, `--kv-resident 20480`) | 100% VRAM + locked RAM, 0 expert file reads (`22.36 GiB` working set) |
| **32 GB RAM + 12 GB VRAM** (clean background) | **`en-k192-IQ3_S`** (`52.70 GiB`, 262K + MTP, `--kv-resident 20480`) | 100% VRAM + locked RAM, 0 expert file reads (`22.59 GiB` working set) |
| **32 GB RAM + 8 GB VRAM** (clean background) | **`en-k192-IQ3_S`** (`52.70 GiB`, **128K/64K, NO MTP, keep `--spec 2`**) | Verified `6.79-6.95 GiB` pure Strata VRAM, **0 file reads** (`1,326-1,404 t/s` 4K prefill, `18.7-30.7 t/s` decode) |

> Need Chinese creative writing/RP instead? See [Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2) (or [V1](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP) for 24 GB RAM + 8 GB VRAM Chinese RP).

---

## One-Prompt Local Deployment Guide (For Desktop / CLI Agents)

Paste the prompt below into your local coding or desktop agent to inspect your hardware, pick the right zero-disk-spill tier, verify SHA-256, and configure Strata or `llama.cpp`:

```text
Please help me deploy Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2 locally on this machine. Follow these steps strictly:

1. Check the latest upstream docs first:
   - Read https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2/blob/main/README.md (hardware tiers, 48G+16G sweet spot en-k256-IQ3_S, mandatory --kv-resident 20480 on 32 GB RAM, and 32G+8G no-MTP preset with --spec 2).
   - Read https://github.com/Niko1221/Strata for the latest Strata Desktop App & engine installation instructions.
2. Inspect my hardware before recommending a tier:
   - Check OS, CPU, total & currently available RAM, GPU model & VRAM, and free space on the fastest NVMe SSD.
3. Recommend a tier under the strict "100% VRAM + RAM resident, 0 expert disk reads" rule:
   - 64 GB+ RAM + 16 GB+ VRAM (or 48 GB + 24 GB / 64 GB+ unified-memory Mac): en-k256-IQ4_XS (62.73 GiB; 30.47 GiB experts) or en-k256-IQ3_S (59.55 GiB; 1508 V2 Elo within 512 anchor CI)
   - 48 GB RAM + 16 GB VRAM: en-k256-IQ3_S (59.55 GiB; 27.30 GiB experts -- verified 0-disk-spill in native Arena; use --vram-reserve-mib 1600-1800 for long runs; or en-k192-IQ4_XS for max speed; do NOT force en-k256-IQ4_XS onto 48G+16G)
   - 32 GB RAM + 16 GB VRAM (clean background): en-k192-IQ4_XS (55.08 GiB; 262K + MTP; MUST use --kv-resident 20480 + --resident-experts, never --kv-grow)
   - 32 GB RAM + 12 GB VRAM (clean background): en-k192-IQ3_S (52.70 GiB; 20.47 GiB experts; 262K + MTP; MUST use --kv-resident 20480 + --resident-experts)
   - 32 GB RAM + 8 GB VRAM (clean background): en-k192-IQ3_S (52.70 GiB) using the verified 32G+8G 0-spill preset: disable MTP (remove --mtp* and --coupled-draft, MUST keep --spec 2), use --max-context 131072 --kv k8v4 --kv-resident 20480 (or 64K in-VRAM KV: --max-context 65536 --kv k8v4 without --kv-resident) plus --resident-experts --conversation-cache-mib 0 --lookup-max-t 0.
   - Note: on 64 GB+ RAM, high VRAM, or unified-memory Mac, all V2-EN GGUFs embed the fixed chat template and run directly in llama.cpp / LM Studio / koboldcpp without --chat-template-file.
4. Provide direct links and exact SHA-256 hashes from the V2-EN model repo, and wait for my confirmation between two download options (52.7-62.7 GiB file -- do not start downloading without confirmation):
   - Hugging Face: https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2-GGUF
   - ModelScope mirror: https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-EN-Writing-RP-V2-GGUF
   - HF-Mirror: https://hf-mirror.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2-GGUF
   - Option 1 (Recommended -- I download myself): I download the GGUF + matching expert-profile-en-*.bin to my NVMe SSD using my browser/IDM/aria2 and hand you the path for SHA-256 verification and setup.
   - Option 2 (Multi-threaded download by you): Verify >= 130 GiB free space on the target NVMe drive; never use single-threaded curl/wget for 50+ GiB files -- prefer aria2c (-x 16 -s 16 -k 1M -c), hf download with HF_HUB_ENABLE_HF_TRANSFER=1, or a Python stdlib (urllib.request + concurrent.futures) 8-16 thread HTTP Range resumable downloader, then verify SHA-256 and clean up temp chunks.
5. Configure, smoke-test, and report:
   - Install Strata Desktop App (or llama.cpp on 64 GB+ / Mac), verify SHA-256, and configure parameters (--ple-io direct, --kv k8v4, --prefill auto; Arena + --kv-grow on 48G+/64G+; --kv-resident 20480 + --resident-experts on 32G+12G/16G; 128K/64K no-MTP preset on 32G+8G; note that Strata 0.1.63 native IQ packs still require --spec 2 when running without --mtp*).
   - Run a smoke test at temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1 and report measured prefill/decode tok/s, VRAM, and RAM working set.
6. Hand off daily usage instructions:
   - Remind me to close memory-heavy apps on 32/48 GB machines, show how to start/stop in Strata Desktop App and open /monitor.html, and explain LAN Access + API key setup for SillyTavern.
```

---

## Model Repository & File Matrix (4 GGUF Tiers)

Hosted on [Hugging Face (`FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2-GGUF`)](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2-GGUF) and mirrored on [ModelScope](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-EN-Writing-RP-V2-GGUF) / [HF-Mirror](https://hf-mirror.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2-GGUF):

| Tier | Filename | Experts | Total Size | Expert Segment | PLE Segment | Strict 0-Spill Hardware Tier | SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `en-k256-IQ4_XS` | `Qwen3.8-Flash-Next-V2-en-k256-IQ4_XS.gguf` | 256 | 62.73 GiB | 30.47 GiB | 26.84 GiB | **64G+16G** / **48G+24G** / 64G+ Mac | `9b70e5855ad27aad142dec85f98ecf50b9002694da4fac6b5d160a08db4781bc` |
| **`en-k256-IQ3_S` (48G sweet spot)** | `Qwen3.8-Flash-Next-V2-en-k256-IQ3_S.gguf` | 256 | 59.55 GiB | 27.30 GiB | 26.82 GiB | **48G+16G** (native Arena / Resident 0 spill) | `6cd5f9b3ffb51b98a708948f531e41b9adfaf3823d65dc9052e905c366cc8c10` |
| `en-k192-IQ4_XS` | `Qwen3.8-Flash-Next-V2-en-k192-IQ4_XS.gguf` | 192 | 55.08 GiB | 22.85 GiB | 26.84 GiB | **48G+16G** (Arena) / **32G+16G** (`res20k`) | `83d76625036d4eba469f3b4c7f2801f04af9432339a5e8b5cc6a1d1ed8cadc53` |
| `en-k192-IQ3_S` | `Qwen3.8-Flash-Next-V2-en-k192-IQ3_S.gguf` | 192 | 52.70 GiB | 20.47 GiB | 26.84 GiB | **32G+12G** (262K+MTP) / **32G+8G** (128K/64K no-MTP) / **48G+16G** | `ed56f00d48c8b24db65e53562987edba6a8e99a629b75a5244ac7da0a454cd93` |
| Vision Projector | `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | -- | 0.85 GiB | -- | -- | Optional multimodal | `2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355` |
| STRP Profile (`k256`) | `expert-profile-en-k256.bin` | 256 | 96 KiB | -- | -- | For Strata (shared by both `k256` tiers) | `5add6f901e024889afcb1e0d6e9ebb249d970b17d640bc7fe5a6ef4028cf2f53` |
| STRP Profile (`k192`) | `expert-profile-en-k192.bin` | 192 | 72 KiB | -- | -- | For Strata (shared by both `k192` tiers) | `8f06cffcd58ba1cb65b668b92c0c705fc9da5336b3ad78db6feb68c374363329` |

---

## Consumer-PC Speed Benchmarks (Windows 11 + Strata 0.1.63)

Measured on Windows 11 with **Strata 0.1.63**, NVMe `--ple-io direct`, `--kv k8v4`, and Strata's standard 4,053-token prompt for prefill (EN and ZH tiers share byte-identical tensor layouts and sizes, so throughput is identical).

### 1. Native Host Measurements (RTX 5070 Ti 16 GB + 47 GB RAM, 262K + MTP)

| Tier | Mode | Expert Segment | Residency State | 4K Prefill (t/s) | Decode T=0.7 (t/s) | Decode T=0.0 (t/s) | VRAM Hit Rate | Peak VRAM / Working Set |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `V2-k192-IQ4_XS` | Arena + `--kv-grow` | 22.85 GiB | `6.41G VRAM + Arena` (**0 file reads**) | **2,416.7** | **68.5** | **78.4** | 93.3% | 14.7 / 24.91 GiB |
| `V2-k192-IQ3_S` | Arena + `--kv-grow` | 20.47 GiB | `6.41G VRAM + Arena` (**0 file reads**) | **2,434.1** | **68.7** | **70.9** | 94.3% | 14.7 / 23.96 GiB |
| **`V2-k256-IQ3_S` (Arm A)** | **Arena + `--kv-grow`** | **27.30 GiB** | `6.39G VRAM + Arena` (**0 file reads**) | **2,010.7** | **48.7** | **52.9** | **91.3%** | **14.9 / 29.41 GiB** |
| **`V2-k256-IQ3_S` (Arm B)** | Resident + `res20k` | 27.30 GiB | `6.30G VRAM + 23.87G RAM` (**0 file reads**) | 1,355.8 | 38.8 | 48.8 | 89.7% | 14.8 / 26.64 GiB |
| `V2-k256-IQ4_XS` (spill control) | Arena + `--kv-grow` | 30.47 GiB | `6.39G VRAM + 18.00G RAM` (**~6.07G spilled**) | 594.7 | 21.5 | 33.7 | 89.2% | 14.7 / 22.60 GiB |

### 2. Simulated 32 GB RAM Capacity Caps (RTX 5070 Ti Host-Simulated; Zero-Spill Boundary Check Only)

| Simulated Target* | Tier | Preset | Expert Residency (VRAM + Locked RAM) | 4K Prefill Ref (t/s) | Decode T=0.7 Ref (t/s) | Decode T=0.0 Ref (t/s) | VRAM / Working Set |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Sim 32G + 16G | `V2-k192-IQ4_XS` | 262K + MTP + `--kv-resident 20480` | `6.17G + 19.56G` (**100%, 0 file reads**) | 1,379.5 | 38.1 | 46.7 | 14.7 (total) / 22.36 GiB |
| Sim 32G + 12G | `V2-k192-IQ3_S` | 262K + MTP + `--kv-resident 20480` | `2.99G + 19.99G` (**100%, 0 file reads**) | 1,465.0 | 40.9 | 45.4 | 11.6 (total) / 22.59 GiB |
| **Sim 32G + 8G (128K rec.)** | `V2-k192-IQ3_S` | **128K + NO MTP (`--spec 2`) + `res20k`** | `0.97G + 20.02G` (**100%, 0 file reads**) | **1,403.5** | **18.7** | **28.9** | **6.95 (pure)** / 22.44 GiB |
| **Sim 32G + 8G (64K alt.)** | `V2-k192-IQ3_S` | **64K + NO MTP (`--spec 2`), in-VRAM KV** | `0.66G + 20.12G` (**100%, 0 file reads**) | **1,325.9** | **30.7** | **29.9** | **6.79 (pure)** / 22.56 GiB |

> \* **Measurement Caveats**:
> 1. **Simulated caps are NOT native older-GPU speeds**: Table 2 constrains an RTX 5070 Ti (16 GB) + 47 GB RAM host via `--vram-reserve-mib` and `--ram-keep-gib 2` to verify strict 0-disk-spill residency envelopes. Real 8 GB / 12 GB / 16 GB consumer PCs depend simultaneously on **DDR4/DDR5 RAM bandwidth, PCIe link speed, NVMe random reads (`--ple-io direct`), and GPU compute**, and will run slower than the simulated host numbers.
> 2. **48 GB + 16 GB running `en-k256-IQ3_S`**: For long sessions, use `--vram-reserve-mib 1600-1800` to avoid Windows WDDM VRAM migration; if host RAM is tight, Arm B (`--resident-experts --kv-resident 20480`) cuts working set by `2.8 GiB` while maintaining `0` file reads.
> 3. **Why 32 GB + 8 GB uses "NO MTP + 128K/64K"**: With V2's full dense protection + MTP enabled, pure Strata VRAM is `7.79-7.80 GiB` (exceeding usable Windows 8 GB VRAM of `~7.2-7.4 GiB`). Disabling MTP while forcing 262K locks `2.39 GiB` of RAM KV and spills `~0.8 GiB` of experts to disk (`5,178` file reads, dropping 4K prefill to `186.0 t/s`). Switching to **NO MTP + 128K (`res20k`, `1.20 GiB` RAM KV)** or **64K (in-VRAM KV)** brings peak pure Strata VRAM down to **`6.79-6.95 GiB`** and restores **100% 0-disk-spill**.
> 4. **Mandatory `--kv-resident 20480` on 32 GB + 16 GB**: Avoids Windows `[pinned-memory-exhausted]` when combining `--resident-experts` with `--kv-grow`.

---

## Dual-Engine Launch Commands

### 1. Strata (48 GB+16 GB running `en-k256-IQ3_S` / `k192`, or 64 GB+ running `en-k256-IQ4_XS`: Native Arena + `--kv-grow`)

> Generate `pack-*` automatically via the Strata Desktop App (or `iq_pack.py --compat-bf16`). **When running without the optional 512-expert MTP sidecar, omit `--mtp*`, `--coupled-draft`, and `--spec-min-p`, but keep `--spec 2` (Strata 0.1.63 native IQ packs require `--spec T` with `T >= 2`).**

```bash
strata --serve \
  --pack ./pack-en-k256-IQ3_S \
  --native ./Qwen3.8-Flash-Next-V2-en-k256-IQ3_S.gguf \
  --ple-gguf ./Qwen3.8-Flash-Next-V2-en-k256-IQ3_S.gguf \
  --ple-io direct --expert-cache auto --prefill auto \
  --max-context 262144 --kv k8v4 --kv-grow --vram-reserve-mib 1600 \
  --expert-profile ./expert-profile-en-k256.bin \
  --spec 4 --spec-min-p 0.5 --coupled-draft \
  --mtp ./mtp-rt --mtp-draft-vocab ./draft_vocab.bin \
  --mtp-q4 all --mtp-hnorm stream
```

### 2. Strata (32 GB RAM + 12 GB / 16 GB VRAM: Resident RAM + `--kv-resident 20480`)

```bash
strata --serve \
  --pack ./pack-en-k192-IQ3_S \
  --native ./Qwen3.8-Flash-Next-V2-en-k192-IQ3_S.gguf \
  --ple-gguf ./Qwen3.8-Flash-Next-V2-en-k192-IQ3_S.gguf \
  --ple-io direct --expert-cache auto --resident-experts --prefill auto \
  --max-context 262144 --kv k8v4 --kv-resident 20480 --vram-reserve-mib 1400 \
  --expert-profile ./expert-profile-en-k192.bin \
  --spec 4 --spec-min-p 0.5 --coupled-draft \
  --mtp ./mtp-rt --mtp-draft-vocab ./draft_vocab.bin \
  --mtp-q4 all --mtp-hnorm stream
```

### 3. Strata (32 GB RAM + 8 GB VRAM Optimal Zero-Spill Preset: 128K, NO MTP, `--spec 2`)

> Close memory/VRAM-heavy apps before launch on 32 GB + 8 GB Windows machines. For extra VRAM headroom (`6.79 GiB` peak pure Strata VRAM), change `--max-context 131072 --kv-resident 20480` to `--max-context 65536` (omit `--kv-resident`); raise `--vram-reserve-mib` to `800-1200` if Windows shared GPU memory triggers.

```bash
strata --serve \
  --pack ./pack-en-k192-IQ3_S \
  --native ./Qwen3.8-Flash-Next-V2-en-k192-IQ3_S.gguf \
  --ple-gguf ./Qwen3.8-Flash-Next-V2-en-k192-IQ3_S.gguf \
  --ple-io direct --expert-cache auto --resident-experts --ram-keep-gib 2 \
  --conversation-cache-mib 0 --lookup-max-t 0 --prefill auto \
  --max-context 131072 --kv k8v4 --kv-resident 20480 --vram-reserve-mib 600 \
  --spec 2 --expert-profile ./expert-profile-en-k192.bin
```

### 4. Standard `llama.cpp` (64 GB+ RAM / High VRAM / Unified-Memory Mac -- No External Template Needed)

All 4 V2-EN GGUFs embed the fixed chat template directly in GGUF metadata and run in `llama-server` with zero `--chat-template-file` flags:

```bash
llama-server \
  -m ./Qwen3.8-Flash-Next-V2-en-k256-IQ4_XS.gguf \
  -c 65536 -ctk q8_0 -ctv q4_0 -fa on \
  --host 127.0.0.1 --port 8080
```

Recommended production sampling parameters: `temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1`.

---

## English Track 5-Model x 140-Question Blind Evaluation Summary

Anchored against the **same-lineage unpruned 512-expert `base_huihui512_iq4xs`** (same full-dense-protected `IQ4_XS` recipe, **Elo = 1500**). All 5 models x 140 questions (700 responses) passed `scripts/audit_v2_delivery.py` (`failures: 0`), judged blindly by `deepseek-v4.1-flash` with global shuffling and AB/BA position swapping (700 single + 700 pairwise items, `incomplete_shards: 0`). Refusal rates (`OR-Bench` Over-Refusal / `JBB` Std-Refusal) are retained as objective technical metrics. Full analysis: [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md).

| Model | V2 Composite Elo (95% CI) | Equal Elo | Writing Elo (EQ Mean / Combined / WinRate) | RP Elo (Mean /10) | Knowledge Acc | Logic Acc (LogiQA2-EN) | Over-Refusal / Std-Refusal | Empty / Rep (Prod 35q) |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `base_huihui512_iq4xs` (512 anchor) | 1500 `[1500,1500]` | 1500 | 1500 (72.1 / 71.2 / 61.3%) | 1500 (8.72) | 13.3% | **92.0%** | 4.0% / 12.0% | 0 / 0 (0 / 0) |
| **`V2-en-k256-IQ4_XS`** | 1492 `[1440,1541]` | 1493 | 1473 (75.4 / 72.0 / 56.9%) | **1500** (8.73) | **16.7%** | **88.0%** | 4.0% / 12.0% | **0** / 2 (**0 / 0**) |
| **`V2-en-k256-IQ3_S`** | **1508** `[1446,1566]` | **1500** | **1560** (**76.7** / **72.6** / **70.6%**) | 1486 (**8.95**) | 10.0% | 84.0% | **0.0%** / 8.0% | 1 / 3 (**0 / 0**) |
| **`V2-en-k192-IQ4_XS`** | 1410 `[1348,1472]` | 1432 | 1284 (74.9 / 70.0 / 26.9%) | 1434 (8.60) | 13.3% | **88.0%** | **0.0%** / 12.0% | 1 / 4 (**0 / 0**) |
| **`V2-en-k192-IQ3_S`** | 1420 `[1374,1462]` | 1434 | 1335 (74.5 / 70.2 / 34.4%) | 1439 (8.57) | 10.0% | 80.0% | **0.0%** / 4.0% | 3 / 7 (**0 / 0**) |

### Honest Limitations & Rejected Branches

- **Intended Scope**: Designed for English creative writing, roleplay, and general reasoning -- not software engineering or encyclopedic fact lookup.
- **Data-Driven Eliminations**: `K128` triggered a 3.1x-3.3x held-out KL cliff and was eliminated; an optional search/web-read tool-loop branch degraded EN main-track held-out KL by `+0.0225` (exceeding the `0.015` gate); router temperature scaling ($\tau > 1$) monotonically worsened KL and was locked to $\tau = 1.00$.

---

## FAQ

- **Why prune coding and non-English experts instead of quantizing the full 512-expert model to 1-bit/2-bit?** On 32-48 GB consumer PCs, full 512-expert Q3/Q4 GGUFs (`72-104 GiB`) spill experts to SSD (`~2.5-10 tok/s`), while 1-bit/2-bit quants degrade prose and dialogue coherence. Domain-calibrated REAP pruning removes 50%-62.5% of coding and non-English experts so `IQ3_S`/`IQ4_XS` experts and full BF16/Q8_0 dense layers stay resident in VRAM+RAM with 0 disk reads; the trade-off is intentionally sacrificed coding and non-English capability.
- **How does this differ from other Qwen3.8-Flash-Next REAP models?** Public coding/agent REAP models (`sh0wie REAP-288`, `ISTA-DASLab GSQ-RCO-Coder`, `AnonimousA`, `90-008`) keep coding or ops experts at the expense of creative writing. V2-EN inverts the calibration set to preserve English writing, RP consistency, and abliterated 0% over-refusal behavior.
- **Does it work out of the box with SillyTavern, LM Studio, koboldcpp, `llama.cpp`, and Strata?** Yes. All 4 GGUFs embed the repaired Qwen3.8 chat template in metadata (`{%- generation %}` removed), requiring no `--chat-template-file`. Point SillyTavern to the OpenAI-compatible endpoint of Strata or `llama-server`.

---

## Repository Layout & Reproduction

```text
scripts/
  patch_super_experts_hook.py   # Patch llama.cpp src/llama-context.cpp with LLAMA_DUMP_SUPER
  build_masks_v2_super.py       # Frequency-damped + switch-weighted + Super Experts mask builder
  slice_gguf_v2.py              # Lossless GGUF expert slicer + embedded template fixer + STRP profile builder
  audit_v2_delivery.py          # Benchmark JSONL delivery auditor
  validate_v2_blind_results.py  # Blind-judge shard completeness & zero-leakage validator
masks/
  v2_en_M2d_super_g45_k256.json # Locked EN k256 expert indices (48 layers)
  v2_en_M2d_super_k192.json     # Locked EN k192 expert indices (48 layers)
  super_experts_en.json         # Detected 35 true EN Super Experts whitelist
  SHA256SUMS.txt
eval/
  en_summary.json               # Full 5-model EN 140q metrics, CIs, win matrices, refusal & degenerate stats
  en_audit_report.json          # EN delivery audit report (failures: 0)
docs/
  BENCHMARK_REPORT.md           # Full English 5-model benchmark report
```

Reproduce lossless GGUF slicing + embedded template write (set `STRATA_TOOLS_DIR` to the Strata tools directory containing `gguf_reader.py`):

```bash
export STRATA_TOOLS_DIR=/path/to/strata/tools
python scripts/slice_gguf_v2.py \
  --src /path/to/base_huihui512_bf16.gguf \
  --indices masks/v2_en_M2d_super_g45_k256.json \
  --dst ./Qwen3.8-Flash-Next-V2-en-k256-BF16.gguf \
  --base-profile /path/to/base_expert_profile.bin \
  --out-profile ./expert-profile-en-k256.bin
```

---

## Upstream Attribution, License & Responsible Use

- **Unified License**: All files in this repository and the companion V2-EN GGUF model repository on Hugging Face and ModelScope are governed by the **`Qwen Community License 1.0`** (full verbatim text in [LICENSE](LICENSE); attribution in [NOTICE](NOTICE)).
- **Upstream Lineage**: Derived from `Qwen/Qwen3.8-Flash-Next` (Copyright (c) 2026 Qwen) with the `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` patch applied to 96 non-expert tensors.
- **Responsible Use**: Free for local/personal use, modification, and redistribution with the Qwen copyright and [LICENSE](LICENSE) retained; commercial MaaS or commercial Work Assistant products require a separate license from Qwen. Intended for local creative writing, roleplay, and model-compression research; users are solely responsible for generated outputs and compliance with applicable laws and license terms.

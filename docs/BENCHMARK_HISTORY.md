# 1M SVD-INT8 & FlashKV Benchmark History / 历史基准与实验归档

> For current usage, quick start, and CLI options, see [`../README.md`](../README.md) ([简体中文](../README_zh.md)).  
> For the chronological engineering log, see [`../DevHistory.md`](../DevHistory.md). For mathematical details of joint 2-head SVD-INT8 compression and causal sealing, see [`SVD_INT8_1M.md`](SVD_INT8_1M.md).

This document archives historical benchmark tables, phase-by-phase measurements, multi-GPU comparisons, negative variant records, and links to raw validation artifacts previously kept in the root `README.md`.

---

## 1. v0.2 — RX 9070 XT 16 GB Same-Host Matrix (`--idx-int8` & `--kv-ssd` DIRECT, 2026-12-15)

**Testbed:** AMD Radeon RX 9070 XT (16 GB VRAM, `gfx1201`), Core Ultra 7 270K Plus, 48 GB RAM, Windows 11, ROCm 10.2.0a20260930.  
**Workload:** `Qwen3.8-Flash-Next GSQ-RCO Q2_0`, 4,096-token SVD segments (`r=143`, 16% budget, balanced factors, YaRN 4×), explicit `SEAL` before question ingestion, 20 GiB RAM expert budget, 512 MiB VRAM reserve.

| Context | KV Placement | Prefill (s, FP32 → INT8) | FP32 Indexer Decode (tok/s) | INT8 Indexer Decode (tok/s) | Decode Speedup | GPU Expert Cache (GiB, FP32 → INT8) | 8-Needle NIAH |
|---|---|---:|---:|---:|---:|---:|---:|
| 256K | Full-VRAM | 397.34 → 394.03 | 42.60 | 43.96 | +3.21% | 9.13 → 9.39 | 8/8 |
| 256K | NVMe SSD (`--kv-ssd` DIRECT) | 399.02 → 395.42 | 34.28 | 35.16 | +2.56% | 9.74 → 10.00 | 8/8 |
| 1M | Full-VRAM | 1972.19 → 1933.89 | 28.70 | **31.99** | +11.47% | 4.75 → 5.79 | 8/8 |
| 1M | NVMe SSD (`--kv-ssd` DIRECT) | 1985.45 → 1960.32 | 24.93 | **28.56** | +14.53% | 7.72 → 8.76 | 8/8 |

- All eight runs scored **8/8** on exact 8-needle retrieval and produced identical 120 generated token IDs within each context tier.
- `--idx-int8` compresses each completed QSA index block from 512 bytes (FP32) to 132 bytes (128 INT8 values + 1 FP32 scale), shrinking the 12-layer 1M indexer from `1.50 GiB` to `0.387 GiB` (net ~`1.04 GiB` VRAM saved after shared staging workspace).
- Near-capacity audit (`STRATA_IDX8_CHECK=1`, 16 queries × 12 layers excluding 3 mandatory tail cells) measured Top-512 block overlap at **99.17%** (`97,487 / 98,304`) for 256K and **99.06%** (`97,380 / 98,304`) for 1M.
- **Artifacts & Reproduction:**
  - [SVD-FlashKV & INT8 Indexer Guide](../experiments/svd-nvme/README.md)
  - [INT8 Indexer Receipts (`idx-results.json`)](../experiments/svd-nvme/idx-results.json)
  - [DIRECT Transport & Prefetch Controls (`night-results.json`)](../experiments/svd-nvme/night-results.json)
  - [Earlier Physical RX 9070 XT FlashKV Baseline (`hip-results.json`)](../experiments/svd-nvme/hip-results.json)

---

## 2. v0.1 — Matrix-Core 4K Optimization & Segment Variant Ablation (2026-12-05)

Persistent BLAS/SOLVER handles, shared workspaces, batched 12-layer CUDA Gram sealing, WMMA / Tensor Core latent attention kernels, and near-null eigenvalue floor stabilization (`svd-fast` campaign).

| Host / KV Mode | 1M 8-Needle NIAH | Prefill (min) | Decode (tok/s) | Peak Sampled System RAM (GiB) |
|---|---:|---:|---:|---:|
| RTX 5090 (32 GB) / SVD-INT8 4K segments | 8/8 | 13.30 | 27.43 | 35.11 |
| RTX 5090 (32 GB) / Upstream INT8 KV | 8/8 | 13.30 | 21.65 | 41.92 |
| RX 9070 XT (16 GB) / SVD-INT8 4K segments | 8/8 | 33.76 | 18.64 | 37.44 |

- **CUDA Short-Context Dense QA (`svd-fast`):** 4,096 document tokens scored 9/10; 32,768 document tokens scored 8/10.
- **Negative Ablation — Larger Compression Segments (8K / 16K):** Keeping 4,096-token prefill chunks and `r=143` (≤16% packed budget) while extending the SVD compression segment to 8,192 and 16,384 tokens degraded 1M 8-needle retrieval to **5/8** (8K segment) and **0/8** (16K segment). Both remain experimental non-default options (`--svd-segment`).
- **Artifacts & Reproduction:**
  - [Full `svd-fast` Report & Failure Analysis](../results/svd-fast/REPORT.md)
  - [`svd-fast` Reproduction Scripts](../experiments/svd-fast/README.md)
  - [Frozen Validation Summary (`final-validation.json`)](../results/svd-fast/final-validation.json)
  - [One-Click Launcher Validation Receipt](../results/svd-int8/oneclick/final-validation.json)

---

## 3. Initial CUDA Port Campaign (RTX 5090 32 GB, Pre-WMMA SIMT Baseline, 2026-12-05)

**Testbed:** Core Ultra 9 285H, RTX 5090 32 GB (PCIe 4.0 ×4 link, measured 6.9 GB/s H2D), 64 GB RAM, Windows 11, CUDA 13.0.2.  
**Settings:** 4K SVD-INT8 (`16%`, `r=143`, YaRN 4×), strict pre-question `SEAL`, 20 GiB RAM expert budget, 15 CPU workers.

| Total Input Tokens | 8-Needle NIAH | Prefill (min) | Prefill (tok/s) | Decode (tok/s) | GPU Expert Cache (GiB) |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 8/8 | 6.80 | 642.78 | 36.50 | 23.70 |
| 524,288 | 8/8 | 17.65 | 495.13 | 38.01 | 22.48 |
| 1,048,576 | 8/8 | 45.79 | 381.68 | 28.69 | 19.69 |

- **Same-Host Upstream INT8 Control (1M):** 8/8 retrieval, 13.28 min prefill (`1,315.89 tok/s`), `25.47 tok/s` decode, `11.35 GiB` GPU expert cache (`8.35 GiB` less VRAM available for cached experts than SVD-INT8).
- **Short-Context Dense QA:**
  - YaRN 4×: 4K document `10/10` facts (`2/2` verbatim); 32K document `8/10` facts (`1/2` verbatim).
  - Native RoPE: 4K document `10/10` facts (`2/2` verbatim); 32K document `9/10` facts (`1/2` verbatim).
- **Numerical Oracle Gate:** Max absolute error vs. CPU factor reconstruction was `8.98e-7` on CUDA and `8.21e-7` on HIP (scalar attention reference).
- **Artifacts & Reproduction:**
  - [RTX 5090 Campaign Report](../results/cuda5090/REPORT.md)
  - [RTX 5090 Reproduction Scripts](../experiments/cuda5090/README.md)

---

## 4. Initial HIP Prototype & Memory / Quality Ledger (RX 9070 XT 16 GB, 2026-12-03)

**Testbed:** Core Ultra 7 270K Plus, RX 9070 XT 16 GB, 48 GiB RAM, Windows 11, ROCm 10.2.0a20260930, upstream Strata engine 0.1.72 base (`Q2_0` two-shard GGUF, 66.4 GB on disk), 20 GiB fixed RAM expert budget.

### 4.1 Early SIMT Prototype Long-Context Runs

| Input / RoPE Mode | 8-Needle NIAH | Prefill (min) | Prefill (tok/s) | Decode (tok/s) | Sampled GPU Peak (GiB) | Sampled System RAM Peak (GiB) | GPU Expert Cache (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256K / YaRN 4× | 8/8 | 8.37 | 521.93 | 24.51 | 10.98 | 40.85 | 5.79 |
| 256K / Native | 8/8 | 8.24 | 530.46 | 23.52 | 10.98 | 40.67 | 5.79 |
| 512K / YaRN 4× | 8/8 | 25.08 | 348.48 | 20.85 | 11.04 | 42.33 | 4.69 |
| 512K / Native | 8/8 | 24.73 | 353.36 | 21.12 | 11.04 | 41.98 | 4.69 |
| 1M / YaRN 4× | 8/8 | 168.37 | 103.80 | 15.33 | 9.45 | 44.41 | 2.10 |
| 1M / Native ( beyond 256K native limit ) | 2/8 | 152.12 | 114.89 | 19.90 | 11.22 | 43.15 | 2.55 |

- The 1M exam consists of `1,048,510` document tokens + `66` question/template tokens (engine capacity `1,049,088`). Without YaRN 4× scaling, Native RoPE degrades at 1M (`2/8`), confirming the necessity of YaRN 4× beyond the model's 262,144 native window.

### 4.2 Static 1M VRAM Breakdown & Upstream INT8 Initialization Probe

- **1M SVD-INT8 Static Payload Breakdown (12 QSA Layers):**
  - Main SVD-INT8 KV pool (`r=143`, 16% budget, bases + INT8 coordinates + FP16 row scales): **`3.83 GiB`** (down from **`12.38 GiB`** in stock INT8 KV)
  - Unsealed exact FP16 tail buffer: **`96 MiB`**
  - QSA block indexer: **`1.50 GiB`** in FP32 (reduced to **`0.387 GiB`** with v0.2 `--idx-int8`)
  - Shared RoPE tables: **`0.25 GiB`**
  - 36 GDN recurrent/conv state buffers: **`112.22 MiB`**

- **Upstream `--kv int8` Initialization Probe on 16 GB RX 9070 XT (512 MiB reserve):**

| Context Capacity | Init Status | GPU Expert Cache (GiB) | Reported Free VRAM After Init (MiB) |
|---|---:|---:|---:|
| 256K | READY | 4.26 | 903 |
| 512K | READY | 1.06 | 566 |
| 1M | READY | 0.00 | 0 |

### 4.3 Short-Context Dense Blind QA vs. Full-FP16 KV

| Document Length | Full-FP16 Facts / Verbatim | 16% SVD-INT8 Facts / Verbatim | First-Answer-Token Agreement |
|---|---:|---:|---:|
| 4K | 10/10 · 2/2 | 10/10 · 2/2 | 10/10 |
| 32K | 10/10 · 2/2 | 9/10 · 1/2 | 10/10 |

### 4.4 Raw Artifacts (`svd-int8`)

- [Architecture & Causal Sealing Specification](SVD_INT8_1M.md)
- [Initial `svd-int8` Reproduction Scripts](../experiments/svd-int8/README.md)
- [1M Target Pair Comparison (`1m-pairs.csv`)](../results/svd-int8/1m-pairs.csv)
- [1M Acceptance Receipt (`acceptance.json`)](../results/svd-int8/acceptance.json)
- [VRAM & RAM Breakdown (`memory.csv`)](../results/svd-int8/memory.csv)
- [Short & Long Summary CSVs (`summary.csv`)](../results/svd-int8/summary.csv) · [`long-results.csv`](../results/svd-int8/long-results.csv)
- [Raw Windows Logs & Protocol Outputs](../results/svd-int8/windows/)

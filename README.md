**English** | [简体中文](README_zh.md)

# Strata 1M — 1,048,576-Token Local Inference on a 16 GB Gaming GPU

A local **1M-token (1,048,576 tokens) heterogeneous inference engine** built on top of [`Niko1221/Strata`](https://github.com/Niko1221/Strata), engineered to run **`Qwen3.8-Flash-Next` (125B MoE + 51B N-gram)** smoothly at full 1M context on a desktop PC with a **16 GB gaming GPU and 48 GB system RAM**.

### Key Additions

1. **Joint 2-Head SVD-INT8 KV Compression** — Compresses the 12-layer QSA 1M main KV cache from `12.38 GiB` (INT8) down to **`3.83 GiB`** (4,096-token causal segments, `r=143` at 16% budget, singular-value scale balancing, and `96 MiB` exact FP16 tail) with hardware WMMA / Tensor Core latent attention kernels for **NVIDIA CUDA** and **AMD ROCm HIP (RDNA 3 / 3.5 / 4)**.
2. **`--idx-int8` Symmetric INT8 QSA Indexer** *(New in v0.2)* — Compresses the 12-layer resident QSA block-selection indexer from `1.50 GiB` (FP32) down to **`0.387 GiB`** (~`1.04 GiB` net VRAM freed for hot MoE experts), retaining **>99%** Top-512 block overlap and pushing 1M full-VRAM decode throughput to **32+ tok/s** on a 16 GB RX 9070 XT.
3. **`--kv-ssd` On-Demand NVMe Sector Engine with VRAM Time-Multiplexing** *(New in v0.2, Windows CUDA & HIP)* — Combines 12-token-aligned `4 KiB` sectors, unbuffered async Windows IOCP (`QD64`) with `DIRECT` mapped transport, a 13-piece CUDA/HIP Graph execution pipeline, and `4,096`-token threshold VRAM time-multiplexing for **zero KV disk reads during long-document prefill**, freeing an extra **~`3 GiB` VRAM** to cache hot experts on VRAM-constrained or narrow-PCIe systems.

---

## System Requirements

| Component | Requirement |
|---|---|
| **GPU** | **16 GB+ VRAM** — NVIDIA GeForce RTX 30 / 40 / 50 series (CUDA), or AMD Radeon RX 7000 (RDNA 3) / RX 9000 (RDNA 4) / Ryzen AI RDNA 3.5 (ROCm HIP) |
| **System RAM** | **48 GB+ installed RAM** recommended (automatically budgets resident RAM expert cache) |
| **Storage** | **100 GB+ free NVMe SSD space** for `Qwen3.8-Flash-Next GSQ-RCO Q2_0` weights, N-gram packs, and MTP assets (reserve an extra `5 GiB+` when using `--kv-ssd`) |
| **OS & Toolchain** | **Windows 11 x64** (native one-click CUDA & HIP; NVIDIA builds require CUDA Toolkit, MSVC x64, and Windows SDK; AMD HIP requires a ROCm-capable driver) or **Linux x86_64** (one-click ROCm HIP script support) |

---

## Quick Start (3 Commands)

### Windows 11 (PowerShell or CMD)

```powershell
git clone https://github.com/lmxxf/Strata.git
cd Strata
.\run-1m-16g.bat --idx-int8
```

*(Omit `--idx-int8` if you prefer the default FP32 QSA indexer baseline.)*

### Linux (`x86_64`)

```bash
git clone https://github.com/lmxxf/Strata.git
cd Strata
./run-1m-16g.sh --idx-int8
```

### What the Launcher Automates

On first launch, the script automatically:
1. Detects your GPU backend and target architecture (auto-selecting CUDA or HIP on Windows, and RDNA 3 / 3.5 / 4 Wave32 WMMA targets for AMD).
2. Bootstraps an isolated Python environment and compiles the SVD-INT8 engine binary (cached and reused via source SHA-256 fingerprinting on subsequent runs).
3. Downloads with resume support and SHA-256 verification the `Qwen3.8-Flash-Next GSQ-RCO Q2_0` shards, builds the native expert/N-gram pack, and caches assets under `.strata-1m/` (customizable via `--data-dir` or `STRATA_1M_DATA_DIR`).
4. Starts the local server with YaRN 4× (`1,048,576` input + `512` output capacity) and prints `READY` once the model is loaded.

### Connect via Web UI or OpenAI-Compatible API

Once `READY` appears in the terminal:

- **Web Chat UI:** `http://127.0.0.1:8080`
- **OpenAI API Base URL:** `http://127.0.0.1:8080/v1`
- **Model Name:** `qwen3.8-flash-next-svd-1m`

Minimal `curl` example:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-flash-next-svd-1m",
    "messages": [{"role": "user", "content": "Compute 19 + 23 and reply in one sentence."}],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 128
  }'
```

Press `Ctrl+C` in the terminal window to stop the service cleanly.

---

## Recommended Modes & CLI Options

### Common Launch Modes

| Scenario | Command (Windows; use `./run-1m-16g.sh` on Linux) | Characteristics |
|---|---|---|
| **Fastest Decode (Recommended)** | `.\run-1m-16g.bat --idx-int8` | Full-VRAM SVD-INT8 KV + INT8 QSA indexer; frees ~`1.04 GiB` extra VRAM for hot experts, highest decode speed |
| **Default Precision Baseline** | `.\run-1m-16g.bat` | Full-VRAM SVD-INT8 KV + uncompressed FP32 QSA indexer |
| **VRAM-Tight / Narrow-Bus SSD Mode** | `.\run-1m-16g.bat --kv-ssd --idx-int8` | *(Windows CUDA/HIP)* Streams cold KV coordinates from NVMe + INT8 indexer; frees ~`4.0 GiB` total VRAM for hot experts |
| **SSD Offload with FP32 Indexer** | `.\run-1m-16g.bat --kv-ssd` | *(Windows CUDA/HIP)* NVMe sector engine (`512 MiB` default hot pool) + FP32 QSA indexer |
| **Custom SSD Cache Path & Pool Size** | `.\run-1m-16g.bat --kv-ssd "D:\Strata Cache" --kv-svd-ssd-mib 512` | *(Windows CUDA/HIP)* Places temporary `4 KiB`-aligned FlashKV sectors on a dedicated NVMe drive |
| **Explicit Backend / RDNA 3 Override** | `.\run-1m-16g.bat --backend hip --hip-arch gfx1100` | Forces CUDA (`--backend cuda`) or HIP target (`gfx1100` for RX 7900 XTX/XT, `gfx1101` for RX 7800 XT / 7700 XT) |

### CLI Options Reference (`run-1m-16g.bat` / `run-1m-16g.ps1` / `run-1m-16g.sh`)

All wrapper scripts forward options directly to [`tools/oneclick/launch_1m.py`](tools/oneclick/launch_1m.py):

| Flag | Default | Description |
|---|---|---|
| `--idx-int8` | Off (FP32) | Quantize completed QSA block-index keys to symmetric INT8 (`0.387 GiB` vs. `1.50 GiB` at 1M) |
| `--kv-ssd [DIR]`, `--kv-svd-ssd [DIR]` | Off (Full-VRAM) | Enable Windows CUDA/HIP NVMe FlashKV offload (uses `<data-dir>/kv-cache` if `DIR` is omitted) |
| `--kv-svd-ssd-mib MIB` | `512` | Hot GPU sector pool size in MiB (`344`–`4096` for the 1M preset; requires `--kv-ssd`) |
| `--kv-svd-lens [FILE]` | Off | *(Experimental)* Enable `12 × [2560 × 512]` BF16 cross-layer QSA query prefetch for `--kv-ssd` (auto-downloads [`projection.bf16`](https://huggingface.co/lmxxf/Qwen3.8-Flash-Next-QSA-CrossLayer-Lens) if `FILE` is omitted; requires default FP32 index) |
| `--backend {auto,cuda,hip}` | `auto` | Select compute backend (`auto` picks CUDA when `nvidia-smi` is present on Windows, otherwise HIP) |
| `--hip-arch ARCH` | Auto-detected | Override HIP build target: `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201` (requires `--backend hip`) |
| `--port PORT` | `8080` | Local HTTP port for Web UI and `/v1` OpenAI-compatible API |
| `--data-dir PATH` | `.strata-1m/data` | Directory for model assets (`models/Q2_0`, `packs/q2_0`, `mtp`, and default `kv-cache`; auto-populated on first run or reusable across clones; also configurable via `STRATA_1M_DATA_DIR`) |
| `--engine PATH` | Built automatically | Use an existing SVD-enabled `strata` / `strata.exe` binary instead of compiling |
| `--prepare-only` | Off | Build the engine, verify/download weights, generate packs and `.strata-1m/server.json`, then exit without starting HTTP service |
| `--svd-segment {4096,8192,16384}` | `4096` | SVD compression segment length (`4096` required for `--kv-ssd` and production 1M quality; `8192`/`16384` are experimental) |

---

## Reference Performance (v0.2)

**Hardware & Workload:** AMD Radeon RX 9070 XT (`16 GB` VRAM) + `48 GB` RAM, Windows 11, `Qwen3.8-Flash-Next GSQ-RCO Q2_0`, **1,048,576-token (1M)** input context (YaRN 4×, 4K SVD-INT8 segments, `r=143`).

| Mode | CLI Flags | GPU Hot Expert Cache | 1M 8-Needle NIAH | 1M Decode Speed |
|---|---|---:|---:|---:|
| Full-VRAM KV + FP32 Indexer | *(default)* | `4.75 GiB` | 8/8 | `28.70 tok/s` |
| **Full-VRAM KV + INT8 Indexer (Recommended)** | `--idx-int8` | `5.79 GiB` | **8/8** | **`31.99–32.51 tok/s`** |
| NVMe SSD KV + FP32 Indexer | `--kv-ssd` | `7.72 GiB` | 8/8 | `24.93 tok/s` |
| **NVMe SSD KV + INT8 Indexer** | `--kv-ssd --idx-int8` | `8.76 GiB` | **8/8** | **`28.56–29.96 tok/s`** |

For 256K/512K/1M breakdowns, RTX 5090 CUDA comparisons, ablation records, and raw JSON/CSV receipts, see [`docs/BENCHMARK_HISTORY.md`](docs/BENCHMARK_HISTORY.md) and [`DevHistory.md`](DevHistory.md).

---

<a id="how-does-it-work"></a>
## Documentation & Credits

### Technical & Historical Documentation

- [**SVD-INT8 1M Architecture (`docs/SVD_INT8_1M.md`)**](docs/SVD_INT8_1M.md) — Joint 2-head SVD math, causal block sealing, latent sparse attention, and static byte accounting.
- [**Benchmark History (`docs/BENCHMARK_HISTORY.md`)**](docs/BENCHMARK_HISTORY.md) — Consolidated v0.1/v0.2 benchmark tables across RX 9070 XT and RTX 5090 with links to all raw evaluation artifacts.
- [**Development History (`DevHistory.md`)**](DevHistory.md) — Chronological engineering log covering HIP/CUDA kernels, RDNA 3/4 Wave32 WMMA, FlashKV NVMe engine, and INT8 QSA indexer.
- [**SVD-FlashKV Reproduction (`experiments/svd-nvme/README.md`)**](experiments/svd-nvme/README.md) — Deep dive and reproduction commands for `--kv-ssd` and `--idx-int8`.
- [**General Strata Guides (`docs/README.md`)**](docs/README.md) — Upstream Strata documentation for general models, desktop app, and multi-platform setup.

### Credits & License

- **Upstream Engine:** Built upon [**Niko1221/Strata**](https://github.com/Niko1221/Strata) by Niko Veit and contributors.
- **Model & Quantization:** `Qwen3.8-Flash-Next` by the Qwen team, with `GSQ-RCO Q2_0` quantization by [**ISTA-DASLab**](https://huggingface.co/ISTA-DASLab).
- **License:** Released under the [MIT License](LICENSE).

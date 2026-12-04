# RTX 5090 matched SVD-INT8 campaign

Authoritative source: this repository. Target: `ssh rtx5090`, native Windows 11,
Core Ultra 9 285H, 64 GB installed RAM, RTX 5090 32 GB on an observed x4 link
(maximum negotiated generation 4). This is a whole-system comparison to the AMD
machine, not a GPU-only claim.

The campaign uses the original AMD input bytes, pinned model SHA256 and expert
profile. `exam_hashes.json` pins all 23 input documents/questions. Short labels 4K
and 32K refer to DOCUMENT length; actual input includes 33–43 question/chat tokens.
Long labels 256K/512K/1M refer to TOTAL input length. Every SVD document is sealed
before sending the question, including partial final blocks. Scoring functions are
unchanged from `experiments/svd-int8`.

Fixed settings: 4096-token chunks, 16% budget, r=143, balanced singular values,
512 MiB GPU reserve, 20 GiB resident expert RAM budget, 15 pool workers,
192 generated-token ceiling, temperature zero, no drafting, no route tail skip,
no KVA, no route prior and no adaptive cache exchange. The requested mainline is
YaRN 4x (original context 262144); Native short controls match the original AMD
short-run RoPE setting. No Native long-context rerun is needed for this task.

## Tools

- `remote.py`: executes a LOCAL PowerShell script over SSH with UTF-16 encoding;
  avoids Bash expansion of PowerShell variables. All source edits remain local.
- `asset_server.py`, `start-assets.ps1`, `fetch_lan.py`, `stop-assets.ps1`: temporary
  LAN-only transfer of existing models/pack/MTP/input data and portable build tools.
  Models are checked against the original pinned SHA256. Stop the serving task and
  remove its narrowly scoped firewall rule after transfer.
- `cuda-redist.json`, `fetch_cuda.py`: NVIDIA CUDA 13.0.2 redistributions and SHA256;
  these install compiler/libraries in the lab directory, not a display driver.
- `deploy.py`: stages tracked source plus this task's new files from this checkout.
- `build_target.py`: opt-in SVD and default-OFF CUDA builds, plus standalone gate.
  `tools/oneclick/cuda_windows.py` also supports an installed VS/CUDA toolchain.
- `kernel-test/`: uses the SAME numerical test as HIP, including graph replay and
  partial SEAL. Maximum error must be below 1e-6 against the CPU reconstruction of
  the packed factors; this is not a lossless-original-KV requirement.
- `verify_exam.py`, `make_plan.py`, `campaign_driver.py`: durable serial campaign,
  automatic root launcher, HTTP smoke test, then model tests under the GPU guardian.
  `start-campaign.ps1` registers the Windows task. Never start duplicate GPU tasks.
- `progress.py`: read-only status. `collect_results.py`: full target evidence bundle.
- `summarize.py`: independent scoring/hash/SEAL checks and exact AMD speedup ratios.

The root launcher chooses CUDA/HIP automatically on Windows (`--backend` overrides
it). The service smoke test runs through the root entry without an engine override.
No generated weights, SDKs, binaries or large token-input files belong in Git.

## Accounting

MEMORY protocol queries are outside the measured prefill/decode intervals. They
report CUDA MemGetInfo **device-wide usage including the desktop**, not process
VRAM and not a continuous peak. Per-process WDDM dedicated/shared counters and
system/process RAM are sampled by the original Windows guardian and summarized
separately. Cache bytes/slots are queried from the engine's actual expert cache.
The 512 MiB reserve and auto-cache policy intentionally let SVD savings buy more
resident experts rather than necessarily reduce total GPU allocation.

For short rows, report medians plus per-case records; do not hide recitation
mismatches or replace failed answers. Exact eight-pair long scoring rejects
contradictory duplicate answers. Final model results are in `results/cuda5090`;
in-progress logs are not a completed performance claim.

Backend defaults are intentionally left as in the original command: PCIe miss
sharing and the CUDA on-device hit planner may differ from HIP. Record effective
INFO/stderr settings, not just CLI flags. The CUDA machine's observed link probe
was 6.9 GB/s versus 45.2 GB/s in the historical AMD 1M log. These are platform
measurements, not a controlled GPU-only comparison. Exact-capacity Native INT8
allocation probes are additionally recorded at N, separately from the YaRN N+512
service-capacity probes; the final ledger expects 50 records.

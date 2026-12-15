# Development history / 开发记录

> Quick start & CLI usage: [`README.md`](README.md) | [简体中文](README_zh.md) · Consolidated benchmark tables & raw data index: [`docs/BENCHMARK_HISTORY.md`](docs/BENCHMARK_HISTORY.md) · Algorithm notes: [`docs/SVD_INT8_1M.md`](docs/SVD_INT8_1M.md)

## 2026-12-03 — immutable joint-head SVD/INT8 campaign (in progress)

Base / 基线：`03bb4f48b`, upstream engine 0.1.72. Target: native Windows,
RX 9070 XT (gfx1201), Core Ultra 7 270K Plus, 48 GiB installed RAM.
No end-to-end compressed-model measurements have been produced yet.
目前仅完成现场检查与 CPU 数学对照，不能称为已跑通 1M。

- Clone is the development source of truth; target builds will use exported source.
- Existing model directories on the target are empty (models and packs); MTP GGUF,
  ROCm SDK and expert profiles remain. Preserve them. Asset location is being checked.
- Existing ROCm SDK: 10.2.0a20260930, includes hipSOLVER and rocSOLVER.
- Existing QSA indexer cache is **FP32**, not FP16/FP8: 1M requires about 1.5 GiB
  across 12 layers. Its storage and selection algorithm will be retained.
- Main cache in upstream is FP16, not BF16 (same byte count).
- Strict per-K/V byte accounting: `(S+D)*r + 2*(S+r)`, D=512, S=4096.
  At 12.5% r=111; at 18.75% r=168. Across K/V and 12 layers, 256 full segments
  occupy 2.974903 / 4.478485 GiB, excluding exact tails and workspaces.
- Exp8 is a **27B simulated two-head grouping with NVFP4** experiment. It is not
  direct evidence of Flash-Next INT8 accuracy. This campaign measures that anew.
- Independent CPU oracle compares sparse latent attention to explicit reconstructed
  factors, with distinct bases per segment and an exact tail. Two tests pass.
- Existing upstream supports native/linear/YaRN and has HIP sparse prefill kernels.
  YaRN currently scales rotary components; document the convention rather than silently
  assuming it is identical to the previous 27B engine's whole-logit temperature.

实现约束：每块内部因果计算完成后才封存；按 GQA 组取基底的 256 维切片；
不同封存块分别投影查询、分别将潜空间加权和升维，再按全局 softmax 合并。
不能把不同块的潜空间坐标直接相加后只乘一个基底。
Indexer 输入在相同 hidden states 下不受存储格式改动；跨层 hidden states 会因
近似注意力而改变，因此不能承诺压缩模型与原模型的所有 Top-K 名单永久相同。

Validation / 验证：`python3 tests/svd-int8/test_reference.py` — 2 passed.

### First HIP numerical gate

Unmodified baseline built successfully for gfx1201 with the existing ROCm SDK.
The new standalone HIP test also built and ran on RX 9070 XT: two 4096-token
segments, r=111, 17 exact tail tokens, 24 query heads, 12 sparse selected tokens.
Maximum absolute error versus CPU reconstruction of the same quantized factors:
**4.18155889e-7**. This validates the kernel algebra, not end-to-end model quality.
GPU Gram/eigendecomposition uses hipBLAS/hipSOLVER. Initial attention kernel is
SIMT and must be profiled after integration; it is not yet a matrix-core speed claim.

### Engine integration and reproducible inputs

Integrated the opt-in cache into state allocation/reset/release, chunked prefill,
ordinary decode and the native-pack Verifier (single-token windows). The latter is
the actual native-weight decode entry point, so changing qsa_layer alone is insufficient.
GPU-resident sealed count and a fixed shared attention workspace permit graph capture;
three graph replays reproduce the uncaptured kernel output bit-for-bit.

The integrated HIP engine compiled and packaged successfully. Model inference has
**not** yet been tested. Two compiler iterations corrected insertion into a similarly
named selector setup branch; the final sparse-attention hook follows indexer setup.
Further source changes add geometry validation and CLI help; rebuild after deployment.

The model's downloaded GGUF metadata confirms 48 layers, 24 query heads, 2 KV heads,
64 rotary dimensions, sections [11,11,10,0], theta=1e7, native context 262144,
4 indexer heads, key length 128, top-k token budget 2048.
The exact 1M input generator produces 1048510 document + 66 question tokens.
Its input hash and eight-position expected pairs are saved as an **input manifest**,
not as a successful evaluation result.

Pristine baseline binary SHA256:
`f129bbd59fe6842460a2d48595868fdfaa1e21e0a5273326ac33ececed11f43b`.

### 1M-capacity kernel test, and rejected shared-basis trial

Expanded parity to 9 queries (crosses the launch batch size of 8), a 1M-capacity
allocation, and captured host metadata with sealed=0 while the device count is 2.
Three graph replays pass; max error 6.6659825e-7. Synthetic 1M sparse attention,
2048 evenly spread selected cells, 9 queries: 6.400300 ms/batch (0.711144 ms/query).
A shared-memory query-projection trial increased this to 11.672930 ms/batch
(1.296992 ms/query) and was removed. Raw measurements are retained. Neither timing
is end-to-end model throughput, and these synthetic factors repeat across segments.

### Recovery of missing weights

The user confirmed the empty model/pack directories on the target and authorized
re-downloading. Download the pinned ISTA-DASLab Q2_0 pair with
`experiments/svd-int8/download_model.py`; existing sequential bytes were retained
and completed with resumable HTTP ranges. A final filename is published only after
its full SHA256 matches. Transfer and pack regeneration remain pending at this entry.
The original target's MTP weights, expert profiles and SDK were preserved.

Final rebuild of the selected SIMT implementation: standalone parity still
6.6659825e-7; the repeated synthetic timing was 7.637740 ms/batch (0.848638 ms/query).
This is run-to-run timing variation, not a new performance claim. Target packaged
experimental executable SHA256:
`65347b653902adc4d400043985afd1adfc3776f3c15d8a32027941822939ad99`.
Original and experimental runtime packages are deployed to separate directories.

### Windows startup checks and an upstream help crash

Runtime packages require their `rocm/bin` on PATH; the protocol launcher now adds
it for its child process. Both the untouched baseline and the experimental build
printed partial help then exited with 0xc0000005 in ucrtbase.dll. SDK DLLs and
disabling stack isolation did not change it. The usage formatter contained an
unescaped `3% slower`; its `% s` consumed a nonexistent string argument. Escaping
it to `3%% slower` fixes `--help` (exit 0). This changes no inference arithmetic.

Rebuilt experimental executable SHA256 after this fix:
`2736ff027bf91b2a036205c3e1edeff1d456fb9a7f6107db2e2df577e1fabba8`.
The original baseline executable is retained unchanged for allocation comparisons.

The first 37,623,740,192-byte GGUF passed SHA256 verification on the source host;
its transfer is in progress. The second shard is still downloading. Target preparation
waits for both verified filenames, rechecks both hashes on Windows, then creates the
native pack. No model-level result exists yet.

## 2026-12-03 afternoon — native model integration and blind acceptance

Both GGUF shards were verified again on Windows. The native pack was rebuilt:
1079 tensors, 303 native tensors, 1.38 GiB dense arena. Existing MTP and profile
assets were preserved. The profile in the repository and the earlier laboratory
profile have the same SHA256.

### Integration fixes / 接入修复

- Native packs require a verifier capacity of at least two rows. The SVD preset
  uses `--spec 2` for that capacity, but disables draft sources and only executes
  one-token windows. It also disables the two-row startup warm-up.
- Input manifests explicitly use UTF-8 on Windows.
- The process guardian now resolves child ancestry when a GPU process appears
  between snapshots, handles processes that exit during inspection, records its
  own errors, and uses an exclusive per-user GPU lock. It never terminates another
  application's process. A stop file terminates only this experiment's tree.
- The solver DLLs alone were insufficient: upstream packaging omitted
  `solver_lib_gfx1201.kpack`. The first sealed block failed with `invalid kernel
  file`. Packaging now includes that archive when hipSOLVER is linked. Packaged
  numerical tests pass after this fix; launch-error checks were added to sealing.
- An explicit `SEAL` protocol command closes an incomplete document before the
  question arrives. Absolute segment starts replace the implicit `segment*4096`
  assumption. A graph captured before an unaligned boundary continues correctly.
- Upstream balanced prompt chunks could create a 33-token fragment at an immutable
  boundary without allocating staged-tail scratch. SVD mode keeps boundary-aware
  cuts and prices enough tail scratch; the 8126-token partial-document smoke test
  then completed with all eight codes correct.

CPU numerical contracts: 3 passed. HIP tests cover nine queries, a 1M-capacity pool,
actual INT8 factors, nonzero/finite coordinates, partial-document sealing, and graph
replay across a changed boundary. Maximum error against reconstruction of the same
quantized factors was below 9e-7 in the recorded tests.

### Quantization and short-context results / 量化与短文实测

Added optional singular-value transfer `(U Σ) Vᵀ -> U (Σ Vᵀ)` before row INT8 packing.
It changes quantization error allocation, not the retained subspace or payload bytes.
It does not make low rank lossless. The original exp6 fact scorer is reused; literal
keyword counts remain separate from that scorer, and recitation requires exact text.

| Document tokens | Cache / 配置 | Historical fact-all-correct | Exact recitation |
|---|---|---|---|
| 4096 | Full FP16 | 10/10 | 2/2 |
| 4096 | SVD INT8, 18.75%, original factor scaling | 10/10 | 2/2 |
| 4096 | SVD INT8, 12.5%, original factor scaling | 7/10 | 2/2 |
| 4096 | SVD INT8, 16%, balanced factors | 10/10 | 2/2 |
| 32768 | Full FP16 | 10/10 | 2/2 |
| 32768 | SVD INT8, 16%, balanced factors | 9/10 | 1/2 |

The 32K difference was `东门屋檐` -> `东门檐下` in an exact-recitation answer. It is
not silently counted as exact. Historical fact score for that answer is 4/5, so the
mean case fact score is 98%. The final candidate preset uses 16% (r=143), balanced
factors, and a 512 MiB free-VRAM reserve. Calibration failures are retained.

### Original INT8 and Windows budget / 原版对照

All three requested capacities (256K, 512K, 1M) reached READY in the original engine.
At 1M it reported zero free VRAM and zero expert-cache slots. WDDM can permit
allocations beyond the practical GPU budget: **this is not a measured hard OOM**.
Initialization-only probes are not described as full-length QA successes.
The first automatic cache estimate can shrink when Windows changes the process
budget during loading; planned slots and final slots are not interchangeable.

### One-command service / 一键服务

Added root Windows `.bat` / `.ps1` and Linux `.sh` entries. The launcher prepares
Python dependencies, builds the opt-in HIP engine, resumes and verifies the pinned
model files, creates the native pack, prepares MTP assets, then starts the existing
OpenAI-compatible server on localhost. MTP inference remains off. Source fingerprints
and executable hashes govern build reuse. The launcher waits for the loaded-model
endpoint before printing READY. Linux AMD execution is not yet hardware-validated.

The first Windows service test used 18.75% plus a 1536 MiB reserve and left no expert
cache. It returned SERVICE_OK, but the short decode was only 2.9 tok/s. That is kept as
a diagnostic, not used as the final preset.

The 16% / 512 MiB preset started successfully through the root batch entry, retained
1686 GPU expert slots (2.17 GiB), and returned SERVICE_OK through
`/v1/chat/completions`. The three-token API self-test reported 15.2 tok/s; it is a
functionality test, not the 1M workload's decode benchmark. Later launcher checks
(device selection / busy-instance handling) still need the final entry-point rerun.

### Long runs in progress / 长程验收进行中

| Total input tokens | RoPE | Exact pairs | Prefill seconds | Decode tok/s |
|---|---|---|---|---|
| 262144 | YaRN 4× | 8/8 | 502.2547 | 24.5088 |
| 262144 | Native | 8/8 | 494.1819 | 23.5239 |

Both runs explicitly reported `SEALED 262078` before the 66-token question/template
suffix was sent. Prefill times include that explicit seal. 512K and 1M controls are
still running; this entry does not declare the overall task complete.

512K completed in both modes: YaRN 8/8 in 1504.5047 s, 20.8511 decode tok/s;
Native 8/8 in 1483.7357 s, 21.1171 decode tok/s. Both reported `SEALED 524222`
before the question. The 1M YaRN run is active, with Native queued afterward.

The experimental model geometry was checked directly against GGUF metadata and
compiled source. QSA page size is **4 tokens**, so its page tables are about 12 MiB
at 1M, not the 512-token-page estimate one might borrow from another engine.
The source's current `tail_skip_default.hpp` sets an unset expert-tail-skip switch
to **0**; older comments in the frontend still describe the pre-0.1.63 rank-7 default.
The recorded direct-engine runs had no such environment override. Reproduction
scripts now explicitly set tail skip, KVA and route prior to 0.

Published telemetry filters out unrelated desktop process details while retaining
experiment process counters, system RAM and guard-event counts. The raw guardian
logs remain on the target. Sampled counter maxima are explicitly labeled as such.

Short-case first-answer-token agreement was 10/10 at both 4K and 32K for the selected
16% balanced preset versus its Full-FP16 control. This does not imply an entire
answer is identical: the recorded 32K recitation difference occurs later in the answer.
Short-case throughput medians include each request's first-use shape preparation;
they are not treated as an isolated kernel-speed comparison.

### 1M YaRN completed / 百万 YaRN 完成

At 2026-12-03 20:50 CST the YaRN run completed normally: **1,048,576 input tokens,
8/8 exact key/value pairs**, independently rescored from the raw answer with the
contradictory-duplicate check. The engine reported `SEALED 1048510` before receiving
the 66-token question/template suffix, and reused all 1,048,510 document tokens.

Prefill: **10102.2476368 s (168.37 min), 103.7963 tok/s**. Decode: **15.3308 tok/s**.
This is a multi-hour prefill, not an instant-read claim. Main SVD capacity payload:
**4,116,658,896 bytes**, plus **100,663,296 bytes** of exact-tail buffers. The model
kept **1629 expert slots / 2147 MiB** in the GPU cache and a 20 GiB RAM expert budget.
Across 4246 matching telemetry samples, GPU-process dedicated counter maximum was
**9.4489 GiB**, system RAM-used maximum **44.4077 GiB**, and the process's recorded
peak working set **24.1809 GiB**. These metrics have different accounting scopes.

The OpenAI agent request timed out after the last progress update, but the durable
Windows task continued. The Native control started automatically and was still
running when the session resumed at 21:18 CST. It is not yet reported as complete.

The Native 1M start retained 1983 expert slots (2614 MiB), versus YaRN's 1629
(2147 MiB), under the same automatic-cache policy. Windows changed the available
process budget between starts. These throughput rows therefore must not be treated
as an isolated causal measurement of RoPE overhead.

### Full campaign complete / 全量实验完成

The Native 1M control also completed normally: 1,048,576 input tokens, the same
input hash and `SEALED 1048510` boundary as YaRN. It scored **2/8** exact pairs,
with target/value misassociations and missing targets in its raw answer. Its
192-token generation budget was exhausted (`length`), whereas YaRN ended with EOS.
Prefill: **9127.1663637 s / 152.12 min / 114.8852 tok/s**; decode **19.8951 tok/s**.
No extra generation or answer correction was substituted for that recorded result.

All six 256K/512K/1M × Native/YaRN executions and all 40 primary paired dense-QA
records were checked. Input hashes match within each long-context pair; full document
prefix reuse and the explicit pre-question seal were verified. The summary applies
strict key/value scoring that rejects contradictory duplicate answers.

Final INT8 allocation probes at reserve=512 MiB also reached READY at every requested
capacity. They retained 3313 / 823 / 0 GPU expert slots at 256K / 512K / 1M respectively;
reported free VRAM was 903 / 566 / 0 MiB. This confirms the zero-cache boundary rather
than inventing an initialization OOM. These probes now include PID/time telemetry.

The final Windows root entry was deployed and run again after the GPU-selection and
ready-wait changes. It identified the RX 9070 XT, reused and verified both weights,
loaded the model and returned HTTP 200 with `SERVICE_OK`. The deployed launcher and
PowerShell wrapper hashes matched the local files. The short API self-test is stored
separately from the 1M model acceptance. The validation service was then stopped via
its own guardian stop file; model weights and MTP/profile assets remain intact.

Final checks: Python source compilation, shell syntax, three CPU numerical contracts,
and the recorded HIP packed-runtime / graph / partial-boundary numerical gates.
Windows is hardware-validated; Linux AMD runtime validation remains unperformed.

## 2026-12-05 — RTX 5090 CUDA SVD port and matched campaign (in progress)

The authoritative source remains this checkout. The target is native Windows 11
Insider build 26300, Core Ultra 9 285H, 64 GB installed RAM (63.5 GiB visible),
RTX 5090 32 GB, driver 621.40. The observed link is x4, with negotiated maximum
Gen4; the idle link drops to Gen1. This is a whole-system comparison with the
9070 XT system, not an isolated GPU comparison.

CUDA and HIP now include the same SVD/INT8 implementation, with native cuBLAS /
cuSOLVER and hipBLAS / hipSOLVER bindings. CUDA uses pedantic FP32 BLAS for the
factorization path. Both kernels passed the r=143, balanced, packed-factor CPU
oracle gate including partial SEAL and graph replay: CUDA maximum 8.97736749e-7;
HIP regression maximum 8.20582352e-7. These compare attention to the CPU oracle of
the packed approximation, not lossless reconstruction of original K/V.

The two pinned GGUFs, pack, MTP assets and all original exam files were transferred
from amd9070 over LAN. Both model SHA256 values match the original pinned source;
all 23 exam hashes match the AMD records. Transfer (including portable toolchain
assets) moved 75,905,812,600 bytes in 1316.937 seconds. No public model download.

The original short tests have 4096/32768 DOCUMENT tokens, plus 33–43 question/chat
tokens; the long tests have 262144/524288/1048576 TOTAL tokens. Preserve those exact
files rather than trimming them to a nominal label. Original AMD short tests used
Native; run both the requested YaRN short mainline and Native matching controls.
New MEMORY protocol queries record CUDA-runtime device-wide allocation separately
from process-level WDDM samples and engine expert-cache payloads, outside timings.

Numerical gates are complete. Engine builds, root service and model campaign are
not yet declared complete in this entry. Results are under results/cuda5090 and
C:/Strata-Lab/cuda-results on rtx5090. No push is authorized.

### CUDA launcher and first model gates

Both CUDA builds (SVD enabled and default-OFF INT8 baseline) completed with CUDA
13.0.2 / nvcc 13.0.88, MSVC 19.44.35229 and Windows SDK 10.0.26100.0. A portable
MSVC layout must retain VC/Tools/MSVC and VC/Auxiliary/Build for nvcc's host checks;
CUDA 13 runtime DLLs in bin/x64 must also be on the child process PATH.

The root batch/PowerShell/Python entry auto-detected CUDA, reused verified LAN
assets and returned HTTP 200 / SERVICE_OK on localhost:8087. The service was stopped
before the benchmark campaign. Its short decode rate is not a 1M benchmark.

Initial same-day INT8 probes retained 16867 / 14149 / 8689 expert slots at the
256K / 512K / 1M capacities (each capacity includes 512 response slots). The 1M
probe's expert cache is 11.1867 GiB; it reached READY. Full INT8 1M inference remains
queued. 4K YaRN completed 10/10 historical facts, 2/2 exact recitations, median
prefill 8.9489 seconds and median decode 45.0468 tok/s. 32K is in progress; its
first recitation used “东门檐下” instead of “东门屋檐”, retained as a failure under
exact scoring, matching the type of difference seen in the original AMD record.

A further allocation-only check is queued after the main campaign: the original
AMD `baseline-memory-*` records use exact capacities 262144/524288/1048576 and
Native RoPE (512 MiB reserve), whereas the first CUDA probes use the long inference
capacity N+512 and YaRN. Preserve those first probes and add three exact-capacity
Native probes rather than conflate the capacities. Final validation expects 50
records: 47 initial executions plus these three allocation checks.

The original CLI leaves PCIe miss sharing at each backend's automatic/default policy.
The CUDA startup log measured a 6.9 GB/s host-to-device link and selected on-device
VRAM-hit planning (`STRATA_VERIFY_DEVICE_HITS=1`, PCIe miss share 0). The historical
AMD 1M log measured 45.2 GB/s and refined its miss share from 0.15 to 0.30 during
decode. Preserve and disclose these effective backend policies; do not label the
platform speedups as a controlled GPU-only arithmetic comparison. Exam bytes,
SEAL timing, RAM budget, worker count and scoring remain fixed.

## 2026-12-05 — CUDA matched campaign completed (local commit only)

| 总输入 | 精确配对 | 预填充 min | 预填充 tok/s | 解码 tok/s | 对AMD预填充 / 解码提速 | 专家槽 / GiB |
|---|---:|---:|---:|---:|---:|---:|
| 262,144 | 8/8 | 6.80 | 642.78 | 36.50 | 1.23× / 1.49× | 18,406 / 23.70 |
| 524,288 | 8/8 | 17.65 | 495.13 | 38.01 | 1.42× / 1.82× | 17,459 / 22.48 |
| 1,048,576 | 8/8 | 45.79 | 381.68 | 28.69 | 3.68× / 1.87× | 15,297 / 19.69 |

All 50 records completed and independently rescored: 40 short SVD questions, three long SVD questions, one full INT8 1M control and six INT8 allocation probes. Strict SEAL and original prompt hashes verified. Same-host 1M SVD/INT8 speedups: prefill 0.290052x, decode 1.126527x; extra slots 6485.

CUDA/HIP packed-factor oracle gates passed below 1e-6; three CPU reference tests, Python syntax and diff whitespace checks passed. The root Windows auto-CUDA launcher returned HTTP 200 / SERVICE_OK. Raw model outputs, full evidence-bundle hashes, process GPU/system RAM samples and scope-correct tables are in results/cuda5090. Model/pack/SDK assets remain outside Git. No article changes; no push.

The full same-host default INT8 control also scored 8/8: prefill 796.854 seconds
(13.2809 minutes, 1315.895 tok/s), decode 25.4685 tok/s, 8812 GPU expert slots
(11.3451 GiB). SVD uses 3.44766 times the prefill time while improving decode by
12.65%; more cached experts do not make the SVD path universally faster on 32GB.
All task-owned completed scheduled tasks were removed on both hosts. Final checks
found zero remaining Strata/gate processes; model assets and raw logs were retained.
Raw Windows evidence intentionally retains CRLF and console trailing spaces. The
results/cuda5090 Git attribute preserves those bytes and excludes that evidence
from whitespace lint; source and documentation checks remain enabled elsewhere.

## 2026-12-05 — SVD throughput work, 4K engineering baseline

Reused the existing verified assets on both Windows machines. Kept the 4096-token
prefill, r143, YaRN4, original exam bytes, 15 workers, RAM budget20 GiB and reserve512
MiB. Persistent handles/workspaces and matrix-unit attention replaced per-seal
allocation and per-head scalar prefill. CUDA now batches twelve layers' K/V Gram
matrices at a block boundary; strict SEAL completes before the question is sent.

The 4K CUDA engineering set (fast-v2) completed 23 runs: 4K short9/10, 32K short8/10;
256K/512K/1M all8/8. 1M prefill795.8201944s, decode28.15249tok/s, final full PP block
3.586s. This is only0.13% faster than stock INT8's796.854s, not a substantive win;
the <3s target remains unmet in this original segment regime. Preserve the failures.

AMD 4K optimized OnePass completed all three long exams8/8: 384.5337187s,
828.6339325s,1912.2997153s; decode44.94045/38.18401/30.18868tok/s. The historical
Windows process budget was12033MiB; this run received15419MiB, with3699 expert
slots rather than1629. Do not attribute the full5.28x 1M speedup to kernels.

A CPU NT32/64 diagnostic kept15workers and showed no useful prefill gain. No CPU
policy change was adopted. A cancellation exposed an orphaned native child; those
contaminated kernel timings were rejected. The guardian now terminates its owned
process tree before parents vanish and preserves nested sample arrays explicitly.

Zero explicitly authorized additional8192/16384 compression-segment variants at
11:13 CST. They keep prefill4096 and r143, enforce the packed-history budget, and
remain opt-in. Larger segments use logical packed coordinate rows and an explicit
partial-boundary basis allowance. A relative eigenvalue floor prevents near-null
half-projection noise from dominating row quantization while keeping reciprocal
A/B scaling. Local variant gates include consecutive partial seals, tiny capacity,
constant-value fidelity and first/middle/last 1M attention reference checks. Variant
model runs are still being collected; no final performance claim is made here.

### Approved segment variants: negative model results

Both variants preserved4096-token prefill, rank143, <=16% packed-history budget
and strict document-before-question SEAL. Their kernel/factor references and
short-capacity tests passed, including the numerical floor regression. Actual1M
answers did not:8192-segment774.6727579s/5-of-8;16384-segment779.4945071s/0-of-8.
The16K answer digressed and exhausted the unchanged192-token ceiling. No answers
were rescored leniently and no token budget was extended. Preserve these as
negative algorithm-variant evidence; do not recommend them or promote the default.

Final4K shared-source regression is running on both machines. CUDA also reruns
stock INT8 immediately after its final1M SVD case for a contemporaneous comparison.
The4K source now includes the near-null numerical-floor fix; older measured sets
remain pinned by their own source bundles and executable hashes.

### Frozen shared-source final regression and delivery

CUDA:23 SVD exams plus a contemporaneous untouched INT8 control. 1M SVD 797.7359751s, 27.4266907 decode tok/s, 8/8; stock 798.2830000s, 21.6536143 tok/s, 8/8. Final full PP block 3.630s. Prefill is tied; the requested substantial prefill advantage and <3s final-block target were NOT achieved.

HIP final shared source: three long exams; 1M 2025.6574522s, 18.6390395 tok/s, 8/8, 2391 expert slots. Preserve the earlier candidate separately; final desktop memory competition differs. Raw counters and startup WDDM-budget logs are not conflated with allocator usage.

Root launcher HTTP200/SERVICE_OK passed with the exact tested CUDA executable hash and no engine override. Source fingerprints, original exam hashes, strict SEAL and independent scoring were checked. Larger segments remain opt-in failed variants. Local commit only; no push and no article changes.

### 2026-12-14 — RDNA 3 / 3.5 SVD-INT8 Wave32

SvdMmaTile now shares hip_unsloth's Wave32 traits. gfx11 duplicates 16 FP16 inputs and interleaves accumulator rows; gfx12 retains split K and contiguous rows. Other Wave32 targets use a scalar tile. The HIP launcher selects the installer's Windows PCI/name or Linux KFD target, supports --hip-arch, separates build caches by target/segment, and checks the device wheel stamp. Linux HIP packages include solver_lib archives when hipSOLVER is staged.

Windows ROCm 10.2.0a20260930、AMD clang 24，kv_svd.hip 以 -O3 -Wall -Wextra -Werror 离线编译。解包反汇编 v_wmma_f32_16x16x16_f16 静态计数：gfx1100/1101/1102/1103/1150/1151 各 42，gfx1200/1201 各 82，gfx1030 为 0。双架构 gfx1100+gfx1201 可执行文件在 RX 9070 XT 上跑 balance：四项门禁均过，最大绝对误差 0.00146748，合成 1M 首中末误差 0.00051027，门限 0.005。设备识别与 SDK stamp 切换检查通过。Wave32 布局、启动器及 SVD 单测 7/7，AMD setup 60/60。未在 RX 7900 或 Linux AMD 真机验收，欢迎反馈。

## 2026-12-13/14 — SVD-FlashKV / exp/svd-nvme（本地实验）

基点 459650524。仅客厅 Windows 11 RTX 5090，Q2_0、S=4096、r=143、YaRN 4×，15 workers、20 GiB RAM experts、reserve 16896 MiB 模拟 16G 预算。不是物理 16G 显卡。各档同卷显式 SEAL 再问，预填充包含 SEAL、问题和回填，首轮计时不含启动。每格一次，自动专家槽随可用显存波动。原始口径和脚本见 experiments/svd-nvme/。

### 1. Unbuffered storage / 直接读盘与免训练预测

Windows NO_BUFFERING + OVERLAPPED + IOCP，按 12 行装一扇区（342 扇区/段/层）。K/V 基底、精确尾部留 GPU，全层共享 second-chance clock，锁页中转 39,149,568 B 另加位图。1 GiB 随机读文件逐页校验，批次耗时不等于单请求延迟。

|QD|整批 p50/p95 μs|摊销 μs/页|IOPS|MiB/s|
|---:|---:|---:|---:|---:|
|1|55.4/90.6|66.228|15099|58.98|
|8|91.0/156.9|12.694|78780|307.73|
|32|214.7/316.2|7.179|139296|544.12|
|64|386.4/760.2|6.665|150034|586.07|

旧 no-capture 绕过 CPU 专家，改走原生验证窗口与提交逻辑。初测遇独立 commit 依赖、隔离目录缺 gguf_reader、IOCP 并发 1 在 layer 3 超时，修为 64 后重新验收。6 MiB 池强制淘汰与预取落空，9,584,640 个有限 FP32 值逐位相同。256K，256 MiB 池，均 8/8、120 IDs 一致。

|模式|专家槽|预填充 s|解码 tok/s|
|---|---:|---:|---:|
|全显存 graph|5795|269.37|20.56|
|全显存 eager|5820|261.44|13.75|
|SSD eager|6379|368.31|9.43|
|SSD eager +4 层原权重预测|6398|375.16|9.75|

预测 101251 扇区仅用 11262，precision 11.12%，冷召回 30.86%，读盘 36173→126484。+3.43% 不足以证明有稳定收益。期间有后台编译，前两组和后两组跨 IOCP 修正版本。

### 2. Piecewise CUDA Graph / 13 段与常驻 I/O

沿 12 个 indexer 后切分，图尾生成位图并 D2H。原门铃循环服务完前层专家后等一次，按需安装缺页，页内填充带回映射增量，独立 commit 图。保留精确选块。写盘常驻线程，预填充连续扇区合并到 256 KiB。8K 强制缺页、逐位门禁通过。引擎 ae69751a2，以下全为 8/8，120 IDs 相同。

|输入与模式|专家槽|预填充 s|解码 tok/s|
|---|---:|---:|---:|
|256K SSD 13 段|6460|273.33|18.56|
|1M 全显存|2450|1263.56|12.07|
|1M SSD 13 段 512 MiB|4794|1501.66|14.68|

256K 比一期 SSD +96.87%。1M 解码 +21.62%，预填充 +238.09 s；预填充命中 3.41%，340.51 GiB 逻辑读量。解码命中 90.19%。端到端没有赢。

### 3. Time multiplexing / 4096 阈值分时复用

专家 arena 中借用紧邻普通 scratch 的整槽区，先撤销映射，驻留坐标、段优先顺序写盘，排空、刷新后原位回填并发布。槽不足回退流式。早期保留借槽至提问的 256K 版本 264.74 s / 19.97 tok/s，后按新增输入 4096 一刀切替换。冷文档 KV 零读；66 词提问与追问保持热池。8K 新增 4095 留池，4096 顺序恢复三段 50,429,952 B / 41.916 ms；首问、追问、恢复后 120/120/60 IDs 一致。借区抹写后恢复，9,584,640 个值 0-bit diff。冻结 55e1b36063，见 swap-results.json。

|输入 模式|解码槽|切换 ms|预填充 s|解码 tok/s|首轮 s|
|---|---:|---:|---:|---:|---:|
|8K 全显存|7183|—|15.75|22.78|21.02|
|8K swap 8 MiB|7214|2046.85|15.81|9.92|27.90|
|256K 全显存|6034|—|258.89|18.79|265.28|
|256K swap|6533|1799.99|261.74|20.66|267.55|
|1M 全显存|2476|—|1262.95|12.02|1272.93|
|1M swap|4796|2843.84|1276.58|14.13|1285.07|

同卷 8/8，解码 ID 一致。1M 归还 2650 坐标槽 + 1532 工作槽，切换时间已计入预填充。对二期 SSD 追回 225.08 s。对同版全显存解码 +17.56%，预填充 +1.08%，首轮仍慢 12.14 s，20% 目标未达。

### 4. Near-layer projection / 近邻预测（启动）

只用 prompts_100.json 拟合与选型。盲测只用于冻结后的端到端验收。目标为不增图段、同步点、无主机节点，预测只读中转区。

#### 4a. Calibration data / 隔离采集

prompts_100.json SHA256 6af5acb60ad9fab482c8803b4099acd18cce171021f6c8f42471fd512b2837cf，100 个不同标题、100 条不同文本，英文 WikiText-103 与中文维基交替。按原始序号 [0,70)、[70,84)、[84,100) 整篇分开，各自拼接独立进程，Strata GGUF tokenizer 为 88595 / 18708 / 16991 词。未读取考卷训练。采集源为前 1/2 层 GDN 后 FFN 路由输入 mixed_bf，监督为目标层 q_proj 的 RMSNorm 前输出。另存验证、测试的真实旋转后 Q、池化 K、cos/sin 供重放。第一层没有 -4 对照，按 11 层单列。初次启动碰到链接未结束，未产出数据，重新启动采集。

#### 4b. Paired activations / 采集完成

三进程分别完成 88595、18708、16991 行，Q2_0 SVD 预填充。验证集抽查第 3/47 层：归一化前 Q 通过 FP32 数学重放后，与实际旋转后 Q 的余弦均 1.0，Top-512 重合 100% / 99.9985%。浮点归约顺序及相等分数排序可能引起边界差别。没有把重放精度当成预测精度。原始激活仅临时保存。

#### 4c. Notification / 分段图通知门禁

投影在目标前一或两层 FFN 路由前读取 mixed_，原生 BF16 GEMV、目标层 q_norm 和 RoPE、已完成历史池的块评分与选择。预测位图独立 D2H 后，同流 GPU 单线程发布映射字。每段复用常驻工作线程，CPU 门铃服务照旧；真实位图返回前允许 IOCP 并发读，真实需求在修改映射前与线程交接。没有增加图切分、host node 或 cudaStreamSynchronize。原索引器独立重算。模拟误猜的独立门禁 24 次发布、5868 个预读、4428 有用，9,584,640 个有限输出逐位相同。该门禁使用人工预测 ID，只检验并发与数据路径。

#### 4d. Frozen weights / 离线留出结果

Spark GB10 + CuPy。按层以 mean(diag(XᵀX)) 乘 0.001/0.01/0.1/1 做岭正则，各自验证集末 256 位置选 λ，再做 100 步逐头归一化余弦微调。按验证集 Top-512 决定起跳和方法，之后冻结，未按测试分重选。12 个 2560×512，BF16 文件 31457292 B（含 12 字节距离），SHA256 9f3ee32606aa04c558bfa66c386105fdf9dfb68a996c2fdc1f7459d424575fee。39/47 层提前两层，余下提前一层；6 层 Ridge、6 层 cosine。

|测试末 256 个连续位置|旋转后逐头 cosine|完整块 Top-512 %|冷启动召回 %|有效率 %|
|---|---:|---:|---:|---:|
|原权重 −4（11 层）|0.7871|72.22|58.76|27.48|
|原权重 −2|0.7435|52.92|49.47|7.31|
|原权重 −1|0.8062|55.88|50.68|8.34|
|Ridge −2|0.9388|76.50|59.49|38.14|
|Cosine −2|0.9398|76.63|60.40|37.92|
|Ridge −1|0.9562|79.40|63.97|44.46|
|Cosine −1|0.9570|79.46|64.66|44.07|
|冻结逐层选择|0.9555|79.46|63.86|44.46|

−4 输入是前一 QSA 的 attention mixed，近邻为 GDN 后 FFN mixed，不能把差异只归因于距离。16,991 词历史在 512 MiB 预热池里没有冷缺页，召回与有效率均未定义。表中另做空池起步、仅真实需求填池的 512 MiB 回放，冻结版 9346/14634 个冷缺页、预读 21022。离线为数学重放，不等于 1M 硬件命中。详见 validation.json、heldout.json。

#### 4e. Hardware gates / 冻结版验收

BF16 投影逐张 FP64 检查 PᵀP，12 张最小特征值均大于 3.85e−5，列秩 512。Windows 与 Spark 文件 SHA 一致。冻结版独立数据通道门禁见 lens-gate.txt。8K 6 MiB 强制缺页冒烟，开投影与全显存同卷 8/8，120 IDs 全等。13 段 + 单独 commit，1440 次发布，32 次在真实需求处理前已完成；预读 437953，用上 329833。6.17 vs 全显存 22.63 tok/s，故意挤空热池，只验链路。

#### 4f. Matched runs / 同版 Q2_0 验收

后台预测只用于 lens 组。A=swap，B=lens，C=capture。相同程序按 A→B→C 顺序串测，每档每组一次，256K/1M 分别 256/512 MiB。首轮总耗时包含切换，不含启动。以下已验收的输出均 8/8、120 IDs 与同档 A 全等。prefetch precision=useful/issued，冷召回=useful/demand misses，early 是 host 到达真实掩码处理入口时 worker 已完成的次数，非逐页命中率。

|运行|专家槽|专家命中 %|切换 ms|预填充 s|解码 tok/s|首轮 s|冷缺页|预读/有用|召回/有效 %|early|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
|jlswap|6533|43.9|1895.37|261.76|20.192|267.70|37371|—|—|—|
|jllens|6510|43.7|1767.50|263.55|14.557|271.79|37043|57600/5823|15.72/10.11|453/1440|
|jlcapture|6034|41.5|—|260.60|20.806|266.37|—|—|—|—|
|jl1mswap|4796|36.7|2709.39|1279.31|14.505|1287.59|53092|—|—|—|
|jl1mlens|4773|36.6|2827.47|1280.05|10.009|1292.04|52752|90532/6941|13.16/7.67|600/1440|
|jl1mcapture|2476|23.7|—|1265.14|11.052|1276.00|—|—|—|—|

#### 4g. Decision / 工程裁决

冻结引擎 7287c4c7722aefdcd111f8890fdbc502c6ff5165f987c5e94c74556b7c9b0583，详见 experiments/svd-nvme/lens-results.json。256K、1M 开投影分别比关投影慢 27.91%、31.00%，解码坐标读取 37371→88820、53092→136343 扇区，放大 2.38× / 2.57×。两档各少 23 个专家槽。1M 只有 600/1440 次 worker 在真实掩码处理入口前完成；部分晚到会使 host 在取真实缺页前等待。投影、扫描、IO、工作线程和专家槽变化没有分别计时，不能把总差值全归因于一项。

离线 79.46% 是完整块重合率。预热后真正要预测的是未驻留的少数块，且训练来自短维基的 prefill，线上为长文生成。数据支持当前组合不值得默认开，不足以单独证明长度外推或层距是唯一原因。1M 关预取比同轮全显存解码快 31.24%，首轮多 11.59 s。本轮全显存仅 11.05，前三轮读数不同，别把一次增幅当稳定承诺。保留 swap + 13 段图，预测 opt-in。Windows 已清理 21,405,617,932 B 本阶段临时激活与夹具，KV 目录为空，保留测试回执和冻结矩阵，未改旧归档。

### 2026-12-14 — v0.1 → v0.2 / opt-in Windows CUDA + HIP FlashKV

Annotated v0.1 pins dc5f846e7 (391 期，CUDA + RDNA 3/4，全显存主 KV)。06bf3b993 合并 fd108851d，保留原有 gfx11/gfx12 Wave32 布局。一键默认仍为全显存 SVD-INT8；Windows CUDA 可用 `run-1m-16g.bat --kv-ssd` 或 `--kv-ssd "D:\Strata Cache" --kv-svd-ssd-mib 512`。原生 serve 加 `--kv-svd-ssd DIR` 默认启用 13 段图、4096 阈值分时复用、512 MiB 热池，不预取。此时仅 CUDA 开放，HIP 支持见下。Windows 首次安装依赖后等待新解释器执行完毕再向调用者返回。

两台 Windows 使用隔离目录完整构建 strata 与 strata-device。RTX 5090：独立强制淘汰与恢复门禁 9,584,640 个有限值逐位一致；默认与 SSD（6 MiB 强制缺页，无额外 swap 参数）8K 均 8/8，8126 词前缀复用，首问/追问各 120 IDs 一致。根入口用 --engine 指向本次全量构建，验证无开关、自定义带空格路径 384 MiB、裸 --kv-ssd 的 512 MiB 服务，HTTP 200 / SERVICE_OK。RX 9070 XT：合并版 gfx1100+gfx1201 双架构 SVD 测试四项通过，最大绝对误差 0.0014711483，合成 1M 抽样 0.000576972961（限 0.005）。未重跑完整 1M 模型长卷或 RX 7900 真卡。临时构建与缓存已清理。

#### Windows HIP FlashKV / 53f5c2cc1

基点 06bf3b993。复用 Windows 无缓冲文件、IOCP、12 层共享时钟池、4096 新增词阈值、显存借槽和 13 段图。FlashKV 调用改用 HIP 名称，CUDA 由 kv_svd_backend.cuh 映射。VirtualAlloc 对齐的中转区用 hipHostRegister，掩码用 hipHostMalloc，图按 ThreadLocal 捕获。该次提交先放行 Windows HIP 分段图主路径，后续补测见下。默认全显存不变。HIP 封存仍逐层逐侧进行。

RX 9070 XT，15.9 GiB Wave32、48 GB RAM，Windows 11，ROCm 10.2.0a20260930。HIP gfx1100+gfx1201 双架构独立门禁：借区抹写、顺序恢复三段、强制淘汰、冷热图回放，9,584,640 个有限浮点输出逐位相同。gfx1100 离线编译；实机只跑 gfx1201。门禁 SHA256 8a820d00af89be40397e862784412db9c0b176fc1e4334928a88bc9846101772。

gfx1201 引擎 SHA256 2747464cdf2bd05492a2647793eedbb2b2a6060938ba5f11729bde5fd444c9bb。8K 强制缺页（6 MiB），首问和追问各 120 IDs 与全显存相同。扩容到 20480、8 MiB 后追加 4095 词留池，4096 词回读 50429952 B 用时 16.841 ms，续答 60 IDs 相同。

合并版 CUDA sm_120 对照引擎 SHA256 88ee8d9194913f45026d3178bb384f1294df631861d8d0f95e99c71241963e41，门禁 b981d9c29e3e909ba8e322ec3177f92ef14e2d0f2293fa667d08e00d5131f1c5。RTX 5090 重编后 9,584,640 值 0-bit diff，8K 全显存与 6 MiB SSD 8/8，首问和追问 120+120 IDs 相同。AMD 从根 run-1m-16g.bat（--backend hip --kv-ssd，--engine 指向本次隔离构建并打包的 strata.exe）验证默认 512 MiB、HTTP 200 / SERVICE_OK。服务测试的自适应 RAM 预算不用于计时对照。

#### 物理 16 GB 对照 / RX 9070 XT, 2026-12-14

原生 Windows，无桌面会话。相同 HIP 二进制、Q2_0、S=4096、r=143、YaRN 4×、15 workers、RAM 专家 20 GiB，常规显存余量 512 MiB（未模拟扣除 16 GiB）。每档全显存先跑，随后 SSD，各一次。独立 GEN 0 → 显式 SEAL → 66 词提问，复用 262078 / 1048510 个文档词元；四组均 8/8，120 输出 IDs 逐一相同。切换列为借槽归还和普通 scratch 合并回填，已含在预填充；首轮 = 预填充（含 SEAL 和问题）+ 解码，排除启动。原始结果见 experiments/svd-nvme/hip-results.json 的 runs.*.receipt，另有协议墙钟和计数器原文。

|输入 / KV|专家槽|专家 GiB|专家命中|切换 ms|预填充 s|解码 tok/s|首轮 s|解码热池命中|解码读取 4 KiB 扇区|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|256K 全显存|7094|9.133|54.7%|—|395.59|42.623|398.41|—|—|
|256K SSD 256 MiB|7568|9.743|57.4%|621.100|397.69|31.562|401.49|93.23%|37268|
|1M 全显存|3690|4.751|36.9%|—|1959.81|28.597|1964.00|—|—|
|1M SSD 512 MiB|5999|7.723|50.1%|1168.249|1985.25|23.308|1990.40|90.75%|52847|

专家命中沿用引擎 decode expert cache hit rate 的 lookups 分母，GPU 经 PCIe 直接读取的路由另计。按表序分别为 26764/48903、27989/48789、18058/48947、24791/49499。热池命中为每次注意力调用去重后按扇区累计。文档 KV 读盘均为 0，SSD 组在 66 词问题阶段另读 25112 / 37887 个扇区。解码坐标读量为 145.58 / 206.43 MiB，不含专家、词表和预填充写盘。

本轮 256K / 1M 多出 474 / 2309 槽，解码却慢 25.95% / 18.50%，首轮多 3.08 / 26.40 s。1M 的 2.97 GiB 专家显存收益不足以抵消分段与 I/O 等额外成本。未单独测量各项开销。不能把 5090 模拟预算的正收益外推到物理 16 GB AMD。保持默认全显存，FlashKV 按需选择。两机本次隔离构建、临时 KV 和长测任务已清理。

#### Windows HIP / 冻结投影、全显存关图和同机 NVMe

在同一台 RX 9070 XT 上用同版代码补测，保留上表为 53f5c2cc1 的对照。新引擎 SHA256 7f4fb5c04feaa9908a88eae8d0dc62c92e587c56e06ecfdf188c2392ff411ce8。沿用第四阶段冻结矩阵 9f3ee32606aa04c558bfa66c386105fdf9dfb68a996c2fdc1f7459d424575fee。WDDM 通知字使用 hipHostMallocMapped | hipHostMallocCoherent，图内系统栅栏发布、常驻线程读取；独立误猜门禁 24 次发布，5868 预读 / 4428 有用，9584640 个浮点值 0-bit diff。

同机缓存盘 io.cpp：1 GiB 普通文件，NO_BUFFERING + OVERLAPPED + IOCP，4 KiB 随机读并检查页号。p50/p95 为整批时间，摊销时间非单请求延迟。

|QD|p50 μs|p95 μs|摊销 μs/页|IOPS|MiB/s|
|---|---:|---:|---:|---:|---:|
|1|65.20|77.30|73.305|13642|53.29|
|8|103.90|142.20|13.935|71761|280.32|
|32|251.90|308.20|8.345|119837|468.11|
|64|451.40|501.20|7.108|140683|549.54|

8K 6 MiB 强制缺页、全显存开图与全显存关图三组均 8/8；首问和追问各 120 IDs 完全一致。投影组 2880 次发布，热池命中为 0，人工压力档不可替代长文数据。256K 关图全显存 7095 槽，39.353 tok/s，较原 7094 槽 42.623 tok/s 慢 7.67%，每词多 1.949 ms。关图保留 CPU 专家门铃，日志为 graph=off, SSD=0。这里零读盘只指 KV，专家仍可能从磁盘读。开图基线来自前一构建，各一次，差值包含提交线程和系统波动，不能拆为纯发核时间。

|RX 9070 XT 新增项|专家槽|专家 GiB|专家命中|切换 ms|预填充 s|解码 tok/s|首轮 s|解码热池命中|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|256K 全显存关图|7095|9.135|55.2%|—|393.22|39.353|396.27|—|
|256K 投影 256 MiB|7546|9.715|56.7%|624.110|399.10|28.221|403.35|93.16%|
|1M 投影 512 MiB|5977|7.695|49.8%|1323.356|1983.34|18.442|1989.85|90.72%|

|解码阶段|需求冷缺页|预读|用上|冷召回|有效率|early|读盘扇区|
|---|---:|---:|---:|---:|---:|---:|---:|
|256K|37659|57568|5930|15.75%|10.30%|1348/1440|89297|
|1M|53023|94326|6847|12.91%|7.26%|1422/1440|140502|

均为同一新二进制，15 workers、20 GiB RAM 专家预算、512 MiB 显存预留、显式 SEAL 后提问 66 词。与上一组档案逐项核对考卷哈希和全部 120 个 ID，均 8/8。early 计真实需求入口前 worker 已完成的层调用，含当次无需预读的情况；不代表读回的页有用。扇区数 = 需求冷缺页 + 预读 − 用上，仅计解码 KV 的 4 KiB 读量。相较前一构建无预取的 31.562 / 23.308 tok/s，投影分别慢 10.59% / 20.88%，扇区读量为 2.40 / 2.66 倍。两档均少了 22 个专家槽。1M 首轮总时长少 0.55 秒，预填充波动足以掩盖 120 词解码差距。单轮跨构建对照，保持预取默认关闭。原始记录在 experiments/svd-nvme/hip-results.json 的 lens_campaign 与 hip-io-results.txt。

## 2026-12-15 · v0.2 DIRECT 与可选 INT8 索引（401 期）

从本地实验分支 `65dd9749e` 提取两项改动。Windows CUDA/HIP 的 `--kv-ssd` 默认使用 DIRECT。单步需求位图在共享内存汇总，直接写入映射的主机缓冲区。利用原有图段同步后，install 从注册的主机暂存区直接读取缺页。批量路径沿用拷贝，超过 32 KiB 的位图也回退到拷贝。预取仍默认关闭。

`.\run-1m-16g.bat` 保持全显存 KV 和 FP32 索引。加 `--idx-int8` 可量化已完成的索引键，也可用 `.\run-1m-16g.bat --kv-ssd --idx-int8`。每块 128 个有符号字节和一个 FP32 尺度，预填充复用 SVD 共享缓冲区逐层展开，解码直接读压缩行。1M 容量下 12 层从 1,611,411,456 B 降至 415,442,016 B，共享区增量 83,163,136 B，净省 1.036 GiB。旧版投影预取只支持 FP32 索引。

RX 9070 XT 真 16 GiB，Q2_0，4K 分段，r=143，显存预留 512 MiB，RAM 专家 20 GiB，显式 SEAL 后追问。各项一次，箭头表示 FP32 到 INT8。两组 SSD 均启用 DIRECT。全显存 FP32 的预填充含末段审计。

| 长度 | KV | 预填充 s | 解码 tok/s | 专家槽 | 解码命中率 |
|---|---|---:|---:|---:|---:|
| 256K | 显存 | 397.34 → 394.03 | 42.60 → 43.96 | 7094 → 7296 | 54.8 → 55.5% |
| 256K | SSD | 399.02 → 395.42 | 34.28 → 35.16 | 7568 → 7770 | 57.3 → 58.0% |
| 1M | 显存 | 1972.19 → 1933.89 | 28.70 → **31.99** | 3691 → 4495 | 37.9 → 40.7% |
| 1M | SSD | 1985.45 → 1960.32 | 24.93 → **28.56** | 5999 → 6805 | 50.1 → 56.0% |

八组全部 8/8，同档 120 个输出 ID 一致。每档抽查末段 12 层各 16 个查询，去掉三个强制尾部词元后，Top-512 重合分别为 97487/98304、97380/98304。量化与点积归约次序都会改变选块，不能承诺无损。原始数据见 [索引实验](experiments/svd-nvme/idx-results.json) 的 `audit/*-resident` 和 `idx/*`，以及[通宵实验](experiments/svd-nvme/night-results.json) 的 `plain/*-ssd`。神经探针、CPU 预测和训练代码留在本地实验分支。预取的额外收益尚未证实稳定。

主干发布复验：Windows RTX 5090（sm_120）、RX 9070 XT（gfx1201，双目标含 gfx1100）和 Linux Spark（sm_121）完整编译通过。三卡 idx_gate 各 4099 行，最大打分差 7.6294e-6。Windows 两卡均确认默认 DIRECT 生效，FlashKV 与驻留路径逐位比较 9,584,640 个有限浮点数，0-bit diff。这个门禁检验存储路径，未要求 INT8 与 FP32 索引逐位一致。两台 Windows 主机的 BAT 默认、单独 INT8、SSD 加 INT8、带空格自选目录及 384 MiB 热池均经 --prepare-only 核对实际 server.json。两卡又分别跑了 8K 全显存与 SSD 的 INT8 索引实机回归，均 8/8，首答与追问各 120 个 ID 在两种 KV 路径间一致。原 SVD 7 项与 AMD setup 60 项通过。上表为夜测原始回执，主干复验未重跑长卷。RDNA 3 仅编译验证。

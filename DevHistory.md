# Development history / 开发记录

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

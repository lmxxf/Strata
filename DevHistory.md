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

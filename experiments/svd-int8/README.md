# SVD INT8 campaign

Status: original HIP campaign completed; see `results/svd-int8`. The matched CUDA
campaign and its status are documented in `experiments/cuda5090` and `DevHistory.md`.

`reference.py` is a CPU numerical oracle, not an inference fallback. Production must
retain the QSA indexer and avoid reconstructing selected historical K/V vectors.
Run its contracts with `python3 tests/svd-int8/test_reference.py` (NumPy required).

Acceptance: same-day original INT8 allocation at 256K/512K/1M, paired short blind QA,
then 256K/512K/1M exact eight-position retrieval. Save input token counts, raw outputs,
first-token distributions, elapsed times, allocation categories, expert slots and
system memory. Native and YaRN controls must use identical inputs.

## Current implementation limits

Build with `-DSTRATA_ENABLE_SVD_INT8=ON` on CUDA or HIP. The default build and default KV
format retain the original path. Runtime: `--kv svd-int8 --kv-svd-budget 0.16 --kv-svd-balance`.
Only 24-query/2-KV-head/256-dim resident main-cache geometry is implemented.
Speculation, multi-sequence batching, elastic KV and KV offload are rejected.
The live same-prefix continuation remains available; serialized snapshots do not.
The initial sparse attention kernel uses SIMT, not a claimed WMMA implementation.

Exact tails are FP16, matching upstream Strata. Full segments are sealed only after
all causal queries in that segment finish. YaRN uses upstream's rotary-component
magnitude convention; it is not the previous 27B engine's whole-logit convention.

### Blind protocol

`make_inputs.py --gguf MODEL --tokens 1048576 --output INPUT_DIR` writes generated
large inputs outside version control. The document contains 1048510 tokens and the
question/chat suffix 66. Fully completed blocks seal before the question; the 4030
remaining document tokens are explicitly sealed by `SEAL` before the question. Send `GEN 0 prefill=1 <document IDs>,<sentinel>`
first: upstream's prefill-only command consumes all but the final sentinel. Send `SEAL` after DONE and require `SEALED <document length>`. Only
then send `GEN 192 temperature=0 <document IDs>,<question IDs>`. Require the
second command's cached-prefix count to equal the document length. Each result records the seal boundary and elapsed seal time; incomplete runs cannot be scored as successful.

`memory_plan.py` prints theoretical storage, never measured allocation.
`guarded-job.ps1` launches a command file and records RAM/process/GPU counters.
Windows GPU counters can be inconsistent (DWM reported more than physical VRAM
at initial inventory); engine allocation categories and DXGI budget must accompany
them. Do not present raw counter sums as actual device memory usage.

Current optimization gates and matched measurements are in
[`../svd-fast/`](../svd-fast/README.md). This directory preserves the historical
scalar-kernel `<1e-6` gate and original experiment records. The new half-input
matrix path has a separately declared tolerance and additional model/shape tests;
do not relabel historical measurements with the new acceptance criterion.

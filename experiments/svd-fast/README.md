# SVD-INT8 optimization and explicitly authorized segment variants

Authoritative source is this checkout. No article edits and no push are part of this
work. The original measured implementation remains in `results/cuda5090` and
`results/svd-int8`; this campaign writes `results/svd-fast`.

## Fixed model protocol

The 23 original exam hashes are pinned in `../cuda5090/exam_hashes.json`. Every
model run uses the original model/pack/profile, 4096-token prefill, 15 workers,
20 GiB RAM expert budget, 512 MiB GPU reserve, rank 143 at the 16% packed-history
budget, YaRN 4x, temperature zero and 192 generated-token ceiling. No drafting,
KVA, route prior, tail skip or adaptive expert swaps. `run_protocol.py` explicitly
seals the document before sending the question and checks prefix reuse.

The 4K/32K labels are document lengths; the long labels are total input lengths.
Timing includes strict document SEAL; startup is separate. All failed short
answers remain failures under the original scorer.

## Implementations and scope

- Persistent BLAS/solver handles and workspaces; half-input, FP32-accumulation GEMMs.
- CUDA seals the 24 K/V Gram matrices of twelve layers together at the end of a
  prefill chunk. HIP preserves the same ordering using sequential solver calls.
- Matrix-unit attention with bounded query workspaces. Two-pass sparse scores and
  probabilities avoid a large FP32 per-segment latent intermediate. A compact
  query/segment path is separately gated; it is not universally faster.
- The matrix fast paths target rank143; other rank budgets retain the scalar fallback and have no equivalent speed claim.
- The indexer stays FP32. No full historical K/V table is reconstructed.
- Near-zero eigenvalues use a relative balancing floor. Multiplying the basis by
  the gain and dividing coordinates by the same gain preserves their unquantized
  product; this prevents half-projection residuals from dominating row quantization.
- `STRATA_SVD_SEGMENT` is an explicit CMake variant: 4096 (default), 8192 or 16384.
  Prefill remains 4096. Rank calculation deliberately keeps the 4096 reference, so
  the 16% preset always retains rank143. Larger segments pack coordinates by logical
  token row, reserve a partial-seal basis when budget allows, and check actual
  packed-history allocation against the budget. Exact FP16 tail and workspaces
  are separately accounted for, not hidden in the 16% claim.

The user explicitly authorized the 8K/16K compression-segment experiments after
reviewing the 4K result. They change the approximation, and must be reported as
algorithm variants rather than a pure implementation speedup.

## Evidence and execution

- `kernel-test/` and `hip-test/`: CPU packed-factor oracle, graph replay, consecutive
  partial seals, tiny-capacity/constant-value regression, and full 4096-query / 1M
  synthetic attention. First, middle and last large-query outputs also compare to
  the original floating kernel. FP16-path tolerance is max absolute error 0.005;
  this does not claim original-KV losslessness or the previous 1e-6 contract.
- `run-engine-build.ps1`, `run-hip-engine-build.ps1`: task-specific durable builds.
- `run-trial.ps1` / `run-hip-trial.ps1`: original exams under the GPU guardian.
- `variant_driver.py`, `start-variants.ps1`: separate 8K/16K builds, gates and 1M runs.
  Finishes CPU builds before GPU performance tests.
- `snapshot.py`: deployed source archive and executable hash for each measured set.
- `policy_probes.py`: explicitly separate CPU-dispatch diagnostic. It changes no
  worker count and is not used as a formal speedup result.
- `collect.py`: full raw bundle excluding binaries. Executables and large inputs
  remain on the target at indexed paths.
- `audit_results.py`: independent scoring, exam hashes, fixed CLI, rank, budget,
  strict SEAL and complete-4096-token PP deltas.
- `finalize_set.py`: raw model records, filtered memory samples, memory CSV and audit.
- `write_report.py`: tables generated from audited records.

The Windows lab assets are already present under `C:/Strata-Lab`. CUDA source is
`C:/Strata-Lab/Strata`; HIP source is `C:/Strata-Lab/Strata-svd`. Always edit locally,
then copy source to the target. Never run concurrent GPU measurements. Check both
process exit and actual child-process cleanup after cancelling a diagnostic.

Root launchers accept `--svd-segment 8192` or `--svd-segment 16384` explicitly;
the default remains 4096. The tested deployment path and final measured limits
are in `../../results/svd-fast/REPORT.md`.

## Accounting cautions found by measurement

The old AMD 1M process budget was 12033 MiB; the new run received 15419 MiB from
Windows. Expert slots consequently differ (1629 versus 3699). Same CLI does not
make this a pure kernel-only comparison. CUDA's observed PCIe link is Gen4 x4;
whole-system CUDA/AMD comparisons also include CPU, RAM and backend-policy changes.

CUDA MemGetInfo is a native device snapshot. On Windows HIP, the compatibility layer additionally subtracts WDDM-withheld budget from free memory, so total-minus-free is a budget-adjusted counter rather than raw model allocation. Windows dedicated
process GPU memory and system RAM are sampled separately. Original unfiltered
samples are retained in the hash-indexed raw bundle; committed samples omit
unrelated process identities. Neither sampled counters nor three snapshots are
claimed to be a continuous allocator high-water mark.

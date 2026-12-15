# SVD-FlashKV / Windows CUDA and HIP

## v0.2 — DIRECT and optional INT8 QSA index keys

Windows CUDA and HIP use direct decode mask publication and direct reads from registered staging by default with `--kv-ssd`. Prediction stays off. Use `--idx-int8` for symmetric per-block quantization on native SVD serve. It keeps the three-row raw tail and spare in FP32. The existing experimental lens requires FP32 keys.

```powershell
.\run-1m-16g.bat
.\run-1m-16g.bat --idx-int8
.\run-1m-16g.bat --kv-ssd
.\run-1m-16g.bat --kv-ssd --idx-int8
```

RX 9070 XT, physical 16 GiB, 512 MiB VRAM reserve, 20 GiB RAM expert budget, one run each. Both SSD rows use DIRECT. Each pair below is FP32 → INT8.

| Context | KV | Prefill (s) | Decode (tok/s) | Expert slots | Decode expert hit rate |
|---|---|---:|---:|---:|---:|
| 256K | Resident | 397.34 → 394.03 | 42.60 → 43.96 | 7094 → 7296 | 54.8 → 55.5% |
| 256K | SSD | 399.02 → 395.42 | 34.28 → 35.16 | 7568 → 7770 | 57.3 → 58.0% |
| 1M | Resident | 1972.19 → 1933.89 | 28.70 → **31.99** | 3691 → 4495 | 37.9 → 40.7% |
| 1M | SSD | 1985.45 → 1960.32 | 24.93 → **28.56** | 5999 → 6805 | 50.1 → 56.0% |

Use [idx-results.json](idx-results.json) keys `audit/*-resident` and `idx/*`, plus [night-results.json](night-results.json) keys `plain/*-ssd`. Other night entries are research controls from the experimental branch. Older [HIP results](hip-results.json) predate DIRECT. All eight runs scored 8/8 with the same 120 output IDs per context. The FP32 resident prefill includes a near-capacity audit (`STRATA_IDX8_CHECK=1`, 4096-token segments). For each of 12 layers it compares 16 queries, dropping three mandatory tail cells. Top-512 overlap was 97,487/98,304 at 256K and 97,380/98,304 at 1M. The comparison includes differences in dot-product reduction order. Output agreement does not imply bitwise-equivalent attention.

From an isolated checkout below the Windows lab directory, use the packaged HIP engine with its matching ROCm DLLs and kernel archives. The existing svd-inputs and Strata-data live beside the checkout. The runner creates a new output folder per case, writes guard and engine logs, and fails on token mismatch.

    python experiments/svd-nvme/hip_bench.py --engine dist/strata-windows-x64-hip/strata.exe 8k threshold 256k 1m
    python experiments/svd-nvme/hip_bench.py --engine dist/strata-windows-x64-hip/strata.exe --idx-int8 --output hip-idx 256k 1m
    python experiments/svd-nvme/report.py hip-results 256k-resident 256k-ssd 1m-resident 1m-ssd

The remainder describes the earlier CUDA campaigns.

The default launcher keeps KV on GPU. Add `--kv-ssd [DIR]` to the Windows CUDA or HIP launcher or `--kv-svd-ssd DIR` to the native engine to enable the 13-piece graph with time sharing. The engine defaults to 512 MiB and no prediction. The phase tables below are historical; the original phase-2 pieces mode predates automatic time sharing. Use the experiment branch commit `fd108851d` to reproduce that historical no-swap control.

Use a separate Windows lab checkout under C:\Strata-Lab, e.g. build-svd-nvme.
The existing Q2_0 pack, cuda-plan.json, svd-inputs and Python environment are read in place.
Create C:\Strata-Lab\nvme-kv-cache on a local SSD first. Only the coordinate
file bypasses Windows file caching. Other model files use their existing policies.

From the checkout with the lab Python on PATH, run one command at a time:

    python experiments/svd-nvme/build.py
    python experiments/svd-nvme/build.py cl /EHsc /O2 /std:c++17 experiments/svd-nvme/io.cpp
    io.exe ..\nvme-kv-cache
    python experiments/svd-nvme/build.py nvcc --use-local-env -std=c++17 -arch=sm_120 -Iengine/include -O2 experiments/svd-nvme/gate.cu engine/src/kernels/cuda/kv_svd.cu -lcublas -lcusolver -o gate.exe
    python experiments/svd-nvme/build.py gate.exe ..\nvme-kv-cache
    python experiments/svd-nvme/bench.py pc:testpieces pc:testcapture
    python experiments/svd-nvme/bench.py pc:pieces
    python experiments/svd-nvme/bench.py pc:1mcapture pc:1mpieces
    python experiments/svd-nvme/report.py . pctestcapture pctestpieces pcpieces pc1mcapture pc1mpieces

Each case creates a new directory and refuses overwrite. FLASH_EXE can select a
specific executable. pc: prefixes output directories to keep old runs intact.
The 8K SSD test forces misses with a 6 MiB cache. Use 256 MiB at 256K and
512 MiB at 1M. All three sizes use 192 output budget, 20 GiB resident experts,
16896 MiB reserve (budget proxy only), YaRN 4x, S=4096 and r=143.
Phase-one modes capture, eager, ssd and predict remain available.

## Design and caveats

* Single process, serial layers, one native CUDA session. --kv-svd-ssd DIR
  uses 13 graphs for the single-token verifier plus the original commit graph.
  After serving each preceding group of experts the host waits once for the
  next index mask and queues misses before the next graph. No host nodes.
  A layer-local device map is patched by installs, with slot and sector in
  the padding of each uploaded sector. On all hits there is no upload.
  Windows HIP supports --no-capture for the full-VRAM control only.
  --kv-svd-lens FILE keeps all 13 graphs and uses the existing CPU expert pool.
  The older --kv-svd-ssd-prefetch 1 eager predictor remains CUDA-only.
* --kv-svd-ssd-mib 256 is one 65536-slot second-chance clock, all layers.
  Capacity must cover a layer's worst-case union of selected sectors, including
  padding. For 1M + 512 use at least 344 MiB (choose 512). Persistent basis and
  FP16 tail remain on GPU. The original main_capacity_bytes log is logical.
  Additional device storage includes 32 MiB upload scratch, segment quantization
  buffers, slot indices and bitsets. Pinned IO staging is 39149568 bytes plus
  the small sector mask. GPU selection marks sector IDs, CPU scans sorted bits,
  protects all hits before replacing slots, GPU scatters SoA and remaps rows.
* Each layer segment has 342 4 KiB sectors. A sector holds 12 codes per side
  (12 x 143 bytes each side) plus both arrays of 12 half scales. Padding is zero.
  Partial SEAL starts its own subsequent segment. One disk operation can serve
  adjacent selected pages but a single page still costs a whole sector.
  Seal warms the pool and waits for D2H before asynchronous write, with one
  outstanding segment write on a persistent worker. Reads use refill up to
  QD64 via overlapped IOCP. Prompt runs merge contiguous sectors up to
  256 KiB without reading any gaps. A prompt batch over 8192 misses must
  drain the shared staging buffer before reusing it; decode fits in one batch.
  A failed transfer aborts the experimental process. Temporary file uses
  CREATE_NEW and DELETE_ON_CLOSE. No persistence across process lifetimes.
* --kv-svd-ssd-prefetch 1 projects the current mixed input through the next QSA
  query weights and norm, scoring its already published index. Decode only.
  Prediction stages missing sectors separately. Only exact requests admit
  sectors. Pending prediction is joined at demand, even for useless reads.
  Hits count unique resident sectors per attention call before staging.
  Actual reads = misses + predicted - useful. Prompt includes the question.
* IO test measures wall time of whole batches of QD reads over a 1 GiB file
  with deterministic random 4 KiB offsets. Amortized service time is not
  per-request latency. No claim of cold controller cache or peak drive speed.

## RTX 5090 Windows 11, 2026-12-13, first pass

All runs have prompt SHA256 6baafbc83515faee81e32575379b061d4710dcf19058a151b81c712b369c2dfb,
262078 cached document tokens + 66 question tokens, 8/8, identical 120 output IDs.
Same Q2_0 protocol, capture and eager used binary 401a52fb, both SSD runs
715ef0a4 after changing IOCP concurrency from 1 to 64. The first SSD attempt
timed out on layer 3 and is excluded. One sample each, automatic expert slots,
some background CUDA compilation during the campaign. No significance claim.

|Mode|Slots|Expert GiB|Expert decode hit|Prefill s|Prefill tok/s|Decode tok/s|
|---|---:|---:|---:|---:|---:|---:|
|capture|5795|7.46|39.8%|269.37|973.17|20.56|
|eager|5820|7.49|39.7%|261.44|1002.69|13.75|
|ssd|6379|8.21|43.1%|368.31|711.74|9.43|
|predict|6398|8.24|43.1%|375.16|698.74|9.75|

SSD decode demand hits 93.44% / 93.38%, physical requests 36173 / 126484.
11262 useful out of 101251 prefetches, covering 30.86% of demand misses.
Prompt hit rate 9.89% in both runs. Keep prefetch off. At 256K the extra
expert slots did not offset the eager path and SSD cost. No extrapolation to 1M.

## Phase 2 — piecewise graph, 2026-12-13

Windows RTX 5090, same simulated budget, one pass per cell. No prediction.
Phase 2 engine ae69751a2, 8K graph smoke versus full VRAM and the matched
1M pair use the same executable. The 256K baselines above are historical
and slightly different automatic expert allocations apply. No host nodes
were added. The cold/hot gate records mask and attention graphs separately
and compares against full VRAM (9,584,640 finite floats, zero differing bits
across prefill and decode). Each prompt had identical 120 generated IDs
across modes and 8/8. This does not imply identical logits.

|Input / mode|Expert slots|Expert GiB|Expert decode hit|Prefill s|Prefill tok/s|Decode tok/s|
|---|---:|---:|---:|---:|---:|---:|
|256K pieces|6460|8.32|43.2%|273.33|959.06|18.56|
|1M capture|2450|3.15|23.6%|1263.56|829.86|12.07|
|1M pieces|4794|6.17|36.6%|1501.66|698.28|14.68|

256K: +96.87% decode over eager SSD, -9.72% versus full VRAM capture.
Same prompt sector traffic (~27.27 GiB), 94.98 s saved versus eager SSD.
1M: +21.62% decode, +18.84% prefill time. Decode sector hit 90.19%,
prompt 3.41% (89,263,144 reads in 4 KiB units, 340.51 GiB logical traffic).
Demand hits are protected before recycling, so an individual request cannot
evict its own hits. Reuse across 12 layers is poor in prefill. Adjacent reads
are merged; sector count is not IO operation count. These measurements do
not isolate the individual contributions of graph replay, IO and expert mix.
The extra 238.09 s of prefill dwarfs ~1.77 s saved generating 120 tokens.
Linear break-even ~16.2k output tokens is outside this run's 512-token headroom.

## Phase 3 — time-multiplexed coordinates (2026-12-13/14)

Use --kv-svd-swap with --kv svd-int8 --kv-svd-budget 0.16 --kv-svd-balance,
--kv-svd-ssd DIR and --adapt-every 0. Keep prediction off and capture on.
The expert arena keeps its address and maximum allocation. A contiguous
loan below the ordinary scratch suffix temporarily masks expert slots in
the residency table. Seals mirror coordinates into that range and write
segment-major, then layer-major sectors via the existing worker. The hot
pool stays allocated and admits each new segment. On return we drain writes,
flush, refill the exact profile slots, and republish the table. The timer
includes ordinary scratch refill, not just the extra slots. It is included in
prefill. The explicit partial SEAL also flushes before acknowledging.

The new-token count excludes the reused prefix and GEN 0 sentinel. Normal
requests count the last input ID as well. At >=4096 the engine asks for
the loan. Existing sealed history is restored in one sequential pass in
up to 32 MiB batches; the exact tail and bases never move. With insufficient
room for the loan, the original streaming path remains. It still requires
a pool large enough for one layer's selection union. Smaller additions use
the hot pool and only read selected misses. In the split protocol the loan
is already returned for the 66-token question. The zero-read claim applies
only to the cold document's KV coordinates, not experts or the question.

From a clean lab output directory, after building and running gate.exe:

    python experiments/svd-nvme/bench.py tm3:testswap tm3:testcapture
    python experiments/svd-nvme/bench.py tm3:swap tm3:capture
    python experiments/svd-nvme/bench.py tm3:1mswap tm3:1mcapture
    python experiments/svd-nvme/report.py . tm3testcapture tm3testswap tm3capture tm3swap tm31mcapture tm31mswap

One pass per mode, same engine 55e1b36063, RTX 5090, reserve 16896 MiB,
20 GiB RAM experts, YaRN 4x. All six first answers 8/8 with identical 120
IDs per pair. The 8K smoke uses 20480 capacity and an intentionally small
8 MiB pool for boundaries. 256K and 1M pools are 256 and 512 MiB.

|Input / mode|Decode slots|Switch ms|Prefill s|Decode tok/s|First turn s|
|---|---:|---:|---:|---:|---:|
|8K capture|7183|—|15.75|22.78|21.02|
|8K swap|7214|2046.85|15.81|9.92|27.90|
|256K capture|6034|—|258.89|18.79|265.28|
|256K swap|6533|1799.99|261.74|20.66|267.55|
|1M capture|2476|—|1262.95|12.02|1272.93|
|1M swap|4796|2843.84|1276.58|14.13|1285.07|

First turn = timed document + SEAL + question prefill + first answer decode.
Startup and follow-ups excluded. See swap-results.json for protocol wall
times, prompt hashes, first-turn expert hits and transition events. FlashKV
sector counters cover the entire process including follow-ups when present.
8K and 256K follow-ups match (120 IDs). 8K then added 4095 IDs in pool
mode and 4096 in resident mode (3 segments / 50,429,952 bytes restored in
41.916 ms); the next 60 IDs also match. restore-gate.txt covers a deliberate
overwrite of the borrowed range before rehydration and a bitwise comparison.

1M: 2650 slots loaned for coordinates plus 1532 for normal scratch, leaving
614 during the bulk computation. Return restored 4182 slots. The independent
full-VRAM baseline has 2476 decode slots; the paired gain is 2320 slots, 2.99
GiB. Decode +17.56%, prefill time +1.08%, first turn +12.14 s. The previous
phase's 1263.56 s / 12.07 tok/s baseline gives +17.09% decode. No 20%
claim. At these rates a linear break-even estimate (~1097 output tokens)
exceeds the 512-token headroom, and is not a measured long-generation result.

## Phase 4 — near-layer BF16 query projection

Windows CUDA single-session opt-in. --kv-svd-lens FILE requires --kv-svd-swap
and the old eager --kv-svd-ssd-prefetch flag must remain 0. The file is 12
uint8 offsets (1 or 2), then 12 contiguous little-endian BF16 [512,2560]
row-major GEMV weights, i.e. transposed P. The file is loaded before expert
cache sizing. Both scratch and 30 MiB weights count against the same budget.

* Author the corpus once with the sibling jlens-qwen38-27b/prepare_corpus.py
  or use the original prompts_100.json with the SHA in DevHistory.md. Place
  that JSON in jl-data/ in the Windows lab checkout. No exam input is passed
  to calibrate.py. The projection and raw activations are not tracked.
* Run the normal build.py in this directory and copy build/strata.exe to
  build/lens_strata.exe for the collection step. Run the following from the
  checkout, with its Python environment. Use a fresh jl-data directory.

      python experiments/svd-nvme/calibrate.py

* Copy jl-data/{train,val,test} to a temporary directory on Spark. With
  Python 3.12, CuPy 14.2.0 CUDA 13, NumPy 2.5.5, run from checkout root:

      python experiments/svd-nvme/fit.py /tmp/jlens4
      python experiments/svd-nvme/score_lens.py /tmp/jlens4

  fit.py only opens train and val, then freezes projection.bf16. Held-out
  replay scores the final 256 contiguous positions of the separate article
  sequence. FP32 matmuls and stable sorting approximate the engine's block
  reduction and ties. Scores sum ReLU over 4 heads with shared 128-d keys.
  Only previously completed blocks are eligible. Cold512 starts empty and
  admits actual demands only. Warm512 starts populated by seal; the whole
  held-out history fits so neither cold precision nor recall is defined there.
  Raw4 uses the preceding QSA input at 11 positions in the layer stack,
  whereas raw1/raw2 use pre-MoE features after GDN at all 12. Training uses
  prefill activations, not autoregressive answers. No fitting on the exams.
* Copy projection.bf16 to the Windows checkout root, verify SHA, then run
  the gate built above with the additional weights argument. The gate uses
  artificial prediction IDs with deliberate misses and compares actual
  attention outputs bitwise. Matrix prediction is tested by the engine.
  In the lab set FLASH_EXE to the final executable if using a renamed build.

      gate.exe ..\nvme-kv-cache projection.bf16
      python experiments/svd-nvme/bench.py jl:testlens jl:testcapture
      python experiments/svd-nvme/bench.py jl:swap jl:lens jl:capture
      python experiments/svd-nvme/bench.py jl:1mswap jl:1mlens jl:1mcapture
      python experiments/svd-nvme/report.py . jltestcapture jltestlens jlswap jllens jlcapture jl1mswap jl1mlens jl1mcapture

The segment predicts before the adjacent FFN router from mixed_, using
the target's weighted RMSNorm and RoPE. Prediction reads a previous-step
view of the target index. GPU writes a separate D2H mask then publishes
a mapped ready word, armed once before each of the 12 segment launches.
The existing worker filters resident pages and batches IOCP reads to a
separate staging slice. Only the real mask drives admission. A worker join
precedes replacement, so late prediction can stall the demand path.
No extra graph break, host node, or CUDA stream synchronization is needed.
The early counter is a host-side observation at demand entry. It includes
events for which no cold page was predicted. It does not measure GPU time.

### Verdict / single-run measurements

See DevHistory.md and lens-results.json. 256K swap / lens / full VRAM:
20.192 / 14.557 / 20.806 tokens/s. 1M: 14.505 / 10.009 / 11.052.
Real cold-sector recall 15.72% / 13.16%, precision 10.11% / 7.67%.
The validation-selected predictor is disabled by default. It increased
read traffic and reduced throughput on both long workloads. The two
new flags are independent of the legacy eager predictor; leave the legacy
flag at zero. No accuracy or speed extrapolation to other models or GPUs.

### HIP lens controls (v0.2)

Place the frozen Phase 4 weights on the lab host. Keep the original
hip-results.json alongside hip_bench.py for exact baseline comparisons.
Use an empty output directory for the new runs.

    python experiments/svd-nvme/hip_bench.py --engine dist/strata-windows-x64-hip/strata.exe --lens projection.bf16 --output lens-runs 8k 256k 1m

8K runs resident, lens and eager with a follow-up. 256K runs eager and
lens; 1M runs lens. Long runs match the original resident input manifest
and all 120 answer IDs. See lens_campaign in hip-results.json for raw
receipts and engine counters. Early completion includes empty prefetches.
HIP lens throughput was below the prior no-prediction SSD runs at both
lengths. Keep prediction off for normal use. Local 4 KiB randomized IO
measurements are in hip-io-results.txt.

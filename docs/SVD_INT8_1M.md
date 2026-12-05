# Joint-head SVD / 双头联合 SVD 引擎

## Scope / 范围

This experimental CUDA/HIP path targets Qwen3.8-Flash-Next Q2_0 on one GPU.
Windows numerical gates cover RX 9070 XT and RTX 5090; both backends include the
same factorization/quantization/latent-attention source.
The native GGUF weight operators, 36 GDN layers and 12 QSA indexers remain upstream
Strata operators. Only the main attention K/V storage and attention read path change.

这是原生 Windows CUDA/HIP / C++ 实现。专家可分布在 GPU 缓存、系统 RAM 缓存和 SSD；
N-gram 词表保留在 SSD。不是把全部 66.4 GB 权重装入 48 GB RAM。
MTP 文件可自动准备，本预设不启用推测解码。`--spec 2` 是上游原生 pack 的窗口
容量要求；实际每次验证一个词元，没有 MTP 或 prompt-lookup 草稿。

## Storage / 存储

Each completed 4096-token block jointly factors two 256-dimensional KV heads:

    X [4096, 512] ≈ A [4096, r] @ B [r, 512]

K and V have separate factors. Both A and B are physically INT8, each with one
FP16 scale per row. One side's payload is:

    bytes = (4096 + 512) * r + 2 * (4096 + r)
    r = floor((fraction * 2 * 4096 * 512 - 2 * 4096) / (4096 + 512 + 2))

| Nominal budget / 预算 | Rank / 秩 |
|---|---|
| 12.5% | 111 |
| 16% | 143 |
| 18.75% | 168 |

基底和缩放均计入预算。该百分比指完整封存块的 K/V payload，不包括精确尾部、
索引器、RoPE 表、分配器对齐及工作区。容量池按整块向上取整，最后一个短块也占一槽。
`memory_plan.py` 给出静态字节账；运行日志和遥测另行给出实测数据。

The Gram matrix is 512×512 FP32 (1 MiB), but total workspace is larger: it also
contains the current block, factors and eigensolver workspace. Gram products and
eigendecomposition run through cuBLAS/cuSOLVER (CUDA) or hipBLAS/hipSOLVER (HIP)
on the GPU. CUDA SVD Gram products use pedantic FP32 BLAS.
The Windows HIP package must include `solver_lib_gfx1201.kpack`, not just solver DLLs.
CUDA 13 redistributed runtime DLLs may live in `bin/x64`; include that path.

`--kv-svd-balance` transfers singular values from coordinate columns to basis rows:
`(U Σ) Vᵀ = U (Σ Vᵀ)`. This leaves the pre-quantization approximation unchanged and
redistributes row-quantization error. It does not recover discarded directions or
guarantee lower total error. Its model quality is measured separately.

## Causality and attention / 因果边界与注意力

A block seals only after its own causal attention has finished. The unsealed tail
uses exact FP16 values, matching upstream's FP16 KV convention. Bases are immutable.
There is no full-document BF16/FP16 cache and no full-history K/V reconstruction.

`SEAL` closes a document's incomplete final block before any question is sent.
Unused rows are zero-padded for factorization; absolute segment starts ensure that
question tokens go into a new tail even when the document length is not divisible by
4096. Decode graphs read these starts and the sealed count from device memory.

对查询头 h，KV 组是 `g = floor(h / 12)`。只取本组对应的 256 列：

    q_latent = q_h @ B_K[:, 256*g : 256*(g+1)].T
    scores = q_latent @ A_K[selected].T / sqrt(256)
    block_output = (softmax_weights @ A_V[selected]) @ B_V[:, 256*g : 256*(g+1)]

每块的基底不同，因此分别恢复各块的 256 维加权输出，再与精确尾部按全局
log-sum-exp 合流。不能先把不同块的潜坐标相加，再只乘一个基底。
注意力缩放仍为 `1/sqrt(256)`，不是 `1/sqrt(r)`。

The current shared latent attention kernel is SIMT on CUDA and HIP. It is not presented as a WMMA
latent decoder. Upstream's weight GEMMs and eligible long-context indexer scoring
still use their optimized GPU paths. Sparse selection does not make basis-projection
cost disappear; measured end-to-end speed is reported rather than an assumed 8× gain.

Indexer storage remains FP32: at 1M it is about 1.5 GiB. Keeping that code unchanged
preserves its calculation for identical inputs; approximate attention can change
later hidden states, so this is not a claim that every later Top-K list must equal
Full-KV's list. GDN recurrent/conv state payload is 112.21875 MiB for this geometry.

YaRN uses upstream Strata's partial-rotary convention, including its magnitude
correction on rotary components. It is fixed before cache construction. It is not
silently replaced with the previous 27B engine's whole-logit temperature convention.

## Reproduction and measurements / 复现与测量

普通使用从仓库根目录运行 `run-1m-16g.bat` 或 `./run-1m-16g.sh`。
Windows 入口已经实际启动 OpenAI 兼容服务并响应请求。Linux 提供同一 HIP 源码的
自动构建入口，但尚未在 Linux AMD 真机完成本轮验收。

Experiment scripts are under `experiments/svd-int8/`:

- `make_blind_inputs.py`: original ten dense cases, padded to exact document lengths.
- `make_inputs.py`: fixed-seed eight-position retrieval with exact total input length.
- `run_protocol.py`: prefill the document, require `SEALED <length>`, then send the
  question and verify the entire document prefix was reused.
- `run_campaign.py`: serial execution; completed results are preserved when resumed.
- `summarize.py`: original experiment fact scoring, recitation and exact key/value retrieval.
- `memory_report.py`: PID/time-matched process telemetry plus engine allocation records.

The 1M fixture contains 1,048,510 document tokens and 66 question/template tokens.
The engine capacity is 1,049,088 to leave response room. Input counts and hashes are
saved, and the large token files are generated locally rather than committed.

Prefill timing includes the explicit partial seal and question ingest, but excludes
model startup. Decode timing follows the engine's token count, including EOS.
The first-token log-probability records are top-20 values, not a full-vocabulary KL.

系统 RAM 与 GPU 计数来自 Windows 周期采样，进程工作集另记录系统提供的峰值。
采样最大值不冒充毫秒级分配器峰值。payload 分项、专家槽位、运行时可用预算和
Windows 计数分开报告，不把桌面进程计数简单相加当显卡总占用。

The original INT8 1M configuration reached READY under WDDM, with zero expert-cache
slots and zero reported free VRAM. This is not reported as a hard initialization OOM.
A successful initialization is also not substituted for a completed 1M QA run.

## Completed acceptance / 已完成验收

The 1,048,576-token YaRN run scored 8/8 in 168.37 minutes of prefill; Native scored
2/8 in 152.12 minutes and reached the same 192-token output cap. Both processed and
sealed the entire document before the question. Raw outputs, input hashes, allocation
records and sampled telemetry are in `results/svd-int8/`.

The 16% balanced preset scored 10/10 factual cases and 2/2 exact recitations at 4K;
at 32K it scored 9/10 and 1/2. First-answer-token agreement with Full-FP16 was 10/10
at both sizes. These results report the observed lossy-cache tradeoff.

## 2026-12-05 优化实现与门禁口径

旧的 `<1e-6` GPU/CPU 因子参考记录对应当时的标量注意力实现。当前优化版使用
FP16 矩阵输入、FP32 累加，独立门禁预设最大绝对误差为 `0.005`，并增加了连续
部分封存、短容量、常量值以及 1M 大形状首/中/末查询检查。实际误差与模型盲测
必须分别看，不能把数值门禁通过理解为低秩缓存无损。

详见 [优化实测报告](../results/svd-fast/REPORT.md) 和
[当前复现脚本](../experiments/svd-fast/README.md)。旧实验目录保留历史数据与
历史门禁，不用新阈值重新包装旧结果。8K/16K 压缩段是另外授权的算法变体，
预填充仍为 4K、rank 仍为 143；它们在本次 1M 题卷分别仅得 5/8、0/8，未采用为默认。

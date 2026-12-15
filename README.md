# 16GB 显存 + 48GB 内存，一键运行 1M 上下文

**v0.2 · RX 9070 XT 16 GB**　1M 上下文开启 `--idx-int8` 后，全显存解码 **31.99 tok/s**，搭配 `--kv-ssd` 为 **28.56 tok/s**。[命令和同机对照](#v02-index)见下文。

<!-- SVD_FAST_RESULTS_BEGIN -->
## 早期优化实测（2026-12-05）

**两个速度目标未全部达成。** RTX 5090 的 4K 分段 SVD 1M 首读为 13.30 分钟，
紧接着测的原版 INT8 为 13.30 分钟，预填充基本持平；
末尾完整 4,096 词块为 3.630 秒，仍未达到 <3 秒。
SVD 解码为 27.43 tok/s，对照为 21.65 tok/s。

| 主机 / KV | 1M 八针 | 预填充 min | 解码 tok/s | 专家槽 | 系统 RAM 采样峰值 GiB |
|---|---:|---:|---:|---:|---:|
| RTX 5090 / SVD 4K 段 | 8/8 | 13.30 | 27.43 | 14,669 | 35.11 |
| RTX 5090 / 原版 INT8 | 8/8 | 13.30 | 21.65 | 8,821 | 41.92 |
| RX 9070 XT / SVD 4K 段 | 8/8 | 33.76 | 18.64 | 2,391 | 37.44 |

AMD 相对早期 168.37 分钟的 1M 记录约快 4.99×，但 Windows 预算与桌面显存占用也有变化，
不能把全部倍率归因于 kernel。CUDA 短卷：4,096 文档词元 9/10；32,768 文档词元 8/10，未通过项原样保留。

8K/16K 压缩段变体固定 rank143、预填充4096并严格封存，在本次1M卷分别仅得 **5/8、0/8**，
未采用为默认，也不推荐用它们的耗时宣称胜利。正常入口仍是4K分段；当前根级入口已实测
**HTTP 200 / SERVICE_OK**，服务使用的可执行文件哈希与冻结版模型测试一致。

代码改动包括持久化句柄/工作区、CUDA十二层联合封存、矩阵单元注意力及近零谱值的数值稳定修复。
数值门禁与模型质量分开验收；历史压缩因子、精确尾部、工作区和专家缓存也分开记账。

[完整实测报告与失败案例](results/svd-fast/REPORT.md) · [复现脚本](experiments/svd-fast/README.md) · [最终核验](results/svd-fast/final-validation.json)
<!-- SVD_FAST_RESULTS_END -->


**已在原生 Windows 11、RX 9070 XT 16GB、48GB RAM 上完成 Qwen3.8-Flash-Next Q2_0
的 1,048,576 词元端到端盲压问答：YaRN 4× 八位置精确召回 8/8。**

Windows 三行上手：

```powershell
git clone https://github.com/lmxxf/Strata.git
cd Strata
.\run-1m-16g.bat
```

Linux x86_64 将第三行替换为 `./run-1m-16g.sh`。脚本自动检测 GPU、准备依赖与引擎、
断点续传并校验模型、构建 pack、准备 MTP 资产，然后启动本地服务。已有文件会复用。
Windows 自动选择 CUDA/HIP，也可传 `--backend cuda` 或 `--backend hip`。NVIDIA 需已安装可用的 CUDA Toolkit（本次13.0.2）、MSVC x64 与 Windows SDK；AMD 路径需可用驱动。建议至少100GB空闲磁盘。
**RDNA 3 / 3.5 / 4** 的 SVD-INT8 一键构建会自动选择 HIP 架构。RX 7900 XTX / XT 可直接使用上面的命令。若识别失败，Windows 可运行 `.\run-1m-16g.bat --backend hip --hip-arch gfx1100`，Linux 使用 `./run-1m-16g.sh --backend hip --hip-arch gfx1100`。RX 7800 XT 对应 `gfx1101`。仍需 16 GB 级显存、48 GB 级系统内存以及相应架构的 ROCm 支持。

**验证范围**：RDNA 3 已完成 Wave32 WMMA 离线编译、反汇编和布局校验，欢迎 RX 7900 系列用户反馈真机结果。此次真机回归为 Windows RX 9070 XT（gfx1201）SVD 内核门禁。Linux 入口已做脚本检查，尚未做 Linux AMD 真机验收。

看到 **READY / 服务已就绪** 后：

- 网页聊天：`http://127.0.0.1:8080`
- OpenAI 兼容地址：`http://127.0.0.1:8080/v1`
- 模型名：`qwen3.8-flash-next-svd-1m`
- 保持窗口运行，Ctrl+C 停止。默认仅监听本机。

最终入口已实际返回 HTTP 200 / `SERVICE_OK`，见[入口复验记录](results/svd-int8/oneclick/final-validation.json)。
默认配置为双头联合 SVD、INT8 坐标与基底、16% 满块预算（r=143）、尺度重分配和 YaRN 4×。
这是单用户文本预设：MTP 文件自动准备，但当前不启用推测解码或持久 KV 会话快照。

<a id="v02-index"></a>
## v0.2 可选 INT8 索引与 SSD KV（Windows CUDA / HIP）

[`v0.1`](https://github.com/lmxxf/Strata/tree/v0.1) 对应第 391 期全显存 SVD-INT8，含 RDNA 3/4。[`v0.2`](https://github.com/lmxxf/Strata/tree/v0.2) 增加 SVD-FlashKV，支持 Windows CUDA 和 AMD HIP（RDNA 3/3.5/4）。**不加开关，主 KV 仍全部驻留显存。** Linux 请使用默认模式。

默认使用 FP32 索引。`--idx-int8` 将每个已完成的 QSA 索引块从 512 字节压至 132 字节，1M 预设扣除共享工作区增量后净省约 1.04 GiB。原生引擎也使用同名开关。它可单独使用，也可以和 `--kv-ssd` 组合，不能与预测预读同开。

`--kv-ssd` 默认启用 DIRECT 直传。解码时 GPU 在共享内存中汇总需求位图，直接写入映射的主机内存。装入热池时，GPU 直接读取已注册的主机缓冲区。省略目录时使用数据目录下的 `kv-cache`，1M 预设请为临时文件额外留出至少 5 GiB 空间。

```powershell
.\run-1m-16g.bat
.\run-1m-16g.bat --idx-int8
.\run-1m-16g.bat --kv-ssd
.\run-1m-16g.bat --kv-ssd --idx-int8
.\run-1m-16g.bat --kv-ssd "D:\Strata Cache" --kv-svd-ssd-mib 512
```

已有原生 CUDA 或 HIP 服务命令可追加 `--kv-svd-ssd DIR`，热池默认 512 MiB。限 4K 段、r=143、单卡原生文本服务。新增输入达 4,096 词时优先借用专家槽驻留潜坐标，槽位不足回退流式；短追问按需读盘。解码用 13 段 CUDA Graph 或 HIP Graph。两端都默认关闭预测。Windows 原生引擎可另传 `--kv-svd-lens projection.bf16` 测试跨层预取，需自行生成冻结矩阵。此模式用于显存紧张的长上下文；首轮总耗时可能增加。见[实验记录与复现方法](experiments/svd-nvme/README.md)。

AMD 可用 `.\run-1m-16g.bat --backend hip --kv-ssd` 强制选择 HIP。Windows RX 9070 XT 已做实机回归，gfx1100 已做离线编译，尚无 RX 7900 真机结果。详见 [HIP 对照数据](experiments/svd-nvme/hip-results.json)。

### RX 9070 XT 16 GB 同机实测（2026-12-15）

| 上下文 | KV 存放 | FP32 索引 tok/s | INT8 索引 tok/s | 解码提升 |
|---|---|---:|---:|---:|
| 256K | 全显存 | 42.60 | 43.96 | 3.21% |
| 256K | SSD + DIRECT | 34.28 | 35.16 | 2.56% |
| 1M | 全显存 | 28.70 | **31.99** | 11.47% |
| 1M | SSD + DIRECT | 24.93 | **28.56** | 14.53% |

Q2_0、4K 分段、显式 SEAL，各测一次。八组均为 8/8，同档生成的 120 个词元完全一致。**索引量化有损**，在 1M 末段抽查的 Top-512 选块重合率为 99.06%。追求默认精度时保留 FP32，追求这台卡上的解码速度可先试全显存加 `--idx-int8`。[索引回执](experiments/svd-nvme/idx-results.json) · [DIRECT 与预取对照](experiments/svd-nvme/night-results.json)

## 首次 CUDA 移植结果（历史记录）

客厅主机：Core Ultra 9 285H、RTX 5090 32GB、64GB RAM，实测 PCIe 4.0 ×4、H2D 6.9 GB/s。
CUDA 13.0.2 / cuBLAS / cuSOLVER 与 HIP 共用 SVD 实现；16%、r=143、YaRN 4×，严格提问前 SEAL。
考卷、评分器、20 GiB RAM 专家预算、15 workers 与 AMD 对齐。以下为整机提速，包含 CPU、内存与后端默认调度差异。

| 总输入 | 精确配对 | 预填充 min | 预填充 tok/s | 解码 tok/s | 对AMD预填充 / 解码提速 | 专家槽 / GiB |
|---|---:|---:|---:|---:|---:|---:|
| 262,144 | 8/8 | 6.80 | 642.78 | 36.50 | 1.23× / 1.49× | 18,406 / 23.70 |
| 524,288 | 8/8 | 17.65 | 495.13 | 38.01 | 1.42× / 1.82× | 17,459 / 22.48 |
| 1,048,576 | 8/8 | 45.79 | 381.68 | 28.69 | 3.68× / 1.87× | 15,297 / 19.69 |

同机完整 1M 对照：SVD 相对原版 INT8 预填充 **0.29×**、解码 **1.13×**，多留 **6,485 个专家槽 / 8.35 GiB**。倍率小于 1 表示更慢。

原版 INT8 同卷也是 **8/8**，预填充 **13.28 分钟 / 1315.89 tok/s**，解码 **25.47 tok/s**。本机追求首次读入速度时，原版 INT8 明显更快；SVD 的更多专家槽并未抵消其计算开销。

YaRN 短卷：4,096 文档词元事实 10/10，逐字 2/2；32,768 文档词元事实 8/10，逐字 1/2。
Native 短卷：4,096 文档词元事实 10/10，逐字 2/2；32,768 文档词元事实 9/10，逐字 1/2。

短卷标签不含额外问题/模板词元，长卷标签为总输入。完整显存/RAM分账、默认INT8容量探针、
50次原始记录和全部精确倍率见 [5090实测报告](results/cuda5090/REPORT.md) 与
[复现脚本](experiments/cuda5090/README.md)。CUDA 数值门禁最大误差 8.98e-7，HIP 回归 8.21e-7，
均相对压缩后因子的 CPU oracle；不代表有损压缩等同原始 KV。根级入口已实际 HTTP 200 / SERVICE_OK。

## 早期 HIP 原型结果（历史记录）

主机：Core Ultra 7 270K Plus + 48 GiB RAM + RX 9070 XT；Q2_0 两分片共 66.4 GB。
基于 Strata engine 0.1.72，ROCm 10.2.0a20260930。桌面应用保留运行。
以下测试固定使用 20 GiB RAM 专家预算；一键服务按空闲内存自动设预算。

| 总输入 / RoPE | 精确配对 | 预填充 min | 预填充 tok/s | 解码 tok/s | GPU计数峰值 GiB | 系统RAM峰值 GiB | GPU专家缓存 GiB（槽位） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256K / yarn | 8/8 | 8.37 | 521.93 | 24.51 | 10.98 | 40.85 | 5.79 (4495) |
| 256K / native | 8/8 | 8.24 | 530.46 | 23.52 | 10.98 | 40.67 | 5.79 (4495) |
| 512K / yarn | 8/8 | 25.08 | 348.48 | 20.85 | 11.04 | 42.33 | 4.69 (3645) |
| 512K / native | 8/8 | 24.73 | 353.36 | 21.12 | 11.04 | 41.98 | 4.69 (3645) |
| 1M / yarn | 8/8 | 168.37 | 103.80 | 15.33 | 9.45 | 44.41 | 2.10 (1629) |
| 1M / native | 2/8 | 152.12 | 114.89 | 19.90 | 11.22 | 43.15 | 2.55 (1983) |

**这一历史原型的 1M 预填充需要约 168 分钟。** GPU/系统 RAM 峰值为 Windows 周期采样值，
不是分配器的毫秒级高水位。专家槽位随 Windows 可用预算变化，因此速度差不能单独归因于 RoPE。
Native 1M 在 192 个新词元的统一输出预算耗尽时停止，出现错配和缺项；
[逐目标对照](results/svd-int8/1m-pairs.csv)与完整原始输出均保留。

1M 输入由 **1,048,510 个文档词元 + 66 个问题/模板词元**组成。文档在收到问句前已全部
封存，含最后不满块的部分；随后核验完整文档前缀被复用。容量设为 1,049,088，留出生成余量。
这是固定种子、八位置校验码测试，原始输入哈希、答案和耗时见[验收 JSON](results/svd-int8/acceptance.json)。

## 早期实现的显存与质量账本（历史）

1M 测试的主 SVD KV 池实际分配 payload 为 **3.83 GiB**（含基底与 FP16 行 scale），
精确尾部另占 **96 MiB**。未压缩的 FP32 Indexer 约 **1.50 GiB**，共享 RoPE 表约
**0.25 GiB**，36 层 GDN 固定状态约 **112.22 MiB**。这些分项不能和进程采样计数混作同一指标。
各阶段分项、专家槽位与 RAM 记录见[内存 CSV](results/svd-int8/memory.csv)。

原版 `--kv int8` 的同机容量初始化对照（512 MiB 预留）：

| 容量 | 初始化结果 | 专家槽位 | 专家GPU缓存 GiB | 启动后空闲 MiB |
|---|---|---:|---:|---:|
| 256K | READY | 3313 | 4.26 | 903 |
| 512K | READY | 823 | 1.06 | 566 |
| 1M | READY | 0 | 0.00 | 0 |

原版 1M **没有出现显式初始化 OOM**：WDDM 允许它到达 READY，但专家缓存和报告空闲显存均为零。
该表只测初始化，不冒充原版完整 1M 问答验收。

| 密集盲压文档 | Full-FP16 事实全对 / 逐字 | 16% SVD-INT8 事实全对 / 逐字 | 首答案词元一致 |
|---|---|---|---|
| 4K | 10/10 · 2/2 | 10/10 · 2/2 | 10/10 |
| 32K | 10/10 · 2/2 | 9/10 · 1/2 | 10/10 |

32K 的逐字差异是“东门屋檐”被写成“东门檐下”，按原评分规则保留为未通过，
**不宣称有损压缩等同无损**。12.5% 档等校准结果也保存在账本中。

## 代码与复现

- [架构、因果封存与统计口径](docs/SVD_INT8_1M.md)
- [实验脚本及复现说明](experiments/svd-int8/README.md)
- [完整开发记录](DevHistory.md)
- [全部结果 CSV](results/svd-int8/summary.csv) · [长测 CSV](results/svd-int8/long-results.csv)
- [逐次原始 JSON、协议输出与日志](results/svd-int8/windows/)

模型、依赖、编译产物与大输入文件不入库。权重与构建缓存默认保存在 `.strata-1m/`；
已有实验资产可自动复用，或用 `STRATA_1M_DATA_DIR` 指定数据目录。

## English summary

The frozen Windows 4K-segment SVD implementation keeps 1M retrieval at 8/8 on RTX5090
and 8/8 on RX9070 XT. RTX5090 prefill is essentially tied with stock INT8
(13.30 vs 13.30 minutes); the last full block is 3.630s,
so the requested speed thresholds were not fully met. Decode is faster in the paired run.
The authorized 8K/16K segment variants failed retrieval quality and remain experimental.
The root Windows launcher passed HTTP200 / SERVICE_OK without an engine override.
See the audited report for memory scopes, environmental differences, failed cases and raw outputs.
Linux full-model service execution was not validated in this campaign.

---

<details>
<summary>上游 Strata 功能与常规安装文档 / Upstream reference</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.24-windows-x64-setup.exe` · `Strata-0.2.24-linux-x86_64.AppImage` · `Strata-0.2.24-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).


</details>

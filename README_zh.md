[English](README.md) | **简体中文**

# Strata 1M — 16 GB 游戏显卡 + 48 GB 内存本地畅跑 1M 长上下文

基于上游 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) 深度改造的本地 **1M（1,048,576 tokens）长上下文异构推理引擎**，专为在 **16 GB 游戏显卡 + 48 GB 内存** 的家用台式机上流畅运行 **`Qwen3.8-Flash-Next`（125B MoE + 51B N-gram）** 打造。

### 核心新增特性

1. **双头联合 SVD-INT8 KV 压缩（Joint 2-Head SVD-INT8 KV Compression）** — 采用 4,096 词元因果分段低秩分解（16% 预算 `r=143` + 奇异值尺度平衡 + `96 MiB` FP16 精确尾部）与硬件 WMMA / Tensor Core 潜空间稀疏注意力矩阵核，将 12 层 QSA 注意力的 1M 主 KV 缓存从 INT8 的 `12.38 GiB` 压缩至 **`3.83 GiB`**，支持 **NVIDIA CUDA** 与 **AMD ROCm HIP（RDNA 3 / 3.5 / 4）**。
2. **`--idx-int8` 对称 INT8 QSA 选块索引器** *(v0.2 新增)* — 将 12 层常驻显存的 QSA 选块索引器从 `1.50 GiB`（FP32）压缩至 **`0.387 GiB`**（扣除共享工作区后净释放约 `1.04 GiB` 显存用于缓存热门 MoE 专家），1M 上下文 Top-512 选块重合率 **>99%**，在 `16 GB RX 9070 XT` 上将 1M 全显存解码速度推升至 **32+ tok/s**。
3. **`--kv-ssd` 按需 NVMe 扇区引擎与显存分时复用** *(v0.2 新增，Windows CUDA & HIP)* — 结合 12 词元对齐 `4 KiB` 扇区、Windows 无缓冲异步 IOCP（`QD64`）与 `DIRECT` 映射直传、13 段分段计算图（CUDA Graph / HIP Graph），以及 `4,096` 词元阈值的显存分时复用机制，实现**长文档预填充阶段 0 读盘**，在 1M 上下文下额外释放 **~`3 GiB` 显存**扩充热门专家缓存，从容应对显存吃紧或窄 PCIe 总线环境。

---

## 硬件与环境要求

| 组件 | 配置要求 |
|---|---|
| **显卡（GPU）** | **16 GB+ 显存** — NVIDIA GeForce RTX 30 / 40 / 50 系列（CUDA），或 AMD Radeon RX 7000（RDNA 3）/ RX 9000（RDNA 4）/ Ryzen AI RDNA 3.5（ROCm HIP） |
| **系统内存（RAM）** | 推荐 **48 GB+ 物理内存**（启动器按可用内存自动分配常驻 RAM 专家缓存容量） |
| **磁盘空间（Disk）** | **100 GB+ NVMe SSD 空闲空间**，用于存放 `Qwen3.8-Flash-Next GSQ-RCO Q2_0` 权重分片、N-gram 词组包与 MTP 资产（启用 `--kv-ssd` 时请额外预留 `5 GiB+` 临时缓存空间） |
| **操作系统与工具链** | **Windows 11 x64**（原生一键支持 CUDA 与 HIP；NVIDIA 编译需已安装 CUDA Toolkit、MSVC x64 与 Windows SDK；AMD HIP 需支持 ROCm 的显卡驱动）或 **Linux x86_64**（脚本支持 ROCm HIP 构建启动） |

---

## 三行命令快速启动

### Windows 11（PowerShell 或 CMD）

```powershell
git clone https://github.com/lmxxf/Strata.git
cd Strata
.\run-1m-16g.bat --idx-int8
```

*（若希望使用默认 FP32 QSA 索引器基线，去掉 `--idx-int8` 即可。）*

### Linux（`x86_64`）

```bash
git clone https://github.com/lmxxf/Strata.git
cd Strata
./run-1m-16g.sh --idx-int8
```

### 一键脚本自动完成的流程

首次运行时，启动脚本会自动完成以下全部工作（已有产物后续启动直接复用）：
1. 检测显卡后端与硬件架构（Windows 自动识别 CUDA 或 HIP，AMD 自动匹配 RDNA 3 / 3.5 / 4 Wave32 WMMA 目标架构）。
2. 创建独立 Python 运行环境，编译启用 `SVD-INT8` 的本地推理引擎（通过源码 SHA-256 指纹校验自动缓存复用）。
3. 断点续传下载并做 SHA-256 完整性校验的 `Qwen3.8-Flash-Next GSQ-RCO Q2_0` 模型权重与词组表，构建本地原生运行包（默认保存在 `.strata-1m/`，可通过 `--data-dir` 或环境变量 `STRATA_1M_DATA_DIR` 指定路径）。
4. 以 YaRN 4× 预设（`1,048,576` 输入 + `512` 输出容量）启动本地服务，加载就绪后打印 `READY / 服务已就绪`。

### Web 界面与 OpenAI 兼容 API 调用

终端出现 `READY / 服务已就绪` 后即可直接访问：

- **网页聊天界面（Web UI）：** `http://127.0.0.1:8080`
- **OpenAI 兼容 API 地址：** `http://127.0.0.1:8080/v1`
- **模型名称（Model ID）：** `qwen3.8-flash-next-svd-1m`

极简 `curl` 调用示例：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-flash-next-svd-1m",
    "messages": [{"role": "user", "content": "请计算 19 + 23 并用一句话回答。"}],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 128
  }'
```

保持终端窗口运行即可提供服务，按 `Ctrl+C` 安全停止。

---

## 常用运行模式与参数说明

### 常用运行模式速查

| 适用场景 | 启动命令（Windows；Linux 将脚本换为 `./run-1m-16g.sh`） | 模式特点 |
|---|---|---|
| **推荐最快模式（全显存 + INT8 索引）** | `.\run-1m-16g.bat --idx-int8` | 主 KV 常驻显存 + INT8 QSA 索引器；多释放约 `1.04 GiB` 显存缓存热门专家，解码吞吐最高 |
| **默认最高精度基线** | `.\run-1m-16g.bat` | 主 KV 常驻显存 + 未压缩 FP32 QSA 索引器 |
| **显存吃紧 / 窄总线 SSD 卸载 + INT8 索引** | `.\run-1m-16g.bat --kv-ssd --idx-int8` | *(Windows CUDA/HIP)* 冷 KV 坐标按需走 NVMe + INT8 索引；累计释放约 `4.0 GiB` 显存扩充热门专家缓存 |
| **单开 SSD 卸载（保留 FP32 索引）** | `.\run-1m-16g.bat --kv-ssd` | *(Windows CUDA/HIP)* 启用 NVMe 扇区引擎（默认 `512 MiB` 显存热池）+ FP32 QSA 索引器 |
| **自定义 SSD 缓存盘与热池容量** | `.\run-1m-16g.bat --kv-ssd "D:\Strata Cache" --kv-svd-ssd-mib 512` | *(Windows CUDA/HIP)* 将 `4 KiB` 对齐的临时 FlashKV 扇区文件放到指定高速 NVMe 分区 |
| **显式指定后端或 AMD RDNA 3 架构** | `.\run-1m-16g.bat --backend hip --hip-arch gfx1100` | 手动指定 `--backend cuda` 或 HIP 架构（RX 7900 XTX/XT 用 `gfx1100`，RX 7800 XT / 7700 XT 用 `gfx1101`） |

### 完整命令行参数表（`run-1m-16g.bat` / `run-1m-16g.ps1` / `run-1m-16g.sh`）

所有启动脚本均将参数透传至 [`tools/oneclick/launch_1m.py`](tools/oneclick/launch_1m.py)：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--idx-int8` | 关闭（FP32） | 将已封存块的 QSA 选块索引键对称量化为 INT8（1M 容量下从 `1.50 GiB` 降至 `0.387 GiB`） |
| `--kv-ssd [DIR]`, `--kv-svd-ssd [DIR]` | 关闭（全显存） | 启用 Windows CUDA/HIP 按需 NVMe FlashKV 卸载（省略 `DIR` 时默认使用 `<data-dir>/kv-cache`） |
| `--kv-svd-ssd-mib MIB` | `512` | FlashKV 显存热扇区池大小（单位 MiB，1M 预设有效范围 `344`–`4096`，需搭配 `--kv-ssd`） |
| `--kv-svd-lens [FILE]` | 关闭 | *（实验开关）* 为 `--kv-ssd` 启用 `12 × [2560 × 512]` BF16 跨层 QSA 查询投影预取（省略 `FILE` 时自动从 [Hugging Face](https://huggingface.co/lmxxf/Qwen3.8-Flash-Next-QSA-CrossLayer-Lens) 下载校验 `projection.bf16`；需使用默认 FP32 索引） |
| `--backend {auto,cuda,hip}` | `auto` | 指定计算后端（Windows 下 `auto` 检测到 `nvidia-smi` 时选 `cuda`，否则选 `hip`） |
| `--hip-arch ARCH` | 自动检测 | 覆盖 HIP 编译目标架构：`gfx1100`、`gfx1101`、`gfx1102`、`gfx1103`、`gfx1150`、`gfx1151`、`gfx1200`、`gfx1201`（需搭配 `--backend hip`） |
| `--port PORT` | `8080` | 本地 Web UI 与 `/v1` OpenAI 兼容 API 监听端口 |
| `--data-dir PATH` | `.strata-1m/data` | 模型资产目录（其下包含 `models/Q2_0`、`packs/q2_0`、`mtp` 与默认 `kv-cache`，首次运行自动下载生成，也可跨仓库直接指向已有目录复用；支持环境变量 `STRATA_1M_DATA_DIR`） |
| `--engine PATH` | 自动编译 | 指定现成的已启用 SVD 支持的 `strata` / `strata.exe` 可执行文件，跳过编译步骤 |
| `--prepare-only` | 关闭 | 仅执行引擎编译、权重下载校验、运行包构建与 `.strata-1m/server.json` 生成，完成后直接退出不启动服务 |
| `--svd-segment {4096,8192,16384}` | `4096` | SVD 压缩分段长度（生产环境与 `--kv-ssd` 均固定使用 `4096`；`8192` / `16384` 仅供实验） |

---

## 性能参考（v0.2）

**测试平台与负载：** AMD Radeon RX 9070 XT（`16 GB` 显存）+ `48 GB` 系统内存，Windows 11，`Qwen3.8-Flash-Next GSQ-RCO Q2_0`，**1,048,576 tokens（1M）** 上下文（YaRN 4×，4K SVD-INT8 分段，`r=143`）。

| 运行模式 | 启动参数 | GPU 热门专家缓存容量 | 1M 八针大海捞针（NIAH） | 1M 解码速度 |
|---|---|---:|---:|---:|
| 全显存 KV + FP32 索引器 | *（默认）* | `4.75 GiB` | 8/8 | `28.70 tok/s` |
| **全显存 KV + INT8 索引器（推荐）** | `--idx-int8` | `5.79 GiB` | **8/8** | **`31.99–32.51 tok/s`** |
| NVMe SSD KV + FP32 索引器 | `--kv-ssd` | `7.72 GiB` | 8/8 | `24.93 tok/s` |
| **NVMe SSD KV + INT8 索引器** | `--kv-ssd --idx-int8` | `8.76 GiB` | **8/8** | **`28.56–29.96 tok/s`** |

256K / 512K / 1M 分阶段对比、RTX 5090 CUDA 多平台历史数据、消融实验记录与原始 JSON/CSV 回执，请查阅 [`docs/BENCHMARK_HISTORY.md`](docs/BENCHMARK_HISTORY.md) 与 [`DevHistory.md`](DevHistory.md)。

---

## 历史文档与致谢

### 技术文档与实验归档

- [**SVD-INT8 1M 架构说明（`docs/SVD_INT8_1M.md`）**](docs/SVD_INT8_1M.md) — 双头联合 SVD 数学推导、因果分块封存、潜空间稀疏注意力与静态显存字节账本。
- [**历史基准汇总（`docs/BENCHMARK_HISTORY.md`）**](docs/BENCHMARK_HISTORY.md) — v0.1 / v0.2 在 RX 9070 XT 与 RTX 5090 上的历次实测汇总表及全部原始验收数据入口。
- [**完整开发记录（`DevHistory.md`）**](DevHistory.md) — 按时间线记录的 HIP/CUDA 内核、RDNA 3/4 Wave32 WMMA、FlashKV NVMe 引擎与 INT8 QSA 索引器研发日志。
- [**SVD-FlashKV 实验复现（`experiments/svd-nvme/README.md`）**](experiments/svd-nvme/README.md) — `--kv-ssd` 与 `--idx-int8` 的底层机制说明与复现命令。
- [**上游 Strata 通用指南（`docs/README.md`）**](docs/README.md) — 上游 Strata 桌面客户端、常规多模型支持与跨平台安装文档。

### 致谢与开源许可

- **上游推理引擎：** 基于 Niko Veit 及社区贡献者开发的 [**Niko1221/Strata**](https://github.com/Niko1221/Strata) 深度改造。
- **模型与量化权重：** `Qwen3.8-Flash-Next` 由通义千问（Qwen）团队开源，`GSQ-RCO Q2_0` 高精度极低比特量化权重由 [**ISTA-DASLab**](https://huggingface.co/ISTA-DASLab) 提供。
- **开源许可：** 本项目遵循 [MIT License](LICENSE) 开源许可协议。

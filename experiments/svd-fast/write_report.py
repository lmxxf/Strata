"""Render measured results only; keep 4K engineering and approved variants separate."""
import csv,json,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'results/svd-fast'
sets=[]
for file in sorted(out.glob('*/audit.json')):
 d=json.loads(file.read_text());memory={r['run']:r for r in csv.DictReader((file.parent/'memory.csv').open())}
 for r in d['rows']:
  m=memory[r['run']]
  r['gpu_process_peak_gib']=float(m['peak_sampled_gpu_dedicated_bytes'])/2**30 if m['peak_sampled_gpu_dedicated_bytes'] else None
  r['system_ram_peak_gib']=float(m['peak_sampled_system_ram_used_bytes'])/2**30 if m['peak_sampled_system_ram_used_bytes'] else None
  r['memory_samples']=int(m['sample_count'])
  assert r['memory_samples']>0
 d['folder']=file.parent.name;sets.append(d)
def f(x):return '—' if x is None else f'{x:.2f}'
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
historical_sec=796.854;historical_decode=25.468514548888937
refs=[r for d in sets for r in d['rows'] if d.get('kv')=='int8' and r['input_tokens']==1048576]
base_sec=refs[0]['prefill_seconds'] if refs else historical_sec
base_decode=refs[0]['decode_tps'] if refs else historical_decode
main=next(r for d in sets if d['host']=='rtx5090' and d['segment_tokens']==4096 for r in d['rows'] if r['input_tokens']==1048576)
amd_main=next(r for d in sets if d['host']=='amd9070' and d['segment_tokens']==4096 for r in d['rows'] if r['input_tokens']==1048576)
comparison=(f"冻结版 4K SVD 为 {main['prefill_seconds']:.3f} 秒、{main['decode_tps']:.4f} tok/s、{main['correct']}/8；"+f"同机 INT8 参考为 {base_sec:.3f} 秒、{base_decode:.4f} tok/s。预填充差异仅约 {abs(base_sec/main['prefill_seconds']-1)*100:.2f}%，应视为持平，不算实质性提升。末尾完整 4,096 词块为 {main['last_full_pp_seconds']:.3f} 秒，未达到 <3 秒目标。初版 45.79 分钟已大幅缩短，但不等于全部目标达成。")
amd={262144:(502.2546812999526,24.508802744985907),524288:(1504.5046774999819,20.85107122378412),1048576:(10102.247636800006,15.330761172292204)}
lines=['# Strata SVD-INT8：工程优化与分段变体实测','',
'4K 压缩分段的工程优化，与 Zero 另行授权的 8K/16K 压缩分段变体分开列账。下表 SVD 正式测试仍使用原考卷、4,096 词预填充、r=143、YaRN 4×、15 workers、20 GiB RAM 专家预算和 512 MiB 显存预留。提问前显式 SEAL，封存耗时计入预填充。','',
'## 已确认的原口径结果','',
comparison,'',
'8K/16K 扩展试验也未形成可推荐方案：8K 为 774.67 秒、5/8；16K 为 779.49 秒、0/8。8K 的 TARGET_00 少了一位数字，TARGET_05/06 出现错配；16K 回答转为解释并在 192 token 上限处截断；分数仍按原规则记 0/8，不延长输出预算补救。二者均保持实验选项，默认不变。','',
'## 机制与改动','',
'每层 K、V 分别对两个 KV 头联合分解：K_s ≈ A_s B_s，A_s 为“段长×143”，B_s 为“143×512”。24 个查询头分别使用对应的 256 维基底切片。先算 Q_h B_sᵀ，再与选中的 A 行打分；全局 softmax 后算 (P_s A_s)B_s，历史 K/V 不恢复成整张全宽向量表。','',
'各段基底不同，不能把“143 小于 256”直接当成计算量降低。若 1M 历史分成 256 个独立基底，单个 4K 查询块的查询投影与值投影合计约 44 TFLOP（12 层，尚不含其他模型运算）。8K/16K 段减少独立基底数量，也改变了低秩近似覆盖范围，所以属于算法变体。','',
'- BLAS/solver 句柄和显式工作区在初始化时创建并复用。Gram 和坐标投影用 FP16 输入、FP32 累加。\n- 同一预填充块的所有层先完成精确尾部注意力，再把 12 层 K/V 的 24 个 Gram 矩阵联合求解。显式 SEAL 完成同步之后才返回 SEALED。\n- 批量基底投影、矩阵单元打分与 P·A_v；临时结果用 FP16，累加用 FP32。稀疏分数与概率只保留当前查询小批，最后按少量 K 分块执行值投影。\n- 保留稀疏“查询—段”压紧路径和独立分布门禁；均匀分布时它较慢，不能一刀切。\n- 平衡因子对近零谱值采用相对数值下限；A 除以 gain、B 乘以 gain，不改变未量化乘积，避免 FP16 投影残差被放大。量化后的变化仍由盲测负责。','',
'CUDA 使用 cuBLAS/cuSOLVER；HIP 使用 hipBLAS/hipSOLVER 与 gfx1201 WMMA。CUDA 的 24 矩阵联合特征分解有独立实测；HIP 的封存组保持顺序求解，不能把 CUDA 封存速度套给 HIP。[cuSOLVER API 文档](https://docs.nvidia.com/cuda/archive/13.0.2/cusolver/index.html#cusolverdnxsyevbatched)。','',
'## 1M 对账（分段不同，不混称同一算法）','']
long=[r for d in sets for r in d['rows'] if r['input_tokens']==1048576]
lines += [table(['主机','压缩段','8针','预填充分','预填充tok/s','解码tok/s','末完整块秒','末16块最大秒','对5090原版INT8预填充倍率'],[[r['host'],'INT8 对照' if r.get('kv')=='int8' else r['segment_tokens'],f"{r['correct']}/{r['total']}",f(r['prefill_seconds']/60),f(r['prefill_tps']),f(r['decode_tps']),f(r['last_full_pp_seconds']),f(r['last_16_full_pp_max_seconds']),f(base_sec/r['prefill_seconds'])+'×' if r['host']=='rtx5090' else '不同整机，不套此倍率'] for r in long]),'',
'末完整块只取文档阶段进度相邻差值恰为 4,096 的块；不拿最后不足一块的尾巴或问题预填充凑 <3 秒。','',
'## 各档同卷结果','']
for d in sets:
 lines += [f"### {d['host']} / "+('原版 INT8 对照' if d.get('kv')=='int8' else f"{d['segment_tokens']} 词压缩段"),'']
 shorts=[]
 for n in [4096,32768]:
  rs=[r for r in d['rows'] if r['document_tokens']==n]
  if rs:shorts.append([n,f"{sum(r['correct'] for r in rs)}/{len(rs)}",f(statistics.median(r['prefill_seconds'] for r in rs)),f(statistics.median(r['prefill_tps'] for r in rs)),f(statistics.median(r['decode_tps'] for r in rs))])
 if shorts:lines += [table(['文档词元','事实全对','预填充秒中位数','预填充tok/s中位数','解码tok/s中位数'],shorts),'']
 rs=sorted([r for r in d['rows'] if r['input_tokens'] in amd],key=lambda r:r['input_tokens'])
 if rs:lines += [table(['总输入词元','8针','预填充秒','解码tok/s','相对原AMD预填充/解码倍率'],[[r['input_tokens'],f"{r['correct']}/{r['total']}",f(r['prefill_seconds']),f(r['decode_tps']),f(amd[r['input_tokens']][0]/r['prefill_seconds'])+'× / '+f(r['decode_tps']/amd[r['input_tokens']][1])+'×'] for r in rs]),'']
 lines += [f"[逐次记录与独立复评分]({d['folder']}/audit.json) · [计时/槽位 CSV]({d['folder']}/measurements.csv) · [内存 CSV]({d['folder']}/memory.csv)",'']
 if d['failed_short_cases']:
  lines += ['未通过的短卷原样保留：','']+[f"- `{r['run']}`：{r['answer']}" for r in d['failed_short_cases']]+['']
lines += ['## 显存、RAM 与预算口径','',table(['主机/段长（1M）','专家槽','专家GPU GiB','历史压缩 GiB','精确尾部 GiB','引擎 total−free 最大快照 GiB','进程专用GPU采样峰值 GiB','系统RAM采样峰值 GiB'],[[r['host']+'/'+('INT8' if r.get('kv')=='int8' else str(r['segment_tokens'])),r['expert_slots'],f(r['expert_cache_gib']),f(r['packed_history_gib']),f(r['exact_tail_gib']),f(r.get('engine_total_minus_free_snapshot_max_gib',r.get('device_used_snapshot_max_gib'))),f(r['gpu_process_peak_gib']),f(r['system_ram_peak_gib'])] for r in long]),'',
'4K 原方案的 16% 是满段历史因子预算，末段按整段分配，较短容量会有 padding；measurements.csv 另给出相对请求容量的实际比例。8K/16K 变体按实际行数检查历史因子不超过 16%。这些口径均不包含精确尾部、FP32 indexer、模型权重、专家缓存及计算工作区。较大分段的坐标按实际容量打包，并显式检查预算；rank 仍固定为 143。临时矩阵补齐到 144 不改变持久坐标的 143 字节行步幅。精确尾部随段长变大，必须另列。','',
'CUDA 的 MemGetInfo 是原生设备口径；Windows HIP 在兼容层中还会从 free 扣除 WDDM 预算保留量，因此 HIP 的 total−free 不能直接叫模型真实分配量。这些都只有指定阶段快照；WDDM 进程专用显存和系统 RAM 是周期采样峰值，不能混为同一指标。短卷逐题内存、共享GPU内存和进程工作集也在 memory.csv。共享GPU计数包含主动映射的主机专家缓存，不能直接当作显存溢出量。','',
f"**AMD 环境差异必须保留：**旧 1M 记录首次打印的 Windows 进程预算为 12,033 MiB；新测试首次打印为 15,419 MiB。源码只打印第一次，之后预算仍可变化。当前冻结版为 {amd_main['expert_slots']:,} 专家槽、{amd_main['prefill_seconds']/60:.2f} 分钟；相对旧 168.37 分钟约 {10102.2476368/amd_main['prefill_seconds']:.2f}×，包含环境和预算差异，不能全归因于 kernel。较早候选的 3,699 槽、31.87 分钟保留在 history 中。跨 CUDA/AMD 对比还包含 CPU、RAM、PCIe 和后端默认调度差异。",'',
'最终 HIP 回归期间还观察到同适配器的桌面合成器从约 470 MiB 增至 2,843 MiB，512K 专家槽从 5,985 降至 4,677。编译元数据显示新 kernel 的 private scratch 和 VGPR spill 均为零；没有把资源竞争误判为 spill，也没有关闭用户桌面程序。[观察记录](hip-desktop-observation.json)。','',
'## 精度、因果与证据边界','',
'根级 run-1m-16g.bat 已实测 HTTP 200 / SERVICE_OK，未指定 engine override，服务二进制哈希与冻结 CUDA 测试相同：[请求与响应](service-smoke.json)、[构建证明](service-build-proof.json)。','',
'最终数值门禁：CUDA 最大绝对误差 0.0015423413、HIP 0.0014711483，均低于预先设定的 FP16 路径 0.005；这不是旧标量路径的 <1e-6 保证。CUDA 热态十二层封存为 37.91–46.98 ms；HIP 为 202.62–204.99 ms。[原始门禁](gates/summary.json)。','',
'原始 54.0% → 77.8% 来自 stderr 明确标记的 **decode expert cache hit rate**，不能当成预填充命中率。最终同卷逐块累积计时见 [prefix CSV](same-exam-prefix.csv)：SVD 在 524,288 处累计 367.860s、INT8 377.384s；到 1,044,480 处变为 793.373s、792.277s，前段优势被后段开销吃掉。这是 PP 日志累计值，不含后续尾块封存与问题阶段。','',
'原始 23 份考卷哈希、每次可执行文件哈希、完整文档前缀复用及提问前 SEAL 均由脚本独立核验。CPU oracle 比较压缩后因子的数学参考，不把有损缓存宣称为原始 K/V 无损。FP16 矩阵路径预先采用最大绝对误差 0.005 门禁；另检查 1M 大形状首、中、末查询与原浮点核，并覆盖连续两次部分封存和短容量边界。','',
'短卷标签是文档长度，另有问题/模板词元；长卷标签是总输入长度。启动、加载与预填充分别记录。所有正式模型实验关闭 drafting、tail skip、KVA、route prior 与自适应专家换入；未增加外部 worker。CPU NT=32/64 的独立探针没有显示有效收益，不用于最终提速声明。','',
'每个结果集的 raw-artifacts.json 索引完整、未过滤的原始证据包；Git 中保留模型输出和只含实验 PID 的采样，源代码包及哈希说明测的是哪一个实现。中止、污染和被否定的尝试不混入成功表。','',
'本轮仅在 Strata 仓库工作；不修改 391.md，不推送。']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
(out/'summary.json').write_text(json.dumps(dict(sets=sets,stock_int8_1m_seconds=base_sec,stock_int8_decode_tps=base_decode,historical_stock_int8_1m_seconds=historical_sec),ensure_ascii=False,indent=2)+'\n')
print('WROTE',out/'REPORT.md')

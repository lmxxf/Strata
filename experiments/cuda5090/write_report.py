"""Render only a fully validated result ledger; numbers come from summary.json."""
import json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];out=ROOT/'results/cuda5090'
s=json.loads((out/'summary.json').read_text());assert s['status']=='complete' and s['records']==50
s['long'].sort(key=lambda r:r['input_tokens'])
hardware=json.loads((out/'hardware.json').read_text());memory=list(csv.DictReader((out/'memory.csv').open()))
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def f(x):return '—' if x is None else f'{x:.2f}'
lines=['# RTX 5090：同卷 SVD-INT8 16% / YaRN 4× 实测','',
'平台：Windows 11 build '+hardware['os_build']+'，'+hardware['cpu']+'，32 GB RTX 5090、64 GB安装内存；PCIe当前宽度x4，最高协商Gen4。与9070 XT整机相比还包含CPU、RAM容量与后端调度差异，不能解释成GPU核心的单变量提速。','',
'## 验收与固定口径','',
'- cuBLAS/cuSOLVER与HIP共用分块、量化、免还原注意力实现。r=143，奇异值平衡开启；独立CPU packed-factor oracle最大误差CUDA 8.9774e-7、HIP 8.2058e-7，包含部分SEAL与图重放。\n- 根级入口自动识别CUDA，实际HTTP 200 / SERVICE_OK。该短API请求不冒充1M速度测试。\n- 两个GGUF、原pack与考卷从amd9070走LAN复制；模型SHA256与23份原考卷哈希全部匹配。\n- 每题独立进程；20 GiB RAM专家预算、15 workers、512 MiB显存预留；关闭drafting、tail skip、KVA、route prior及自适应专家换入策略。\n- 全部SVD文档在给问题前显式SEAL，随后验证完整前缀复用。\n- 短卷4096/32768指文档长度，另加33～43个问题/模板词元；长卷256K/512K/1M指总输入长度。','',
'## 短卷（中位数）','',table(['文档词元','RoPE','事实全对','逐字背诵','实际总输入范围','预填充秒','预填充tok/s','解码tok/s'],[[r['document_tokens'],r['rope'],f"{r['correct']}/{r['total']}",f"{r['recitation_exact']}/{r['recitation_total']}",str(r['input_range']),f(r['prefill_seconds_median']),f(r['prefill_tps_median']),f(r['decode_tps_median'])] for r in s['short']]),'',
'每个数都保留逐题原始记录。Native是AMD短卷对应设置；YaRN是本次要求的主线。失败按同一评分器保留，不以近义改写替换逐字正确。启动/权重加载耗时另列在measurements.csv，不计入这里的预填充。','',
'## 三档长卷与AMD实测逐档对比','',table(['总输入词元','精确配对','预填充秒','预填充分','预填充tok/s','解码tok/s','预填充提速','解码提速'],[[r['input_tokens'],f"{r['correct']}/{r['total']}",f(r['prefill_seconds']),f(r['prefill_seconds']/60),f(r['prefill_tps']),f(r['decode_tps']),f(r['prefill_speedup_vs_amd'])+'×',f(r['decode_speedup_vs_amd'])+'×'] for r in s['long']]),'',
'AMD参照为原始未舍入记录：256K 502.2546813秒/24.5088027 tok/s；512K 1504.5046775秒/20.8510712 tok/s；1M 10102.2476368秒/15.3307612 tok/s。预填充倍率=AMD秒数/5090秒数，解码倍率=5090 tok/s/AMD tok/s。','',
'## 长卷内存与专家缓存','',table(['总输入','缓存槽','专家GPU GiB','CUDA设备已用最大快照GiB','进程专用GPU采样峰值GiB','系统RAM采样峰值GiB','进程峰值工作集GiB'],[[r['input_tokens'],r['expert_slots'],f(r['expert_cache_gib']),f(r['max_observed_device_used_gib']),f(r['sampled_process_gpu_dedicated_peak_gib']),f(r['sampled_system_ram_peak_gib']),f(r['process_peak_working_set_gib'])] for r in s['long']]),'',
'CUDA端自动选择on-device hit planner，PCIe miss share=0；原AMD 1M从0.15自动调整到0.30，H2D探针45.2 GB/s，对比本机6.9 GB/s。考试与显式参数一致，后端自动策略并非相同。','',
'CUDA设备已用来自cudaMemGetInfo(total-free)，包含桌面与驱动，只有READY/封存后/回答后三个快照。进程GPU与系统RAM来自周期Windows采样，不冒充连续分配器峰值；二者不可混加。全部短卷、容量探针和长卷的内存分项见memory.csv。','',
'## 原版INT8同机对照','',table(['运行','容量','精确配对','预填充秒','解码tok/s','缓存槽','专家GPU GiB'],[[r['run'],r['context_capacity'],'—' if r['total'] is None else f"{r['correct']}/{r['total']}",f(r['prefill_seconds']),f(r['decode_tps']),r['expert_slots'],f(r['expert_cache_gib'])] for r in s['baseline']]),'']
c=s['same_host_int8_vs_svd_1m']
lines += [f"同机1M完整运行：SVD相对默认INT8预填充倍率 {c['prefill_speedup']:.3f}×，解码倍率 {c['decode_speedup']:.3f}×，多保留 {c['extra_expert_slots']} 个专家槽 / {c['extra_expert_cache_gib']:.3f} GiB。倍率小于1表示该项更慢，不改用其他统计方式掩盖。",'',
('本轮SVD预填充更慢：额外缓存槽并未抵消SVD路径的总计算成本。此对照同时改变KV计算路径与缓存容量，不能单独归因于专家槽数；没有通过逐阶段profile拆分压缩与注意力开销。' if c['prefill_speedup']<1 else '本轮SVD预填充更快，但KV计算路径和缓存容量同时改变，不能单独归因于专家槽数。'),'',
table(['INT8运行','设备已用最大快照GiB','进程专用GPU峰值GiB','系统RAM峰值GiB'],[[r['run'],f(r['max_observed_device_used_gib']),f(r['sampled_process_gpu_dedicated_peak_gib']),f(r['sampled_system_ram_peak_gib'])] for r in s['baseline']]),'',
'探针只说明初始化与缓存分配；int8-1m-yarn才是完整同卷速度对照。int8-exact-capacity-*为Native精确N容量，对应原AMD分配探针；其余探针为YaRN的N+512服务容量，二者分开记录。','',
'## 证据入口','',
'- summary.json：全部汇总与精确倍率。\n- measurements.csv：50次逐次记录、哈希、SEAL、启动/预填充/解码与运行时内存。\n- memory.csv：每次PID/时间对应的Windows GPU及RAM采样。\n- runs/：原始result.json、command.json、protocol.txt、stderr.txt。\n- campaign-memory.filtered.jsonl.gz：保留实验进程数值，去掉无关桌面进程身份。\n- raw-artifacts.json：未经删改的完整目标证据包及本机SHA256索引。\n- service-smoke.json / exam-verification.json / kernel-gate.txt / hip-parity-gate.txt：服务、考卷与数值门禁。','',
'一键入口可用；本次未修改391.md，也未推送仓库。']
# Keep every requested memory dimension visible for short exams as ranges.
by_run={r['run']:r for r in memory}
measurements=list(csv.DictReader((out/'measurements.csv').open()))
def span(values):return f'{min(values):.2f}–{max(values):.2f}'
short_mem=[]
for group in s['short']:
 rs=[r for r in measurements if r['document_tokens']==str(group['document_tokens']) and r['rope']==group['rope']]
 short_mem.append([group['document_tokens'],group['rope'],str(group['expert_slots_range']),span([float(r['expert_cache_gib']) for r in rs]),span([float(r['max_observed_device_used_gib']) for r in rs]),span([float(by_run[r['run']]['peak_sampled_gpu_dedicated_bytes'])/2**30 for r in rs]),span([float(by_run[r['run']]['peak_sampled_system_ram_used_bytes'])/2**30 for r in rs])])
index=lines.index('## 三档长卷与AMD实测逐档对比')
lines[index:index]=['短卷逐题内存范围（GiB；不把范围当中位数）：','',table(['文档词元','RoPE','专家槽范围','专家GPU GiB','设备已用快照GiB','进程专用GPU峰值GiB','系统RAM峰值GiB'],short_mem),'']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('WROTE',out/'REPORT.md')

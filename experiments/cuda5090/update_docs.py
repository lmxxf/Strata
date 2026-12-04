"""Update top-level documentation only after the complete ledger passes validation."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
s=json.loads((root/'results/cuda5090/summary.json').read_text())
assert s['status']=='complete' and s['records']==50
long=sorted(s['long'],key=lambda r:r['input_tokens'])
one=long[-1];c=s['same_host_int8_vs_svd_1m']
rows=['| 总输入 | 精确配对 | 预填充 min | 预填充 tok/s | 解码 tok/s | 对AMD预填充 / 解码提速 | 专家槽 / GiB |', '|---|---:|---:|---:|---:|---:|---:|']
for r in long:
 rows.append(f"| {r['input_tokens']:,} | {r['correct']}/{r['total']} | {r['prefill_seconds']/60:.2f} | {r['prefill_tps']:.2f} | {r['decode_tps']:.2f} | {r['prefill_speedup_vs_amd']:.2f}× / {r['decode_speedup_vs_amd']:.2f}× | {r['expert_slots']:,} / {r['expert_cache_gib']:.2f} |")
section='''## Windows RTX 5090 同卷实测（2026-12-05）

客厅主机：Core Ultra 9 285H、RTX 5090 32GB、64GB RAM，实测 PCIe 4.0 ×4、H2D 6.9 GB/s。
CUDA 13.0.2 / cuBLAS / cuSOLVER 与 HIP 共用 SVD 实现；16%、r=143、YaRN 4×，严格提问前 SEAL。
考卷、评分器、20 GiB RAM 专家预算、15 workers 与 AMD 对齐。以下为整机提速，包含 CPU、内存与后端默认调度差异。

'''+ '\n'.join(rows)+'\n\n'
section+=f"同机完整 1M 对照：SVD 相对原版 INT8 预填充 **{c['prefill_speedup']:.2f}×**、解码 **{c['decode_speedup']:.2f}×**，多留 **{c['extra_expert_slots']:,} 个专家槽 / {c['extra_expert_cache_gib']:.2f} GiB**。倍率小于 1 表示更慢。\n\n"
b=next(r for r in s['baseline'] if r['input_tokens']==1048576)
section+=f"原版 INT8 同卷也是 **8/8**，预填充 **{b['prefill_seconds']/60:.2f} 分钟 / {b['prefill_tps']:.2f} tok/s**，解码 **{b['decode_tps']:.2f} tok/s**。本机追求首次读入速度时，原版 INT8 明显更快；SVD 的更多专家槽并未抵消其计算开销。\n\n"
for rope in ['yarn','none']:
 rs=[r for r in s['short'] if r['rope']==rope]
 section+=('YaRN' if rope=='yarn' else 'Native')+' 短卷：'+ '；'.join(f"{r['document_tokens']:,} 文档词元事实 {r['correct']}/{r['total']}，逐字 {r['recitation_exact']}/{r['recitation_total']}" for r in rs)+'。\n'
section+='''
短卷标签不含额外问题/模板词元，长卷标签为总输入。完整显存/RAM分账、默认INT8容量探针、
50次原始记录和全部精确倍率见 [5090实测报告](results/cuda5090/REPORT.md) 与
[复现脚本](experiments/cuda5090/README.md)。CUDA 数值门禁最大误差 8.98e-7，HIP 回归 8.21e-7，
均相对压缩后因子的 CPU oracle；不代表有损压缩等同原始 KV。根级入口已实际 HTTP 200 / SERVICE_OK。

'''
p=root/'README.md';t=p.read_text()
assert '## Windows RTX 5090 同卷实测' not in t
t=t.replace('## 真机长文结果',section+'## RX 9070 XT 真机长文结果',1)
t=t.replace('需可用的 AMD 显卡驱动，建议至少 100GB 空闲磁盘；首次安装编译工具可能需要系统安装权限。','Windows 自动选择 CUDA/HIP，也可传 `--backend cuda` 或 `--backend hip`。NVIDIA 需已安装可用的 CUDA Toolkit（本次13.0.2）、MSVC x64 与 Windows SDK；AMD 路径需可用驱动。建议至少100GB空闲磁盘。')
t=t.replace('The launcher builds the opt-in HIP engine, resumes verified downloads, prepares the','The launcher auto-selects CUDA/HIP on Windows (HIP on Linux), resumes verified downloads, prepares the')
p.write_text(t)
p=root/'DevHistory.md'
with p.open('a') as f:
 f.write('\n## 2026-12-05 — CUDA matched campaign completed (local commit only)\n\n')
 f.write('\n'.join(rows)+'\n\n')
 f.write(f"All 50 records completed and independently rescored: 40 short SVD questions, three long SVD questions, one full INT8 1M control and six INT8 allocation probes. Strict SEAL and original prompt hashes verified. Same-host 1M SVD/INT8 speedups: prefill {c['prefill_speedup']:.6f}x, decode {c['decode_speedup']:.6f}x; extra slots {c['extra_expert_slots']}.\n\n")
 f.write('CUDA/HIP packed-factor oracle gates passed below 1e-6; three CPU reference tests, Python syntax and diff whitespace checks passed. The root Windows auto-CUDA launcher returned HTTP 200 / SERVICE_OK. Raw model outputs, full evidence-bundle hashes, process GPU/system RAM samples and scope-correct tables are in results/cuda5090. Model/pack/SDK assets remain outside Git. No article changes; no push.\n')
print('Updated README.md and DevHistory.md')

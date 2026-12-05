"""Update user-facing documentation from the final audited sets and service proof."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[2];base=root/'results/svd-fast'
def load(name):
 d=json.loads((base/name/'audit.json').read_text());m={r['run']:r for r in csv.DictReader((base/name/'memory.csv').open())}
 one=next(r for r in d['rows'] if r['input_tokens']==1048576);one['ram']=float(m[one['run']]['peak_sampled_system_ram_used_bytes'])/2**30
 return d,one
cuda,c=load('rtx5090-4k');hip,h=load('amd9070-4k');stock,b=load('rtx5090-int8')
assert cuda['records']==23 and hip['records']==3 and stock['records']==1
assert json.loads((base/'service-smoke.json').read_text())['passed']
short=[]
for n in [4096,32768]:
 rs=[r for r in cuda['rows'] if r['document_tokens']==n];short.append(f"{n:,} 文档词元 {sum(r['correct'] for r in rs)}/{len(rs)}")
section=f'''<!-- SVD_FAST_RESULTS_BEGIN -->
## 最新优化实测（2026-12-05）

**两个速度目标未全部达成。** RTX 5090 的 4K 分段 SVD 1M 首读为 {c['prefill_seconds']/60:.2f} 分钟，
紧接着测的原版 INT8 为 {b['prefill_seconds']/60:.2f} 分钟，预填充基本持平；
末尾完整 4,096 词块为 {c['last_full_pp_seconds']:.3f} 秒，仍未达到 <3 秒。
SVD 解码为 {c['decode_tps']:.2f} tok/s，对照为 {b['decode_tps']:.2f} tok/s。

| 主机 / KV | 1M 八针 | 预填充 min | 解码 tok/s | 专家槽 | 系统 RAM 采样峰值 GiB |
|---|---:|---:|---:|---:|---:|
| RTX 5090 / SVD 4K 段 | {c['correct']}/8 | {c['prefill_seconds']/60:.2f} | {c['decode_tps']:.2f} | {c['expert_slots']:,} | {c['ram']:.2f} |
| RTX 5090 / 原版 INT8 | {b['correct']}/8 | {b['prefill_seconds']/60:.2f} | {b['decode_tps']:.2f} | {b['expert_slots']:,} | {b['ram']:.2f} |
| RX 9070 XT / SVD 4K 段 | {h['correct']}/8 | {h['prefill_seconds']/60:.2f} | {h['decode_tps']:.2f} | {h['expert_slots']:,} | {h['ram']:.2f} |

AMD 相对早期 168.37 分钟的 1M 记录约快 {10102.2476368/h['prefill_seconds']:.2f}×，但 Windows 预算与桌面显存占用也有变化，
不能把全部倍率归因于 kernel。CUDA 短卷：{'；'.join(short)}，未通过项原样保留。

8K/16K 压缩段变体固定 rank143、预填充4096并严格封存，在本次1M卷分别仅得 **5/8、0/8**，
未采用为默认，也不推荐用它们的耗时宣称胜利。正常入口仍是4K分段；当前根级入口已实测
**HTTP 200 / SERVICE_OK**，服务使用的可执行文件哈希与冻结版模型测试一致。

代码改动包括持久化句柄/工作区、CUDA十二层联合封存、矩阵单元注意力及近零谱值的数值稳定修复。
数值门禁与模型质量分开验收；历史压缩因子、精确尾部、工作区和专家缓存也分开记账。

[完整实测报告与失败案例](results/svd-fast/REPORT.md) · [复现脚本](experiments/svd-fast/README.md) · [最终核验](results/svd-fast/final-validation.json)
<!-- SVD_FAST_RESULTS_END -->

'''
p=root/'README.md';text=p.read_text()
if '<!-- SVD_FAST_RESULTS_BEGIN -->' in text:
 a=text.index('<!-- SVD_FAST_RESULTS_BEGIN -->');z=text.index('<!-- SVD_FAST_RESULTS_END -->',a)+len('<!-- SVD_FAST_RESULTS_END -->');text=text[:a]+section.rstrip()+text[z:]
else:
 i=text.index('\n')+1;text=text[:i]+'\n'+section+text[i:]
text=text.replace('## Windows RTX 5090 同卷实测（2026-12-05）','## 首次 CUDA 移植结果（历史记录）').replace('## RX 9070 XT 真机长文结果','## 早期 HIP 原型结果（历史记录）').replace('## 显存与质量账本','## 早期实现的显存与质量账本（历史）').replace('**1M 预填充实际需要约 168 分钟，不是秒读。**','**这一历史原型的 1M 预填充需要约 168 分钟。**')
a=text.index('## English summary');z=text.index('\n---\n',a)
text=text[:a]+f'''## English summary

The frozen Windows 4K-segment SVD implementation keeps 1M retrieval at {c['correct']}/8 on RTX5090
and {h['correct']}/8 on RX9070 XT. RTX5090 prefill is essentially tied with stock INT8
({c['prefill_seconds']/60:.2f} vs {b['prefill_seconds']/60:.2f} minutes); the last full block is {c['last_full_pp_seconds']:.3f}s,
so the requested speed thresholds were not fully met. Decode is faster in the paired run.
The authorized 8K/16K segment variants failed retrieval quality and remain experimental.
The root Windows launcher passed HTTP200 / SERVICE_OK without an engine override.
See the audited report for memory scopes, environmental differences, failed cases and raw outputs.
Linux full-model service execution was not validated in this campaign.
''' +text[z:]
p.write_text(text)
with (root/'DevHistory.md').open('a') as f:
 f.write(f'''\n### Frozen shared-source final regression and delivery\n\nCUDA:23 SVD exams plus a contemporaneous untouched INT8 control. 1M SVD {c['prefill_seconds']:.7f}s, {c['decode_tps']:.7f} decode tok/s, {c['correct']}/8; stock {b['prefill_seconds']:.7f}s, {b['decode_tps']:.7f} tok/s, {b['correct']}/8. Final full PP block {c['last_full_pp_seconds']:.3f}s. Prefill is tied; the requested substantial prefill advantage and <3s final-block target were NOT achieved.\n\nHIP final shared source: three long exams; 1M {h['prefill_seconds']:.7f}s, {h['decode_tps']:.7f} tok/s, {h['correct']}/8, {h['expert_slots']} expert slots. Preserve the earlier candidate separately; final desktop memory competition differs. Raw counters and startup WDDM-budget logs are not conflated with allocator usage.\n\nRoot launcher HTTP200/SERVICE_OK passed with the exact tested CUDA executable hash and no engine override. Source fingerprints, original exam hashes, strict SEAL and independent scoring were checked. Larger segments remain opt-in failed variants. Local commit only; no push and no article changes.\n''')
print('Updated README.md and DevHistory.md')

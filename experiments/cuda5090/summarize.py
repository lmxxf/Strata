"""Summarize actual completed records, preserving GPU accounting scopes and exact AMD ratios."""
import argparse,csv,json,re,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/svd-int8'))
from blind_scoring import facts
from needle_score import score
p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--partial',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
expected=json.loads((Path(__file__).parent/'exam_hashes.json').read_text())
rows=[];records=[]
provenance=json.loads((a.output/'build-provenance.json').read_text(encoding='utf-8-sig')) if (a.output/'build-provenance.json').exists() else None
for file in sorted(a.runs.glob('*/result.json')):
 d=json.loads(file.read_text(encoding='utf-8-sig'));records.append(d)
 if provenance is not None:assert d['engine_sha256']==provenance['baseline_sha256' if d['kv']=='int8' else 'svd_sha256'],file
 if d['status'] not in ['ready','completed'] or d['returncode']!=0:raise RuntimeError(str(file))
 cmd=json.loads((file.parent/'command.json').read_text(encoding='utf-8-sig'))['argv']
 assert cmd[cmd.index('--resident-budget-gib')+1] in ['20','20.0']
 assert cmd[cmd.index('--vram-reserve-mib')+1]=='512'
 mem=d['runtime_device_memory'];ready=mem['ready'];row=dict(run=file.parent.name,status=d['status'],context_capacity=d['context_capacity'],startup_seconds=d.get('startup_seconds'),kv=d['kv'],rope=d['rope'],document_tokens=None,input_tokens=None,correct=None,total=None,fact_fraction=None,exact_recitation=None,prefill_seconds=d.get('prefill_seconds'),prefill_tps=d.get('prefill_tps'),decode_tps=d.get('decode_tps'),expert_slots=ready['expert_slots'],expert_cache_gib=ready['expert_cache_bytes']/2**30,ready_device_used_gib=ready['used_device_bytes']/2**30,max_observed_device_used_gib=max(m['used_device_bytes'] for m in mem.values())/2**30,engine_pid=d['engine_pid'],engine_sha256=d['engine_sha256'],prompt_sha256=None,seal=None)
 if d['status']=='completed':
  m=d['input'];row.update(document_tokens=m['document_tokens'],input_tokens=m['input_tokens'],prompt_sha256=m['prompt_sha256'])
  key=('input-'+('256k' if m['input_tokens']==262144 else '512k' if m['input_tokens']==524288 else '1m')) if 'expected' in m else ('blind-'+('4k' if m['document_tokens']==4096 else '32k')+'/'+m['case']['id'])
  assert expected[key]==m['prompt_sha256']
  assert d['cached_document_tokens']==m['document_tokens']
  if d['kv']=='svd-int8':
   assert d['balance'] and d['budget']==.16
   assert d['document_seal']=='SEALED '+str(m['document_tokens']);row['seal']=d['document_seal']
  if 'expected' in m:
   matches,_=score(m['expected'],d['answer']);assert matches==d['matches'];row.update(correct=sum(matches),total=len(matches))
  else:
   fraction,ok=facts(m['case'],dict(output=d['answer'],stop_reason='eos' if d['answer_done'].split()[5]=='stop' else d['answer_done'].split()[5]));assert ok==d['historical_all_facts_correct'];row.update(correct=int(ok),total=1,fact_fraction=fraction,exact_recitation=d['exact_match'] if m['case']['id'].endswith('_exact') else None)
 rows.append(row)
if not a.partial:assert len(rows)==50,len(rows)
with (a.output/'measurements.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
short=[]
for rope in ['yarn','none']:
 for n in [4096,32768]:
  rs=[r for r in rows if r['document_tokens']==n and r['rope']==rope]
  if not rs:continue
  if not a.partial:assert len(rs)==10
  short.append(dict(document_tokens=n,rope=rope,correct=sum(r['correct'] for r in rs),total=len(rs),input_range=[min(r['input_tokens'] for r in rs),max(r['input_tokens'] for r in rs)],prefill_seconds_median=statistics.median(r['prefill_seconds'] for r in rs),prefill_tps_median=statistics.median(r['prefill_tps'] for r in rs),decode_tps_median=statistics.median(r['decode_tps'] for r in rs),expert_slots_range=[min(r['expert_slots'] for r in rs),max(r['expert_slots'] for r in rs)],recitation_exact=sum(bool(r['exact_recitation']) for r in rs if r['exact_recitation'] is not None),recitation_total=sum(r['exact_recitation'] is not None for r in rs)))
amd={262144:(502.2546812999526,24.508802744985907),524288:(1504.5046774999819,20.85107122378412),1048576:(10102.247636800006,15.330761172292204)}
long=[]
for r in rows:
 if r['kv']=='svd-int8' and r['input_tokens'] in amd:
  sec,tps=amd[r['input_tokens']];long.append(dict(**r,prefill_speedup_vs_amd=sec/r['prefill_seconds'],decode_speedup_vs_amd=r['decode_tps']/tps))
summary=dict(status='partial' if a.partial else 'complete',records=len(rows),short=short,long=long,baseline=[r for r in rows if r['kv']=='int8'],memory_scope='runtime_device_memory is CUDA MemGetInfo device-wide usage including desktop, snapshots only, not process VRAM or a continuous peak. WDDM process and RAM sampled peaks are separately joined by memory_report.py.')
(a.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))

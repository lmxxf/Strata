"""Independently verify original exams, strict SEAL, CLI settings and PP timings."""
import argparse,csv,hashlib,json,re,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'experiments/svd-int8'))
from blind_scoring import facts
from needle_score import score
p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--host',required=True);p.add_argument('--kv',choices=['svd-int8','int8'],default='svd-int8');p.add_argument('--segment',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
hashes=json.loads((root/'experiments/cuda5090/exam_hashes.json').read_text());rows=[];failed=[]
for file in sorted(a.runs.glob('*/result.json')):
 d=json.loads(file.read_text(encoding='utf-8-sig'));m=d['input'];command=json.loads((file.parent/'command.json').read_text(encoding='utf-8-sig'));argv=command['argv']
 assert d['status']=='completed' and d['returncode']==0,file
 assert d['kv']==a.kv and d['rope']=='yarn',file
 if a.kv=='svd-int8':assert d['budget']==.16 and d['balance'],file
 for flag,value in [('--prefill','4096'),('--pool-workers','15'),('--vram-reserve-mib','512'),('--lookup-max-t','0'),('--suffix-draft','0'),('--short-read','0'),('--adapt-every','0'),('--rope-scaling','yarn'),('--rope-scale','4'),('--yarn-orig-ctx','262144'),('--max-context',str(d['context_capacity']))]:assert argv[argv.index(flag)+1]==value,(file,flag)
 assert float(argv[argv.index('--resident-budget-gib')+1])==20
 assert command['environment'].get('STRATA_PREFILL_CPU_SHARE_NT') is None,'Diagnostic CPU policy must not enter main results'
 assert d['cached_document_tokens']==m['document_tokens']
 if a.kv=='svd-int8':assert d['document_seal']==f"SEALED {m['document_tokens']}"
 if 'expected' in m:
  label={262144:'256k',524288:'512k',1048576:'1m'}[m['input_tokens']];key='input-'+label
  matches,_=score(m['expected'],d['answer']);assert matches==d['matches'];correct=sum(matches);total=len(matches)
 else:
  key='blind-'+('4k' if m['document_tokens']==4096 else '32k')+'/'+m['case']['id']
  frac,ok=facts(m['case'],dict(output=d['answer'],stop_reason='eos' if d['answer_done'].split()[5]=='stop' else d['answer_done'].split()[5]))
  assert ok==d['historical_all_facts_correct'];correct=int(ok);total=1
  if not ok:failed.append(dict(run=file.parent.name,answer=d['answer'],fact_fraction=frac))
 assert hashes[key]==m['prompt_sha256'],file
 assert d['context_capacity']==(m['input_tokens']+512 if 'expected' in m else m['document_tokens']+4096),file
 log=(file.parent/'stderr.txt').read_text(encoding='utf-8-sig',errors='replace')
 alloc=re.findall(r'SVD: rank=(\d+) segments=(\d+) main_capacity_bytes=(\d+) tail_bytes=(\d+)(?: segment_tokens=(\d+) coordinate_rows=(\d+))?',log)
 if a.kv=='svd-int8':assert len(alloc)==12 and all(int(x[0])==143 for x in alloc),file
 for x in alloc:
  if x[4]:assert int(x[4])==a.segment
  else:assert a.segment==4096
  if a.segment>4096:assert int(x[2])<=.16*4*int(x[5])*512
 budget=re.search(r'Windows budgets (\d+) of this card',log)
 pp=[(0,0)]
 for line in (file.parent/'protocol.txt').read_text(encoding='utf-8-sig').splitlines():
  x=line.split()
  if len(x)>3 and x[0]=='PP' and int(x[2])==m['document_tokens']+1:pp.append((int(x[1]),float(x[3])))
 blocks=[(y[0],(y[1]-x[1])/1000) for x,y in zip(pp,pp[1:]) if y[0]-x[0]==4096]
 memory=d['runtime_device_memory'];ready=memory['ready']
 rows.append(dict(host=a.host,kv=a.kv,segment_tokens=a.segment,context_capacity=d['context_capacity'],run=file.parent.name,document_tokens=m['document_tokens'],input_tokens=m['input_tokens'],correct=correct,total=total,exact_recitation=d.get('exact_match') if m.get('case',{}).get('id','').endswith('_exact') else None,startup_seconds=d['startup_seconds'],seal_seconds=d.get('seal_seconds',0),prefill_seconds=d['prefill_seconds'],prefill_tps=d['prefill_tps'],decode_tps=d['decode_tps'],generated_tokens=int(d['answer_done'].split()[1]),stop_reason=d['answer_done'].split()[5],last_full_pp_seconds=blocks[-1][1] if blocks else None,last_full_pp_position=blocks[-1][0] if blocks else None,last_16_full_pp_max_seconds=max(x[1] for x in blocks[-16:]) if blocks else None,startup_wddm_budget_mib=int(budget[1]) if budget else None,expert_slots=ready['expert_slots'],expert_cache_gib=ready['expert_cache_bytes']/2**30,engine_total_minus_free_snapshot_max_gib=max(x['used_device_bytes'] for x in memory.values())/2**30,packed_history_gib=sum(int(x[2]) for x in alloc)/2**30 if alloc else None,packed_fraction_of_requested_capacity=sum(int(x[2]) for x in alloc)/(12*4*512*d['context_capacity']) if alloc else None,exact_tail_gib=sum(int(x[3]) for x in alloc)/2**30 if alloc else None,engine_sha256=d['engine_sha256'],prompt_sha256=m['prompt_sha256'],engine_pid=d['engine_pid']))
assert rows,'no completed records'
assert len({r['engine_sha256'] for r in rows})==1,'Mixed executable versions in one result set'
with (a.output/'measurements.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(a.output/'audit.json').write_text(json.dumps(dict(host=a.host,kv=a.kv,segment_tokens=a.segment,records=len(rows),independent_scoring='passed',input_hashes='passed',strict_seal='passed' if a.kv=='svd-int8' else 'not_applicable',fixed_cli='passed',failed_short_cases=failed,rows=rows),ensure_ascii=False,indent=2)+'\n')
print(a.host,a.segment,'verified',len(rows),'records; failed short cases',len(failed))

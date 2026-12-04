"""Publish raw model records, sanitized memory samples, and scope-correct summary tables."""
import csv,gzip,hashlib,json,shutil,subprocess,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];raw=ROOT/'.strata-1m/cuda5090-raw';out=ROOT/'results/cuda5090';snapshot=raw/'final'
with tarfile.open(raw/'final.tar.gz') as t:t.extractall(snapshot,filter='data')
data=snapshot/'cuda-results';assert (data/'complete.json').exists()
shutil.copytree(data/'runs',out/'runs',dirs_exist_ok=True)
for name in ['service-smoke.json','exam-verification.json','complete.json','kernel-gate.stdout.txt','kernel-gate.stderr.txt','kernel-gate.exit.txt','oneclick.stdout.txt','campaign.stdout.txt','campaign.stderr.txt','campaign.exit.txt','main-campaign.stdout.txt','main-campaign.stderr.txt','main-campaign.exit.txt','main-complete.json']:
 if (data/name).exists():shutil.copy2(data/name,out/name)
for folder in ['preparation','oneclick']:
 for p in (snapshot/folder).glob('*'):
  if not p.is_file():continue
  dest=out/folder/p.name;dest.parent.mkdir(exist_ok=True)
  if p.stat().st_size>400000:
   with p.open('rb') as s,gzip.open(str(dest)+'.gz','wb') as f:shutil.copyfileobj(s,f)
  elif p.name!='service.samples.jsonl':shutil.copy2(p,dest)
# Full original guardian log remains in the ignored, hash-indexed raw bundle.
# Preserve all counters for experiment processes; omit unrelated desktop process identities.
pids={json.loads(p.read_text(encoding='utf-8-sig'))['engine_pid'] for p in (out/'runs').glob('*/result.json')}
filtered=raw/'campaign-memory.filtered.jsonl'
with filtered.open('w',encoding='utf-8') as f:
 for line in (data/'campaign.samples.jsonl').read_text(encoding='utf-8-sig').splitlines():
  x=json.loads(line.lstrip('\ufeff'))
  x['gpu_owners']=[v for v in x.get('gpu_owners',[]) if v.get('pid') in pids]
  x['processes']=[v for v in x.get('processes',[]) if v.get('Id') in pids]
  x['unknown_count']=len(x.pop('unknown',[]));f.write(json.dumps(x,ensure_ascii=False)+'\n')
with filtered.open('rb') as s,gzip.open(out/'campaign-memory.filtered.jsonl.gz','wb') as f:shutil.copyfileobj(s,f)
subprocess.run([sys.executable,str(ROOT/'experiments/svd-int8/memory_report.py'),str(out/'runs'),'--samples',str(filtered),'--output',str(out/'memory.csv')],check=True)
subprocess.run([sys.executable,str(Path(__file__).parent/'summarize.py'),'--runs',str(out/'runs'),'--output',str(out)],check=True)
summary=json.loads((out/'summary.json').read_text());mem={r['run']:r for r in csv.DictReader((out/'memory.csv').open())}
for r in summary['long']+summary['baseline']:
 m=mem[r['run']]
 for src,dst in [('peak_sampled_gpu_dedicated_bytes','sampled_process_gpu_dedicated_peak_gib'),('peak_sampled_gpu_shared_bytes','sampled_process_gpu_shared_peak_gib'),('peak_sampled_system_ram_used_bytes','sampled_system_ram_peak_gib'),('peak_process_working_set_bytes','process_peak_working_set_gib')]:
  r[dst]=float(m[src])/2**30 if m[src] else None
summary['same_host_int8_vs_svd_1m']={}
b=next(r for r in summary['baseline'] if r['input_tokens']==1048576);s=next(r for r in summary['long'] if r['input_tokens']==1048576)
summary['same_host_int8_vs_svd_1m']=dict(prefill_speedup=b['prefill_seconds']/s['prefill_seconds'],decode_speedup=s['decode_tps']/b['decode_tps'],extra_expert_slots=s['expert_slots']-b['expert_slots'],extra_expert_cache_gib=s['expert_cache_gib']-b['expert_cache_gib'])
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'raw-artifacts.json').write_text(json.dumps(dict(local_bundle=str(raw/'final.tar.gz'),bundle_sha256=hashlib.sha256((raw/'final.tar.gz').read_bytes()).hexdigest(),target_raw='rtx5090:C:/Strata-Lab/cuda-results',target_inputs='rtx5090:C:/Strata-Lab/svd-inputs',source_exams='amd9070:C:/Strata-Lab/svd-inputs',note='Full raw evidence retained locally and on target; Git carries raw model records and sanitized compressed guardian data.'),indent=2))
print('FINALIZED',len(list((out/'runs').glob('*/result.json'))))

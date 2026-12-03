"""Join completed inference records with sampled Windows counters and engine allocations.
Counter maxima are sampled, not an allocator-wide high-water mark.
"""
import argparse,csv,json,re
from datetime import datetime
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('runs');p.add_argument('--samples',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args()
samples=[]
for source in a.samples:
 for line in Path(source).read_text(encoding='utf-8-sig').splitlines():
  try:
   x=json.loads(line.lstrip('\ufeff'));x['_time']=datetime.fromisoformat(x['time']);samples.append(x)
  except (ValueError,KeyError):continue
rows=[]
for result in sorted(Path(a.runs).rglob('result.json')):
 d=json.loads(result.read_text(encoding='utf-8-sig'));pid=d.get('engine_pid')
 if not pid or not d.get('finished_at'):continue
 begin=datetime.fromisoformat(d['started_at']);end=datetime.fromisoformat(d['finished_at'])
 selected=[x for x in samples if begin<=x['_time']<=end]
 owned=[p for x in selected for p in x.get('processes',[]) if p.get('Id')==pid]
 gpu=[p for x in selected for p in x.get('gpu_owners',[]) if p.get('pid')==pid]
 text=(result.parent/'stderr.txt').read_text(encoding='utf-8-sig',errors='replace')
 proto=(result.parent/'protocol.txt').read_text(encoding='utf-8-sig',errors='replace')
 info={}
 for line in proto.splitlines():
  if line.startswith('INFO '):info.update(dict(w.split('=',1) for w in line.split()[1:] if '=' in w))
 allocated=re.findall(r'SVD: rank=(\d+) segments=(\d+) main_capacity_bytes=(\d+) tail_bytes=(\d+)',text)
 n=int(d['context_capacity'])
 row=dict(run=result.parent.name,status=d.get('status'),engine_pid=pid,context_capacity=n,sample_count=len(selected),expert_slots=info.get('expert_slots'),expert_cache_mib=info.get('expert_cache_mib'),vram_free_at_ready_mib=info.get('vram_free_mib'),ram_expert_mib=info.get('arena_mib'),svd_layers_logged=len(allocated),svd_main_capacity_bytes=sum(int(x[2]) for x in allocated) if allocated else None,svd_exact_tail_bytes=sum(int(x[3]) for x in allocated) if allocated else None,indexer_payload_bytes=12*(n//4+2)*128*4,rope_payload_bytes=n*32*4*2,gdn_state_payload_bytes=36*(128*48*128+10240*3)*4,page_table_payload_bytes=12*((n+3)//4)*4,peak_sampled_gpu_dedicated_bytes=max((x.get('dedicated',0) for x in gpu),default=None),peak_sampled_gpu_shared_bytes=max((x.get('shared',0) for x in gpu),default=None),peak_process_working_set_bytes=max(((x.get('PeakWorkingSet64') or 0) for x in owned),default=None),peak_process_private_commit_bytes=max(((x.get('PrivateMemorySize64') or 0) for x in owned),default=None),peak_sampled_system_ram_used_bytes=max(((int(x['total_ram_kib'])-int(x['free_ram_kib']))*1024 for x in selected),default=None))
 rows.append(row)
if not rows:raise SystemExit('No runs with PID/time provenance matched')
with open(a.output,'w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print(f'Wrote {len(rows)} memory records; payload formulas are separate from sampled counters.')

"""Read-only campaign status; incomplete result writes are ignored."""
import json
from pathlib import Path
root=Path('C:/Strata-Lab/cuda-results')
rows=[]
for p in (root/'runs').glob('*/result.json'):
 try:d=json.loads(p.read_text(encoding='utf-8-sig'))
 except (ValueError,OSError):continue
 ready=d.get('runtime_device_memory',{}).get('ready',{})
 rows.append(dict(job=p.parent.name,status=d['status'],score=d.get('historical_all_facts_correct',d.get('correct')),prefill_s=d.get('prefill_seconds'),decode_tps=d.get('decode_tps'),slots=ready.get('expert_slots'),cache_gib=ready.get('expert_cache_bytes',0)/2**30,device_used_gib=ready.get('used_device_bytes',0)/2**30,finished=d.get('finished_at'),error=d.get('error')))
rows.sort(key=lambda x:x['finished'] or '')
print('COMPLETED_RESULTS',len(rows));print(json.dumps(rows[-6:],ensure_ascii=False,indent=2))
p=root/'campaign.stdout.txt'
if p.exists():print('\n'.join(p.read_text(encoding='utf-8-sig',errors='replace').splitlines()[-5:]))
for name in ['campaign.guard-error.txt','campaign.exit.txt']:
 if (root/name).exists():print(name,(root/name).read_text(encoding='utf-8-sig',errors='replace'))

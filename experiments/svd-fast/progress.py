import json
from pathlib import Path
root=Path('C:/Strata-Lab/svd-fast-results')
for p in (root/'fast-v1').glob('*/result.json'):
 d=json.loads(p.read_text(encoding='utf-8-sig'));print(p.parent.name,d.get('status'),d.get('correct'),d.get('prefill_seconds'),d.get('decode_tps'))
f=root/'fast-v1.stdout.txt'
if f.exists():print('\n'.join(f.read_text(encoding='utf-8-sig',errors='replace').splitlines()[-4:]))
for n in ['fast-v1.guard-error.txt','fast-v1.exit.txt']:
 f=root/n
 if f.exists():print(n,f.read_text(encoding='utf-8-sig'))

import json
from pathlib import Path
root=Path('C:/Strata-Lab/svd-fast-results')
for tag in ['fast-final','stock-final']:
 fs=list((root/tag).glob('*/result.json'));print(tag,'completed',len(fs))
 for p in fs:
  d=json.loads(p.read_text(encoding='utf-8-sig'))
  if d.get('input',{}).get('input_tokens')==1048576:print(p.parent.name,d['status'],d.get('correct'),d.get('prefill_seconds'),d.get('decode_tps'))

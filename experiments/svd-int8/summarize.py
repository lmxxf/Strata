"""Collect actual run result.json files. Missing/failed runs stay visibly incomplete."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);a=p.parse_args()
rows=[]
for file in sorted(Path(a.directory).rglob('result.json')):
 d=json.loads(file.read_text(encoding='utf-8-sig'))
 row=dict(path=str(file),status=d.get('status'),kv=d.get('kv'),rope=d.get('rope'),budget=d.get('budget'),context_capacity=d.get('context_capacity'),input_tokens=d.get('input',{}).get('input_tokens'),case_id=d.get('case_id'),correct=d.get('correct'),total=len(d.get('matches',[])),exact_match=d.get('exact_match'),prefill_seconds=d.get('prefill_seconds'),prefill_tps=d.get('prefill_tps'),decode_tps=d.get('decode_tps'),engine_sha256=d.get('engine_sha256'),error=d.get('error'))
 rows.append(row)
if not rows:raise SystemExit('No run results found; refusing to produce an empty success table')
with open(a.output,'w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(f'Collected {len(rows)} actual run records')

"""Collect actual runs; distinguish original fact scoring from literal keywords."""
import argparse,csv,json
from pathlib import Path
from blind_scoring import facts
from needle_score import score as score_needles
p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);a=p.parse_args()
rows=[]
for file in sorted(Path(a.directory).rglob('result.json')):
 d=json.loads(file.read_text(encoding='utf-8-sig'));inp=d.get('input',{})
 fraction=all_correct=recitation=None
 needle_hits=score_needles(inp['expected'],d.get('answer',''))[0] if 'expected' in inp else None
 if 'case' in inp and d.get('status')=='completed':
  fraction,all_correct=facts(inp['case'],dict(output=d['answer'],stop_reason='eos' if d['answer_done'].split()[5]=='stop' else 'length'))
  if inp['case']['id'].endswith('_exact'):recitation=d.get('exact_match')
 row=dict(path=str(file),status=d.get('status'),test_kind='needles' if 'expected' in inp else 'dense_qa' if 'case' in inp else 'allocation_probe' if d.get('status')=='ready' else 'uncompleted',kv=d.get('kv'),rope=d.get('rope'),budget=d.get('budget') if d.get('kv')=='svd-int8' else None,balance=d.get('balance',False),context_capacity=d.get('context_capacity'),input_tokens=inp.get('input_tokens'),case_id=d.get('case_id'),needle_correct=sum(needle_hits) if needle_hits is not None else None,needle_total=len(inp.get('expected',[])) or None,historical_fact_fraction=fraction,historical_all_facts_correct=all_correct,exact_recitation=recitation,literal_keyword_hits=d.get('correct') if 'case' in inp else None,prefill_seconds=d.get('prefill_seconds'),seal_seconds=d.get('seal_seconds'),prefill_tps=d.get('prefill_tps'),decode_tps=d.get('decode_tps'),engine_sha256=d.get('engine_sha256'),error=d.get('error'))
 rows.append(row)
if not rows:raise SystemExit('No actual run results found')
with open(a.output,'w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print(f'Collected {len(rows)} actual run records')

"""Read raw run_protocol receipts without relying on rounded console summaries."""
from pathlib import Path
import json, re, sys
root=Path(sys.argv[1])
rows={}
refs={}
import hashlib
for mode in (sys.argv[2:] or ['capture','eager','ssd','predict','pieces']):
    path=root/mode
    if not (path/'result.json').exists():continue
    r=json.loads((path/'result.json').read_text())
    if r['status']!='completed':print(mode,r.get('error'),file=sys.stderr);continue
    mem=r['runtime_device_memory']['ready']
    log=(path/'stderr.txt').read_text(errors='replace')
    row={k:r[k] for k in ('correct','engine_sha256','prefill_seconds','prefill_tps','decode_tps','cached_document_tokens','answer_done')}
    row.update(slots=mem['expert_slots'],expert_gib=mem['expert_cache_bytes']/2**30,
               prompt_sha256=r['input']['prompt_sha256'],tokens=len(r['output_ids']))
    row['timed_total_seconds']=r['prefill_seconds']+r['decode_ms']/1000
    row['protocol_wall_seconds']=r['document_wall_seconds']+r['question_generation_wall_seconds']
    row['seal_seconds']=r.get('seal_seconds',0)
    row['switch_ms']=list(map(float,re.findall(r'FlashKV switch .*?ms=([0-9.]+)',log)))
    row['swap_events']=[line for line in log.splitlines() if line.startswith(('FlashKV request','FlashKV restore','FlashKV loan','FlashKV resident','FlashKV switch','FlashKV fallback'))]
    for field in ('output_ids','followup_ids','restore_ids'):
        if field not in r:continue
        ids=r[field]
        row[field+'_sha256']=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        row[field+'_count']=len(ids)
        row[field+'_equal']=ids==refs.setdefault((row['prompt_sha256'],field),ids)
    hit=re.findall(r'decode expert cache hit rate: ([\d.]+)%',log)
    if hit:row['expert_hit_pct']=float(hit[0])
    stats=re.search(r'FlashKV lens published=([0-9]+) completed_before_resolve=([0-9]+)',log)
    if stats:row.update(published=int(stats[1]),completed_before_resolve=int(stats[2]))
    for phase,fields in re.findall(r'FlashKV (decode|prompt) (calls=.*)',log):
        data={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',fields)}
        data['disk_sectors']=data['miss']+data['predicted']-data['useful']
        data['hit_pct']=100*data['hit']/(data['hit']+data['miss'] or 1)
        row[phase]=data
    reference=refs.setdefault(row['prompt_sha256'],r['output_ids'])
    row['identical_output_ids']=reference==r['output_ids']
    rows[mode]=row
print(json.dumps(rows,indent=2))

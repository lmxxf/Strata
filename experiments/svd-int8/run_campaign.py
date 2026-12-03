"""Serial campaign runner. Run under the same GPU guardian; never parallelize GPU jobs."""
import argparse,json,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);a=p.parse_args()
plan=json.loads(Path(a.plan).read_text(encoding='utf-8'))
for job in plan:
 output=Path(job['args'][job['args'].index('--output')+1])/'result.json'
 if output.exists():
  previous=json.loads(output.read_text(encoding='utf-8'))
  if previous.get('status') in ('ready','completed') and previous.get('returncode')==0:
   print(json.dumps({'event':'reuse_completed','name':job['name']}),flush=True);continue
 print(json.dumps({'event':'start','name':job['name']}),flush=True)
 rc=subprocess.call([sys.executable,str(Path(__file__).with_name('run_protocol.py'))]+job['args'])
 print(json.dumps({'event':'end','name':job['name'],'returncode':rc}),flush=True)
 if rc and not job.get('allow_failure',False):raise SystemExit(rc)
 time.sleep(5)

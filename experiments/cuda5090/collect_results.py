"""Archive all target-side evidence; invoke after the campaign ends for a final bundle."""
import argparse,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args();lab=Path('C:/Strata-Lab');root=lab/'cuda-results'
if not a.partial:assert (root/'complete.json').exists(),'campaign not finished'
with tarfile.open(lab/'cuda-results.tar.gz','w:gz') as t:
 t.add(root,arcname='cuda-results')
 for name in ['cuda-driver.log','build-cuda.log','build-complete.json','install-cuda-python.log','transfer-lan.log','transfer-cuda.log','cuda-plan.json']:
  path=lab/name
  if path.exists():t.add(path,arcname='preparation/'+name)
 for name in ['build.json','server.json','engine.log','service.samples.jsonl','service.stdout.txt','service.stderr.txt','service-launch.log']:
  path=lab/'Strata/.strata-1m'/name
  if path.exists():t.add(path,arcname='oneclick/'+name)
print('BUNDLE', (lab/'cuda-results.tar.gz').stat().st_size)

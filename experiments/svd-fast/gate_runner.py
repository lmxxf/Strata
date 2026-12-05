"""Run gates only after all builds and model jobs have stopped on this GPU."""
import sys,subprocess,json
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import environment
env=environment();exe=root.parent/'build-svd-fast-kernel/svd-test.exe'
for mode in (['auto'] if '--quick' in sys.argv else ['two_pass','sparse','auto']):
 for k in ['STRATA_SVD_SPARSE','STRATA_SVD_TWO_PASS','STRATA_SVD_AUTO']:env.pop(k,None)
 env['STRATA_SVD_'+mode.upper()]='1'
 for fixture in (['groups8','small'] if '--quick' in sys.argv else ['clustered','groups64','uniform']):
  print(json.dumps(dict(mode=mode,fixture=fixture)),flush=True)
  r=subprocess.run([str(exe),'balance']+([] if fixture=='uniform' else [fixture]),env=env,timeout=300)
  if r.returncode:sys.exit(r.returncode)

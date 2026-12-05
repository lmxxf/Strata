"""Diagnostic only: fixed 32K exam, 1M capacity, same 15 workers; vary dispatch NT."""
import copy,json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];lab=root.parent;out=lab/'svd-fast-results/policy-probes';out.mkdir(exist_ok=True)
plan=json.loads((lab/'cuda-plan.json').read_text());template=next(r for r in plan if r['name']=='svd-32k-yarn-dense_qa0')
for kv,nt in [('svd-int8',32),('svd-int8',64),('int8',64)]:
 name=f'{kv}-nt{nt}';args=copy.deepcopy(template['args']);exe=lab/'svd-fast-results/strata-fast.exe' if kv=='svd-int8' else lab/'build-cuda-baseline/strata.exe'
 for key,value in [('--engine',str(exe)),('--output',str(out/name)),('--context','1049088'),('--kv',kv)]:args[args.index(key)+1]=value
 env=os.environ.copy();env['STRATA_PREFILL_CPU_SHARE_NT']=str(nt);env['STRATA_SVD_TWO_PASS']='1'
 print('PROBE',name,flush=True);subprocess.run([sys.executable,'-u',str(root/'experiments/svd-int8/run_protocol.py')]+args,env=env,check=True)

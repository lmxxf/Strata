"""Same AMD exam bytes and fixed CLI settings; additional YaRN short tests requested by Zero."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];lab=Path('C:/Strata-Lab')
inputs=lab/'svd-inputs';outputs=lab/'cuda-results/runs';data=lab/'Strata-data';plan=[]
def add(name,n,kv='svd-int8',rope='yarn',folder=None,probe=False,capacity=None):
 exe=lab/('build-cuda-baseline' if kv=='int8' else 'build-cuda-svd')/'strata.exe'
 args=['--engine',str(exe),'--model',str(data/'models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf'),'--ple',str(data/'models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf'),'--pack',str(data/'packs/q2_0'),'--profile',str(ROOT/'terminal/data/expert-profile.bin'),'--output',str(outputs/name),'--context',str(capacity if capacity is not None else (n+512 if n>=262144 else n+4096)),'--kv',kv,'--budget','0.16','--balance','--rope',rope,'--reserve-mib','512','--resident-budget-gib','20','--new-tokens','192','--memory-telemetry']
 if probe:args+=['--probe']
 else:args+=['--input',str(folder)]
 plan.append(dict(name=name,args=args))
for n in [262144,524288,1048576]:add(f'int8-probe-{n}',n,kv='int8',probe=True)
for rope in ['yarn','none']:
 for size,n in [('4k',4096),('32k',32768)]:
  cases=sorted((inputs/f'blind-{size}').glob('*/input.json'))
  assert len(cases)==10,(size,len(cases))
  for f in cases:
   m=json.loads(f.read_text(encoding='utf-8-sig'));assert m['document_tokens']==n
   add(f'svd-{size}-{rope}-{f.parent.name}',n,rope=rope,folder=f.parent)
for tag,n in [('256k',262144),('512k',524288),('1m',1048576)]:add(f'svd-{tag}-yarn',n,folder=inputs/f'input-{tag}')
add('int8-1m-yarn',1048576,kv='int8',folder=inputs/'input-1m')
# Exact-capacity Native probes match AMD baseline-memory-*; the earlier probes
# match the +512-response YaRN service capacity. Keep both accounting scopes.
for n in [262144,524288,1048576]:add(f'int8-exact-capacity-{n}',n,kv='int8',rope='none',probe=True,capacity=n)
(lab/'cuda-plan.json').write_text(json.dumps(plan,indent=2));print('PLAN',len(plan),'serial jobs')

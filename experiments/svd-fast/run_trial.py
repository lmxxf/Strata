"""Run selected historical exam jobs without changing their explicit model CLI."""
import argparse,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--names',nargs='+',required=True);p.add_argument('--tag',required=True);p.add_argument('--engine',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[2];lab=root.parent;out=lab/'svd-fast-results'/a.tag;out.mkdir(parents=True,exist_ok=True)
plan=json.loads((lab/'cuda-plan.json').read_text());selected=[]
if a.names==['all']:a.names=[r['name'] for r in plan if r['name'].startswith('svd-') and '-none-' not in r['name']]
for row in plan:
 if row['name'] not in a.names:continue
 args=row['args'];args[args.index('--profile')+1]=str(root/'terminal/data/expert-profile.bin');args[args.index('--engine')+1]=str(a.engine or lab/'svd-fast-results/strata-fast.exe');args[args.index('--output')+1]=str(out/row['name']);selected.append(row)
assert len(selected)==len(a.names)
f=out/'plan.json';f.write_text(json.dumps(selected,indent=2))
subprocess.run([sys.executable,'-u',str(root/'experiments/svd-int8/run_campaign.py'),'--plan',str(f)],check=True)

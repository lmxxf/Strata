"""Publish one immutable measured set, keeping unfiltered evidence in its bundle."""
import argparse,gzip,hashlib,json,shutil,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--tag',required=True);p.add_argument('--host',required=True);p.add_argument('--kv',choices=['svd-int8','int8'],default='svd-int8');p.add_argument('--name');p.add_argument('--samples',type=Path);p.add_argument('--segment',type=int,required=True);p.add_argument('--bundle',type=Path,required=True);a=p.parse_args()
out=root/'results/svd-fast'/(a.name or (f'{a.host}-int8' if a.kv=='int8' else f'{a.host}-{a.segment//1024}k'));out.mkdir(parents=True,exist_ok=True);src=a.source/a.tag
for folder in src.iterdir():
 if folder.is_dir() and (folder/'result.json').exists():shutil.copytree(folder,out/'runs'/folder.name,dirs_exist_ok=True)
for name in ['source.json','source.tar.gz','build.json','CMakeCache.txt','gate-tiny.log','gate-small.log','gate-uniform.log']:
 if (src/name).exists():shutil.copy2(src/name,out/name)
samples=a.samples or a.source/(a.tag+'.samples.jsonl')
if a.samples:assert samples.exists(),samples
elif not samples.exists():samples=src/'campaign.samples.jsonl'
records=[json.loads(p.read_text(encoding='utf-8-sig')) for p in (out/'runs').glob('*/result.json')];pids={r['engine_pid'] for r in records}
filtered=a.bundle.parent/f'{a.host}-{a.segment}-memory.filtered.jsonl'
def array(x):return x if isinstance(x,list) else ([x] if isinstance(x,dict) else [])
with filtered.open('w',encoding='utf-8') as f:
 for line in samples.read_text(encoding='utf-8-sig').splitlines():
  x=json.loads(line.lstrip('\ufeff'));x['gpu_owners']=[v for v in array(x.get('gpu_owners')) if v.get('pid') in pids];x['processes']=[v for v in array(x.get('processes')) if v.get('Id') in pids];x['unknown_count']=len(array(x.pop('unknown',[])));f.write(json.dumps(x,ensure_ascii=False)+'\n')
with filtered.open('rb') as f,gzip.open(out/'memory.samples.jsonl.gz','wb') as g:shutil.copyfileobj(f,g)
subprocess.run([sys.executable,str(root/'experiments/svd-int8/memory_report.py'),str(out/'runs'),'--samples',str(filtered),'--output',str(out/'memory.csv')],check=True)
subprocess.run([sys.executable,str(Path(__file__).with_name('audit_results.py')),'--runs',str(out/'runs'),'--host',a.host,'--kv',a.kv,'--segment',str(a.segment),'--output',str(out)],check=True)
(out/'raw-artifacts.json').write_text(json.dumps(dict(local_bundle=str(a.bundle.resolve()),sha256=hashlib.sha256(a.bundle.read_bytes()).hexdigest(),target=f'{a.host}:C:/Strata-Lab/svd-fast-results/{a.tag}',inputs=f'{a.host}:C:/Strata-Lab/svd-inputs',note='Unfiltered samples remain in the bundle. Published samples retain experiment PIDs only.'),indent=2)+'\n')
print('FINALIZED',out)

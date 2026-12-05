"""Final frozen 4K build, complete matched exams and a contemporaneous stock control."""
import copy,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];lab=root.parent;out=lab/'svd-fast-results';sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import environment,build
env=environment();env['STRATA_SVD_AUTO']='1';env['STRATA_SVD_PLAN_STATS']='1'
exe=build(root,lab/'build-cuda-svd',jobs=4,svd=True,segment=4096)
final=out/'strata-final-cuda.exe';shutil.copy2(exe,final)
cmake=shutil.which('cmake',path=env['PATH']);test=lab/'build-svd-final4k-kernel'
subprocess.run([cmake,'-G','Ninja','-S',str(root/'experiments/svd-fast/kernel-test'),'-B',str(test),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_FLAGS=--use-local-env','-DCMAKE_CUDA_ARCHITECTURES=120','-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared','-DSTRATA_SVD_SEGMENT=4096'],env=env,check=True)
subprocess.run([cmake,'--build',str(test),'--target','svd-test','-j','4'],env=env,check=True)
for fixture in ['tiny','small','uniform']:
 with (out/f'cuda-final-gate-{fixture}.log').open('w',encoding='utf-8') as log:subprocess.run([str(test/'svd-test.exe'),'balance']+([] if fixture=='uniform' else [fixture]),env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
subprocess.run([sys.executable,str(root/'experiments/svd-fast/snapshot.py'),'fast-final',str(final)],check=True)
plan=json.loads((lab/'cuda-plan.json').read_text());svd=[copy.deepcopy(r) for r in plan if r['name'].startswith('svd-') and '-none-' not in r['name']]
svd.sort(key=lambda r:(r['name']!='svd-1m-yarn',r['name']))
stock=copy.deepcopy(next(r for r in plan if r['name']=='int8-1m-yarn'));ordered=svd[:1]+[stock]+svd[1:]
for r in ordered:
 args=r['args'];is_stock=r['name'].startswith('int8-');folder=out/('stock-final' if is_stock else 'fast-final');folder.mkdir(exist_ok=True)
 if not is_stock:args[args.index('--engine')+1]=str(final)
 args[args.index('--output')+1]=str(folder/r['name'])
command=lab/'svd-cuda-final.cmd';planfile=out/'cuda-final-plan.json';planfile.write_text(json.dumps(ordered,indent=2))
command.write_text('@echo off\nset PYTHONUTF8=1\nset "PATH=C:\\Strata-Lab\\cuda\\bin\\x64;C:\\Strata-Lab\\cuda\\bin;%PATH%"\nset STRATA_SVD_AUTO=1\nset STRATA_SVD_PLAN_STATS=1\n'+subprocess.list2cmdline([sys.executable,'-u',str(root/'experiments/svd-int8/run_campaign.py'),'--plan',str(planfile)])+'\nexit /b %ERRORLEVEL%\n',encoding='ascii')
subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(root/'experiments/svd-int8/guarded-job.ps1'),'-CommandFile',str(command),'-OutputPrefix',str(out/'cuda-final')],env=env,check=True)
assert (out/'cuda-final.exit.txt').read_text(encoding='utf-8-sig').strip()=='0'
(out/'cuda-final-complete.json').write_text(json.dumps(dict(status='complete',sha256=hashlib.sha256(final.read_bytes()).hexdigest())))

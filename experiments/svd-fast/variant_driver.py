"""User-authorized 8K/16K compression variants; 4K prefill and rank143 stay fixed."""
import copy,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import psutil
root=Path(__file__).resolve().parents[2];lab=root.parent;out=lab/'svd-fast-results';out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import environment,build
env=environment();env['STRATA_SVD_AUTO']='1';env['STRATA_SVD_PLAN_STATS']='1'
while True:
 records=list((out/'fast-v2').glob('*/result.json'))
 done=len(records)==23 and all(json.loads(p.read_text(encoding='utf-8-sig')).get('status')=='completed' for p in records)
 active=[p for p in psutil.process_iter(['name']) if (p.info['name'] or '').lower() in ['strata.exe','strata-fast.exe','svd-test.exe']]
 if done and not active:break
 print('WAIT 4K suite',len(records),'active',len(active),flush=True);time.sleep(10)
cmake=shutil.which('cmake',path=env['PATH'])
# Finish all CPU builds before measuring either variant on the GPU.
for segment in [16384,8192]:
 dest=out/f'segment{segment}';dest.mkdir(exist_ok=True)
 with (dest/'build.log').open('w',encoding='utf-8') as log:
  # build() prints to the driver's log; preserve CMake cache and binary hashes below.
  print('BUILD_ENGINE',segment,flush=True)
  exe=build(root,lab/f'build-svd-seg{segment}',jobs=4,svd=True,segment=segment)
  test=lab/f'build-svd-seg{segment}-kernel'
  subprocess.run([cmake,'-G','Ninja','-S',str(root/'experiments/svd-fast/kernel-test'),'-B',str(test),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_FLAGS=--use-local-env','-DCMAKE_CUDA_ARCHITECTURES=120','-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared',f'-DSTRATA_SVD_SEGMENT={segment}'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  subprocess.run([cmake,'--build',str(test),'--target','svd-test','-j','4'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 shutil.copy2(lab/f'build-svd-seg{segment}/CMakeCache.txt',dest/'CMakeCache.txt')
 (dest/'build.json').write_text(json.dumps(dict(segment_tokens=segment,rank=143,prefill=4096,exe=str(exe),sha256=hashlib.sha256(exe.read_bytes()).hexdigest()),indent=2))
 subprocess.run([sys.executable,str(root/'experiments/svd-fast/snapshot.py'),f'segment{segment}',str(exe)],check=True)
for segment in [16384,8192]:
 dest=out/f'segment{segment}';test=lab/f'build-svd-seg{segment}-kernel/svd-test.exe'
 for fixture in ['tiny','small','uniform']:
  with (dest/f'gate-{fixture}.log').open('w',encoding='utf-8') as log:
   print('GATE',segment,fixture,flush=True)
   subprocess.run([str(test),'balance']+([] if fixture=='uniform' else [fixture]),env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
 print('MODEL_1M',segment,flush=True)
 plan=json.loads((lab/'cuda-plan.json').read_text());row=copy.deepcopy(next(r for r in plan if r['name']=='svd-1m-yarn'))
 args=row['args'];args[args.index('--engine')+1]=str(lab/f'build-svd-seg{segment}/strata.exe');args[args.index('--output')+1]=str(dest/'svd-1m-yarn')
 command=lab/f'svd-segment-{segment}.cmd'
 command.write_text('@echo off\nset PYTHONUTF8=1\nset "PATH=C:\\Strata-Lab\\cuda\\bin\\x64;C:\\Strata-Lab\\cuda\\bin;%PATH%"\nset STRATA_SVD_AUTO=1\nset STRATA_SVD_PLAN_STATS=1\n'+subprocess.list2cmdline([sys.executable,'-u',str(root/'experiments/svd-int8/run_protocol.py')]+args)+'\nexit /b %ERRORLEVEL%\n',encoding='ascii')
 subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(root/'experiments/svd-int8/guarded-job.ps1'),'-CommandFile',str(command),'-OutputPrefix',str(dest/'campaign')],env=env,check=True)
 assert (dest/'campaign.exit.txt').read_text(encoding='utf-8-sig').strip()=='0'
 print('MODEL_RESULT',segment,(dest/'svd-1m-yarn/result.json').read_text(encoding='utf-8-sig'),flush=True)
(out/'variants-complete.json').write_text(json.dumps(dict(segments=[16384,8192],finished=time.time())))

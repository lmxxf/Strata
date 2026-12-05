import sys,subprocess,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import environment
env=environment();cmake=shutil.which('cmake',path=env['PATH']);build=root.parent/'build-svd-fast-kernel'
subprocess.run([cmake,'--fresh','-G','Ninja','-S',str(root/'experiments/svd-fast/kernel-test'),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_FLAGS=--use-local-env','-DCMAKE_CUDA_ARCHITECTURES=120','-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared'],env=env,check=True)
subprocess.run([cmake,'--build',str(build),'-j','4'],env=env,check=True)
if '--build-only' in sys.argv:sys.exit(0)
env['STRATA_SVD_PROFILE']='1'
for small in [False,True]:
 print('KERNEL_MODE',dict(small=small),flush=True)
 r=subprocess.run([str(build/'svd-test.exe'),'balance']+(['small'] if small else []),env=env,timeout=180)
 if r.returncode:sys.exit(r.returncode)

subprocess.run([str(build/'svd-batched-solver.exe')],env=env,check=True,timeout=120)

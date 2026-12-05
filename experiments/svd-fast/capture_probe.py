import sys,subprocess,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import environment
env=environment();cmake=shutil.which('cmake',path=env['PATH']);build=root.parent/'build-svd-fast-kernel'
subprocess.run([cmake,'-S',str(root/'experiments/svd-fast/kernel-test'),'-B',str(build)],env=env,check=True)
subprocess.run([cmake,'--build',str(build),'--target','svd-capture','-j','2'],env=env,check=True)
subprocess.run([str(build/'svd-capture.exe')],env=env,check=True,timeout=60)

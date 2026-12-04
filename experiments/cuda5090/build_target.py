"""Build both optional-SVD and untouched-default CUDA engines from the deployed checkout."""
import sys,subprocess,json,hashlib,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[2];lab=root.parent
sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import environment,build
env=environment();cmake=shutil.which('cmake',path=env['PATH']);kernel=lab/'build-cuda-kernel'
subprocess.run([cmake,'--fresh','-G','Ninja','-S',str(root/'experiments/cuda5090/kernel-test'),'-B',str(kernel),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_FLAGS=--use-local-env','-DCMAKE_CUDA_ARCHITECTURES=120','-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared'],env=env,check=True)
subprocess.run([cmake,'--build',str(kernel),'-j','4'],env=env,check=True)
# Numerical gate is invoked separately under the GPU guardian.
svd=build(root,lab/'build-cuda-svd',jobs=4,svd=True)
base=build(root,lab/'build-cuda-baseline',jobs=4,svd=False)
(lab/'build-complete.json').write_text(json.dumps({'svd':str(svd),'baseline':str(base),'svd_sha256':hashlib.sha256(svd.read_bytes()).hexdigest(),'baseline_sha256':hashlib.sha256(base.read_bytes()).hexdigest()},indent=2));print('BUILD_COMPLETE',flush=True)

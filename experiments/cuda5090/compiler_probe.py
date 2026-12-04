import sys,subprocess,os
from pathlib import Path
sys.path.insert(0,'C:/Strata-Lab/Strata/tools/oneclick')
from cuda_windows import environment
env=environment();os.environ.update(env);r=Path('C:/Strata-Lab');f=r/'compiler-probe.cu';f.write_text('#include <cuda_runtime.h>\nint main(){int n=0;return int(cudaGetDeviceCount(&n));}\n')
print('crtdefs exists',Path(env['INCLUDE'].split(';')[0]+'/crtdefs.h').is_file(),flush=True)
raise SystemExit(subprocess.call([str(Path(env['CUDA_PATH'])/'bin/nvcc.exe'),'--use-local-env','-arch=sm_120',str(f),'-o',str(r/'compiler-probe.exe')],env=env))

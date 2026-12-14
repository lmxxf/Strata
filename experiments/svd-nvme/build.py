from pathlib import Path
import sys, subprocess, shutil
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import build,environment
env=environment()
if len(sys.argv)==1: build(root,root/'build',jobs=6)
else: subprocess.run([shutil.which(sys.argv[1],path=env['PATH']) or sys.argv[1],*sys.argv[2:]],env=env,check=True,cwd=root)

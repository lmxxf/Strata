import sys,shutil,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2];lab=root.parent;out=lab/'svd-fast-results';out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import build
old=lab/'build-cuda-svd/strata.exe'
if old.exists() and not (out/'initial-svd.exe').exists():shutil.copy2(old,out/'initial-svd.exe')
exe=build(root,lab/'build-cuda-svd',jobs=4,svd=True)
shutil.copy2(exe,out/'strata-fast.exe')
(out/'build.json').write_text(json.dumps(dict(exe=str(out/'strata-fast.exe'),sha256=hashlib.sha256(exe.read_bytes()).hexdigest()),indent=2))

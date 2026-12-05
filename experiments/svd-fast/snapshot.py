"""Pin the deployed source and executable for a measured candidate before edits."""
import hashlib,json,tarfile,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];lab=root.parent;tag=sys.argv[1];out=lab/'svd-fast-results'/tag;out.mkdir(parents=True,exist_ok=True)
files=list((root/'engine/src/kernels/cuda').glob('kv_svd*'))+[root/'engine/include/strata/kernels/kv_svd.hpp',root/'engine/src/prefill/prefill.cpp',root/'engine/src/program/generate.cpp',root/'engine/cmake/strata_gpu_engine.cmake']
files+=list((root/'experiments/svd-fast/kernel-test').glob('*'))
files=[p for p in files if p.is_file()]
archive=out/'source.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for p in files:t.add(p,arcname=str(p.relative_to(root)),recursive=False)
exe=Path(sys.argv[2]) if len(sys.argv)>2 else lab/'svd-fast-results/strata-fast.exe'
receipt=dict(engine_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),source={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},source_bundle_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
(out/'source.json').write_text(json.dumps(receipt,indent=2));print(receipt['engine_sha256'])

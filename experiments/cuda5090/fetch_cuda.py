"""Pinned NVIDIA compiler/library redists, SHA256-checked; no GPU driver changes."""
import concurrent.futures,hashlib,json,urllib.request,zipfile,shutil,time
from pathlib import Path
root=Path('C:/Strata-Lab');cache=root/'cuda-download';cuda=root/'cuda';cache.mkdir(exist_ok=True);cuda.mkdir(exist_ok=True)
spec=json.loads((Path(__file__).parent/'cuda-redist.json').read_text())
def fetch(item):
 name,v=item;p=cache/(name+'.zip');start=time.monotonic()
 if not p.exists():
  with urllib.request.urlopen('https://developer.download.nvidia.com/compute/cuda/redist/'+v['relative_path'],timeout=120) as s,p.open('wb') as f:shutil.copyfileobj(s,f,4<<20)
 h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest();assert h==v['sha256'],name
 with zipfile.ZipFile(p) as z:
  for entry in z.infolist():
   parts=Path(entry.filename).parts
   if len(parts)<2 or entry.is_dir():continue
   dest=cuda.joinpath(*parts[1:]);dest.parent.mkdir(parents=True,exist_ok=True)
   with z.open(entry) as s,dest.open('wb') as f:shutil.copyfileobj(s,f)
 print('CUDA_COMPONENT',name,round(time.monotonic()-start),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,spec.items()))
(root/'cuda-ready.json').write_text(json.dumps(spec,indent=2));print('CUDA_READY',flush=True)

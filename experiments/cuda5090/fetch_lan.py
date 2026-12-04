"""Copy existing AMD model/pack/exam assets and portable build tools over LAN."""
import concurrent.futures,hashlib,json,time,urllib.request
from pathlib import Path
BASE='http://192.168.31.44:8893/'
ROOT=Path('C:/Strata-Lab');out=ROOT/'transfer';out.mkdir(exist_ok=True)
manifest=json.load(urllib.request.urlopen(BASE+'manifest.json'))
mapping={'data':ROOT/'Strata-data','inputs':ROOT/'svd-inputs','msvc':ROOT/'msvc/VC/Tools/MSVC','vcaux':ROOT/'msvc/VC/Auxiliary/Build','winsdk':ROOT/'winsdk'}
def select(e):
 s=e['path'];p=s.split('/')
 if p[0] not in mapping:return False
 if s.endswith('python-bootstrap.tar'):return False
 if p[0]=='msvc':return p[2]=='include' or '/bin/Hostx64/x64/' in s or '/lib/x64/' in s
 if p[0]=='winsdk':return p[1]=='Include' or '/x64/' in s
 return True
items=sorted([e for e in manifest if select(e)],key=lambda e:(e['path'].startswith('data/'),e['bytes']>1000000000,e['path']));(out/'manifest.json').write_text(json.dumps(items,indent=2))
def fetch(e):
 prefix,rel=e['path'].split('/',1);dest=mapping[prefix]/rel;dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists() and dest.stat().st_size==e['bytes']:return
 part=dest.with_name(dest.name+'.transfer')
 for attempt in range(3):
  try:
   with urllib.request.urlopen(BASE+urllib.parse.quote(e['path']),timeout=120) as src,part.open('wb') as target:
    while block:=src.read(4<<20):target.write(block)
   if part.stat().st_size!=e['bytes']:raise RuntimeError('incomplete '+e['path'])
   part.replace(dest);return
  except Exception:
   if attempt==2:raise
   time.sleep(2)
import urllib.parse
start=time.monotonic();finished=0;last=0
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
 for e in pool.map(lambda e:(fetch(e),e)[1],items):
  finished+=e['bytes']
  if time.monotonic()-last>10:print('COPY',e['path'],round(finished/2**30,2),'GiB',round(time.monotonic()-start),'s',flush=True);last=time.monotonic()
checks=[]
for i,sha in [(1,'69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720'),(2,'316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113')]:
 p=ROOT/'Strata-data/models/Q2_0'/f'Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{i}-of-00002.gguf';h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest();assert h==sha,(p,h);checks.append(dict(file=str(p),bytes=p.stat().st_size,sha256=h));print('SHA256 OK',p.name,flush=True)
(out/'complete.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,bytes=sum(e['bytes'] for e in items),models=checks),indent=2))
print('TRANSFER_COMPLETE',flush=True)

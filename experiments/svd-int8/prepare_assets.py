"""Verify transferred GGUF shards before creating a native Strata pack."""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--models',required=True);p.add_argument('--pack',required=True);p.add_argument('--wait',action='store_true');a=p.parse_args()
expected=['69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720','316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113']
files=[Path(a.models)/f'Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{i}-of-00002.gguf' for i in (1,2)]
manifest=[]
for file,sha in zip(files,expected):
 while not file.exists():
  if not a.wait:raise FileNotFoundError(file)
  time.sleep(20)
 h=hashlib.sha256()
 with file.open('rb') as f:
  while block:=f.read(16<<20):h.update(block)
 if h.hexdigest()!=sha:raise RuntimeError(f'target checksum mismatch: {file}')
 entry=dict(file=file.name,bytes=file.stat().st_size,sha256=h.hexdigest());manifest.append(entry);print(json.dumps(entry),flush=True)
pack=Path(a.pack);pack.mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,str(ROOT/'terminal/tools/iq_pack.py'),'--gguf',str(files[0]),'--out',str(pack)],check=True)
(pack/'campaign-source.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
print('VERIFIED_AND_PACKED',flush=True)

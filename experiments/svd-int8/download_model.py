"""Pinned, resumable HTTP ranges with final SHA256 verification. No model enters git."""
import argparse,concurrent.futures,hashlib,json,os,threading,time,urllib.request
from pathlib import Path
REV='ed59f92082b1e93c0e96d60a8b11aab089b52f09'
FILES=[(1,37623740192,'69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720'),(2,28800138432,'316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113')]
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--human-progress',action='store_true');a=p.parse_args();root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
for number,size,expected in FILES:
 name=f'Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{number}-of-00002.gguf';final=root/name;part=root/(name+'.part');statefile=root/(name+'.ranges.json')
 hf=os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')
 ms=os.environ.get('MODELSCOPE_ENDPOINT','https://www.modelscope.cn').rstrip('/')
 urls=[f'{hf}/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/{REV}/Q2_0/{name}',f'{ms}/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/master/Q2_0/{name}']
 if os.environ.get('STRATA_SOURCE','').lower()=='modelscope':urls=urls[1:]
 if not final.exists():
  failures=[]
  for url in urls:
   try:
    with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=0-15'}),timeout=15) as probe:
     if probe.status!=206 or probe.headers.get('Content-Range')!=f'bytes 0-15/{size}':raise RuntimeError('source does not support exact byte ranges')
     if probe.read(4)!=b'GGUF':raise RuntimeError('source is not GGUF')
    break
   except Exception as e:failures.append(str(e))
  else:raise RuntimeError('No model source reachable: '+'; '.join(failures))
  print('Source: '+url+' (the pinned SHA256 is always required)',flush=True)
  (root/'download-source.json').write_text(json.dumps(dict(url=url)),encoding='utf-8')
  if statefile.exists():state=json.loads(statefile.read_text(encoding='utf-8'))
  else:
   prefix=part.stat().st_size if part.exists() else 0
   state=dict(revision=REV,size=size,prefix=prefix,done=[])
   statefile.write_text(json.dumps(state))
  assert state['size']==size and state['revision']==REV
  with part.open('ab') as f:f.truncate(size)
  ranges=[(start,min(size,start+(128<<20))) for start in range(state['prefix'],size,128<<20)]
  lock=threading.Lock();done=set(state['done']);last_print=[0.0]
  def fetch(bounds):
   start,end=bounds
   if start in done:return
   for attempt in range(5):
    try:
     req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end-1}'})
     with urllib.request.urlopen(req,timeout=90) as response,part.open('r+b',buffering=0) as out:
      if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{size}':raise RuntimeError('server did not honor exact range')
      out.seek(start);remaining=end-start
      while remaining:
       block=response.read(min(4<<20,remaining))
       if not block:raise RuntimeError('short range')
       out.write(block);remaining-=len(block)
     with lock:
      done.add(start);state['done']=sorted(done)
      temporary=statefile.with_suffix('.tmp');temporary.write_text(json.dumps(state));temporary.replace(statefile)
      completed=state['prefix']+sum(e-s for s,e in ranges if s in done)
      if a.human_progress:
       if completed==size or time.monotonic()-last_print[0]>=3:
        print(f'Model {number}/2: {completed/size:.1%} ({completed/1e9:.2f}/{size/1e9:.2f} GB)',flush=True);last_print[0]=time.monotonic()
      else:print(json.dumps(dict(file=name,completed=completed,total=size)),flush=True)
     return
    except Exception:
     if attempt==4:raise
     time.sleep(2**attempt)
  with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as executor:list(executor.map(fetch,ranges))
  candidate=part
 else:candidate=final
 h=hashlib.sha256()
 with candidate.open('rb') as f:
  while block:=f.read(16<<20):h.update(block)
 if h.hexdigest()!=expected:raise RuntimeError(f'{name}: SHA256 mismatch {h.hexdigest()}')
 if candidate!=final:part.replace(final)
 print(f'Model {number}/2: SHA256 verified' if a.human_progress else json.dumps(dict(file=name,sha256=h.hexdigest(),verified=True)),flush=True)

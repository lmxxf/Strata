"""Collect only Wikipedia activations; no evaluation prompts are loaded here."""
from pathlib import Path
import sys,os,json,subprocess,hashlib
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'tools/oneclick'),str(root/'terminal/tools')]
from cuda_windows import environment
from strata_tokenizer import Tokenizer
lab=root.parent
model=lab/'Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf'
tok=Tokenizer.from_gguf(model)
base=root/'jl-data'
corpus=base/'prompts_100.json'
docs=json.loads(corpus.read_text(encoding='utf8'))
assert len(docs)==len({d['title'] for d in docs})==len({d['text'] for d in docs})==100
assert all(d['idx']==i and d['lang']==('en','zh')[i%2] for i,d in enumerate(docs))
for split,start,end in [('val',70,84),('test',84,100),('train',0,70)]:
    if sys.argv[1:] and split not in sys.argv[1:]:continue
    out=base/split
    out.mkdir()
    ids=tok.encode('\n\n'.join(d['text'] for d in docs[start:end]))
    assert not any('TARGET_' in x['text'] for x in docs)
    meta=dict(source_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),split=split,range=[start,end],tokens=len(ids))
    (out/'meta.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
    cmd=[root/'build/lens_strata.exe','--serve','--pack',lab/'Strata-data/packs/q2_0','--native',model,'--ple-gguf',str(model).replace('00001-of','00002-of'),'--expert-profile',root/'terminal/data/expert-profile.bin','--expert-cache','auto','--prefill','4096','--spec','2','--lookup-max-t','0','--suffix-draft','0','--short-read','0','--max-context',str(len(ids)+512),'--pool-workers','15','--kv','svd-int8','--vram-reserve-mib','512','--resident-budget-gib','20','--adapt-every','0','--kv-svd-budget','0.16','--kv-svd-balance','--rope-scaling','yarn','--rope-scale','4','--yarn-orig-ctx','262144']
    env=environment()
    env.update(STRATA_LENS_DUMP=str(out),STRATA_SVD_AUTO='1',STRATA_ROUTE_TAIL_SKIP='0',STRATA_KVA='0',STRATA_ROUTE_PRIOR='0')
    if split=='train':env['STRATA_LENS_TRAIN']='1'
    with (out/'stderr.txt').open('w') as log:
        p=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True)
        try:
            for line in p.stdout:
                if line.startswith('READY '):
                    p.stdin.write('GEN 0 prefill=1 '+','.join(map(str,ids))+',0\n');p.stdin.flush()
                if line.startswith('PP '):print(line.strip(),flush=True)
                if line.startswith('ERR '):raise RuntimeError(line)
                if line.startswith('DONE '):p.stdin.write('QUIT\n');p.stdin.flush();break
            assert p.wait(timeout=120)==0
        finally:
            if p.poll() is None:p.kill()
    for l in range(3,48,4):
        for key,w in [('x'+str(l-1),5120),('x'+str(l-2),5120),('q'+str(l),2048)]:
            assert (out/(key+'.bin')).stat().st_size==len(ids)*w,key

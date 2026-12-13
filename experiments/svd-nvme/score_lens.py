"""Frozen predictor evaluation. ReLU-summed indexer, complete blocks only.
512 MiB easily holds the entire 16,991-token split if warm; report N/A as
well as a separate cold-start replay. Predictions never alter demand order.
"""
from fit import root,layers,Score,read,c,np,json,hashlib
def cold(records,mode):
    # Last 256 positions all fall in one active unsealed tail. No admission
    # for this tail; the measured hot pool is for compressed history only.
    capacity=512*256
    warm=mode=='seal_warm'
    hot=set()
    for l,(actual,pred,limit) in records.items():
        if warm:hot.update((l,k) for k in range(limit*342))
    got=miss=issued=0
    for j in range(256):
        for l,(actual,pred,limit) in records.items():
            def sectors(v):
                return {(l,int(b//1024*342+b%1024//3)) for b in v if b<limit*1024}
            truth=sectors(actual[j]);guess=sectors(pred[j])
            diff=truth-hot
            miss+=len(diff);issued+=len(guess-hot);got+=len(diff&guess)
            hot.update(truth)
            assert len(hot)<=capacity
    return dict(miss=miss,issued=issued,useful=got,recall=got/miss if miss else None,precision=got/issued if issued else None)
def main():
    blob=(root/'projection.bf16').read_bytes()
    weights=np.frombuffer(blob[12:],dtype='u2').reshape(12,512,2560)
    meta=json.loads((root/'validation.json').read_text())
    scores={};replay={};checks=[]
    for l,entry in zip(layers,meta):
        s=Score('test',l);checks.append(s.check)
        assert s.start//4096==(s.n-1)//4096
        true=s.ids.get()
        original=read('train','w'+str(l),2560,'u2').T
        def record(key,y):
            r,ids=s.eval(y)
            scores.setdefault(key,[]).append(dict(layer=l,**r))
            replay.setdefault(key,{})[l]=(true,ids.get(),s.start//4096)
        if l>3:record('raw4',s.x(4)@original)
        for d in (1,2):
            x=s.x(d);record(f'raw{d}',x@original)
            for method in ['ridge','cos']:
                p=np.load(root/f'{method}{l}-{d}.npy')
                record(f'{method}{d}',x@c.asarray((p.astype('u4')<<16).view('f4')).T)
        assert entry['layer']==l and entry['delay']==blob[l//4]
        y=s.x(entry['delay'])@c.asarray((weights[l//4].astype('u4')<<16).view('f4')).T
        record('selected',y)
    report=dict(sha256=hashlib.sha256(blob).hexdigest(),positions=[s.start,s.n],sanity=checks,results={})
    for key,rows in scores.items():
        z={k:float(np.mean([r[k] for r in rows])) for k in ['cos','top']}
        z.update(layers=len(rows),cold512=cold(replay[key],'empty'),warm512=cold(replay[key],'seal_warm'))
        print(key,z,flush=True)
        report['results'][key]=dict(**z,per_layer=rows)
    (root/'heldout.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()

"""Spark/CuPy. Fit on train, select on validation, freeze BEFORE scoring test."""
from pathlib import Path
import numpy as np, cupy as c, json, sys, hashlib
root=Path(sys.argv[1])
layers=range(3,48,4)
def read(split,name,n,dtype='f4'):
    a=np.fromfile(root/split/(name+'.bin'),dtype=dtype).reshape(-1,n)
    if dtype=='u2':a=(a.astype('u4')<<16).view('f4')
    assert np.isfinite(a).all(),name
    return c.asarray(a)
def bf(p):
    a=p.copy(order='C').view(c.uint32)
    return ((a+32767+((a>>16)&1))>>16).astype(c.uint16)
def round_bf(p):
    return (bf(p).astype(c.uint32)<<16).view(c.float32)
def unit(a):
    return a/c.maximum(c.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def rot(a,weights,co,si):
    a=a.reshape(-1,4,128)
    v=a*weights/c.sqrt((a*a).mean(-1,keepdims=True)+1e-6)
    x,y=v[:,:,:32].copy(),v[:,:,32:64].copy()
    v[:,:,:32]=x*co-y*si;v[:,:,32:64]=y*co+x*si
    return v
class Score:
    def __init__(self,split,l):
        self.split=split;self.l=l
        n=json.loads((root/split/'meta.json').read_text())['tokens']
        # Contiguous decode-like suffix; compare only completed historical blocks.
        self.start=n-256;self.n=n
        self.w=read(split,'norm'+str(l),128)
        self.co=read(split,'cos3',32)[-256:,None,:]
        self.si=read(split,'sin3',32)[-256:,None,:]
        self.k=read(split,'keys'+str(l),128)
        self.truth=read(split,'rot'+str(l),512)[-256:].reshape(-1,4,128)
        self.ids=self.top(self.truth)
        self.check=self.eval(read(split,'q'+str(l),512)[-256:])[0]
        assert self.check['cos']>.9999,self.check
    def top(self,q):
        s=c.maximum(q.reshape(-1,128)@self.k.T,0).reshape(256,4,-1).sum(1)
        s[c.arange(s.shape[1])[None,:]>=c.arange(self.start,self.n)[:,None]//4]=-c.inf
        return c.argsort(-s,axis=-1)[:,:512]
    def x(self,d):
        return read(self.split,('prev' if d==4 else 'x')+str(self.l-d),2560,'u2')[-256:]
    def eval(self,y):
        q=rot(y,self.w,self.co,self.si)
        ids=self.top(q)
        hits=c.zeros((256,len(self.k)),dtype=bool)
        rows=c.arange(256)[:,None];hits[rows,self.ids]=True
        return dict(cos=float((unit(q)*unit(self.truth)).sum(-1).mean()),top=float(hits[rows,ids].mean())),ids
def tune(x,y,w,p):
    # Cosine in weighted head space; common RoPE is applied during scoring.
    z=unit(y.reshape(-1,4,128)*w)
    m=0;v=0
    lr=float(p.std())*.003
    rng=c.random.RandomState(391)
    for t in range(1,101):
        ix=rng.randint(len(x),size=1024)
        a=x[ix];target=z[ix]
        q=(a@p).reshape(-1,4,128)*w
        den=c.maximum(c.linalg.norm(q,axis=-1,keepdims=True),1e-8)
        u=q/den
        e=(u*(u*target).sum(-1,keepdims=True)-target)*w/den
        g=a.T@e.reshape(-1,512)
        m=.9*m+.1*g;v=.999*v+.001*g*g
        p=p-lr*m/(1-.9**t)/(c.sqrt(v/(1-.999**t))+1e-8)
    return p
def fit():
    out=[];weights=[]
    for l in layers:
        s=Score('val',l)
        raw=read('train','w'+str(l),2560,'u2').T
        y=read('train','q'+str(l),512)
        trials={};best=-1
        for d in (1,2):
            x=read('train','x'+str(l-d),2560,'u2')
            assert len(x)==len(y) and len(y)>50000
            xv=s.x(d)
            gram=x.T@x;rhs=x.T@y
            scale=float(gram.trace())/2560
            ridge=[]
            for lam in (.001,.01,.1,1.):
                p=c.linalg.solve(gram+c.eye(2560,dtype='f')*(scale*lam),rhs)
                result=s.eval(xv@round_bf(p))[0]
                trials[f'{d}:ridge:{lam}']=result
                ridge.append((result['top'],lam,p))
            _,lam,p=max(ridge,key=lambda r:r[0])
            for name,P in [('raw',raw),('ridge',p),('cosine',tune(x,y,s.w,p))]:
                result=s.eval(xv@round_bf(P))[0];trials[f'{d}:{name}']=result
                if result['top']>best:
                    best=result['top'];chosen=dict(layer=l,delay=d,method=name,lam=lam if name!='raw' else None)
                    save=bf(P.T).get()
            np.save(root/f'ridge{l}-{d}',bf(p.T).get())
            np.save(root/f'cos{l}-{d}',bf(P.T).get())
        print(chosen,best,flush=True)
        weights.append(save);out.append(dict(**chosen,validation=trials,replay=s.check))
        (root/'validation.json').write_text(json.dumps(out,indent=2))
    blob=bytes([e['delay'] for e in out])+np.stack(weights).tobytes()
    (root/'projection.bf16').write_bytes(blob)
    print('frozen',len(blob),hashlib.sha256(blob).hexdigest(),flush=True)
if __name__=='__main__':fit()

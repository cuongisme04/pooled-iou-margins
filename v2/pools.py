from fractions import Fraction as F
import numpy as np,hashlib
from pathlib import Path as P
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def lead(t,u,w):
    assert min(w)>=1 and t.dtype==u.dtype==np.int64 and w.dtype==np.int64
    assert int(w.max())*int(u.sum(0).max())<2**63
    k=u.shape[-1]
    a,b=(w @ m.reshape(len(t),-1) for m in (t,u))
    return F(100,k)*sum((1 if j<k else -1)*F(int(x),int(y)) for j,(x,y) in enumerate(zip(a,b)))

class Minimise:
    def __init__(self,t,u):
        n,_,k=t.shape
        self.k=k
        self.x,self.y=(a.reshape(n,-1).astype(float) for a in (t,u))
        self.s=np.r_[np.ones(k),-np.ones(k)]*100/k

    def propose(self,L,init=None,steps=12):
        w=np.ones(len(self.x)) if init is None else np.array(init,float)
        v,ans=float('inf'),w
        for _ in range(steps):
            d=w@self.y;r=(w@self.x)/d
            s=float(r@self.s)
            if s<v:v,ans=s,w
            g=self.x@(self.s/d)-self.y@(r*self.s/d)
            p=np.where(g<0,float(L),1.)
            if np.array_equal(p,w):break
            w=p
        return v,ans
    def trial(self,L):
        w=self.propose(L)[1]
        return np.where(w>1,L.numerator,L.denominator).astype('int64')

"""Small exact fixtures for the specialist comparison."""
import sys,itertools
from fractions import Fraction as F
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ratio25 as q
import numpy as np

def check():
    t=np.array([[[3,2],[1,5]],[[1,4],[1,0]],[[4,0],[2,1]]])
    u=np.array([[[4,4],[3,6]],[[5,4],[2,3]],[[6,0],[4,1]]])
    def ratios(w):
        return [F(sum(int(v)*x for v,x in zip(a,w)),sum(int(v)*x for v,x in zip(b,w)))*s
                for j,s in enumerate((-1,1)) for a,b in zip(t[:,j].T,u[:,j].T)]
    terms=q.prepare(t,u)
    vertices=list(zip(*(ratios(w) for w in itertools.product((1,2),repeat=3))))
    assert [(min(o),max(o))for o in vertices]==[r[4:6]for r in terms]
    log=[]
    r=q.solve(t,u,perf_counter()+5,8,log)
    assert r['splits']==8 and len(log)==17 and r['root']<=r['best']
    for w in itertools.product((F(1),F('1.2'),F('1.5'),F('1.8'),F(2)),repeat=3):
        xs=ratios(w)
        assert r['best']<=-50*sum(xs)
        for x,(ix,y,d,D,a,b,_,_) in zip(xs,terms):
            den=sum(v*w[i]for i,v in zip(ix,d))
            z=F(sum(y),D)
            assert x<=a+(x-a)*den/D<=a+(x-a)*den*(b+3)/((z+3)*D)
            assert x<=b+(x-b)*den/(2*D)<=b+(x-b)*den*(a+3)/(2*(z+3)*D)
    for bad in [u.astype(float),u*0, t*0-1]:
        try:q.prepare(t,bad)
        except ValueError:pass
        else:raise AssertionError
    assert q.solve(t,u,0)['best'] is None
    assert q.solve(u,u,perf_counter()+5)['best']==0
    print('Verified four exact extrema, old and new planes, 125 feasible weights, 8 complete splits, invalid inputs and expiry.')
if __name__=='__main__':check()

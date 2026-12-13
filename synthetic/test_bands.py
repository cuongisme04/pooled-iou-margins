"""Honour Thesis | Exact checks on the union-banded refinement. No benchmark data."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from itertools import product
from fractions import Fraction as F
from random import Random
from bands import refined
from paired import prepare

def check(rows,resolution):
    info=prepare(rows)
    c=F(21,10)
    old,(low,raw,spread)=refined(info,c)
    K=len(rows[0][0])
    assert low>=old[0] and raw>=old[1] and spread<=old[2]
    for w in product([1+F(j,resolution) for j in range(1+resolution)],repeat=len(rows)):
        val=[F(0)]*len(rows)
        d=F(0)
        for b,f in [(0,F(100,K)),(2,F(-100,K))]:
            for k in range(K):
                den=sum(x*r[b+1][k] for x,r in zip(w,rows))
                ratio=sum(x*r[b][k] for x,r in zip(w,rows))/den
                d+=f*ratio
                for i,(x,r) in enumerate(zip(w,rows)):
                    val[i]+=f*x*(r[b][k]-ratio*r[b+1][k])/den
        s2=sum(x*x for x in val)
        assert d>=raw and spread**2>=s2 and (d-low)**2>=c*c*s2
if __name__=='__main__':
    check([([30,30],[90,90],[17,17],[103,103]),([30,30],[90,90],[36,36],[84,84])],16)
    check([([2,0],[4,3],[1,2],[4,2]),([0,1],[1,6],[1,4],[2,7]),([0,1],[0,2],[1,0],[2,0])],4)
    check([([1,1,3],[4,6,6],[1,1,3],[4,6,6]),([3,4,1],[6,7,3],[3,4,1],[6,7,3])],8)
    rng=Random(20261213)
    for i in range(16):
        def counts(j):
            u=[rng.randrange(j==0,51) for _ in range(3)]
            return [[rng.randrange(v+1) for v in u],u]
        check([counts(j)+counts(j) for j in range(3)],2)
    print('Exact rational checks passed for 19 count arrays')

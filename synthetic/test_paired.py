"""Honour Thesis | Public endpoint control. Small exact rational probes."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired import prepare as coefficients,paired as endpoint,minimum

def check(rows):
    K=len(rows[0][0])
    cp=coefficients(rows)
    for L in [F(1),F(11,10),F(3,2),F(2),F(5)]:
        c=F(49,25)
        low,dlow,sh=endpoint(cp,L,c)
        for w in product([F(1),(1+L)/2,L],repeat=len(rows)):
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
            assert d>=dlow and sh**2>=s2 and d-low>=0 and (d-low)**2>=c*c*s2
    print(len(rows),'types,',K,'classes passed')

if __name__=='__main__':
    check([([30,30],[90,90],[17,17],[103,103]),([30,30],[90,90],[36,36],[84,84])])
    check([([60,0],[120,60],[17,17],[103,103]),([0,60],[60,120],[36,36],[84,84])])
    check([([2,0],[4,3],[1,2],[4,2]),([0,1],[1,6],[1,4],[2,7]),([0,1],[0,2],[1,0],[2,0])])
    check([([1,1,3],[4,6,6],[1,1,3],[4,6,6]),([3,4,1],[6,7,3],[3,4,1],[6,7,3])])
    try:coefficients([([0],[0],[0],[1])])
    except ValueError:pass
    else:raise AssertionError('unsupported class accepted')
    for A,B in [([2,5,2,1],[4,0,3,1]),([-1,3,2,5],[1,2,0,0]),([0,0,0],[0,6,0])]:
        for a,b in [(1,1),(3,2),(2,1),(10,1)]:
            true=min(F(sum(x*v for x,v in zip(A,w)),sum(y*v for y,v in zip(B,w))) for w in product([a,b],repeat=len(A)))
            assert F(*minimum(A,B,a,b))==true

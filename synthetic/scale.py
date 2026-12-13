"""Illustrate Proposition 'Optimal scale and one-coordinate rounding'.
Small independent floating-point diagnostic, not used in the empirical solver.
"""
from itertools import product
from math import sqrt, isclose, fsum
from fractions import Fraction
from random import Random

def relaxation(a, m, lo, hi, c):
    n=len(a)
    assert len(m)==len(lo)==len(hi)==n and 0<c and max(m)>0
    assert all(0<x<=y for x,y in zip(lo,hi)) and min(m)>=0
    slope=[v*v*(l+u) for v,l,u in zip(m,lo,hi)]
    costs=sorted((a[i]/s,i) for i,s in enumerate(slope) if s>0 and hi[i]>lo[i])
    w=[hi[i] if not slope[i] and a[i]<0 else lo[i] for i in range(n)]
    v=fsum((q*x)**2 for q,x in zip(m,w))
    p=fsum(t*x for t,x in zip(a,w))
    candidates=[(p-c*sqrt(v),-1,0,v)]
    for j,(d,i) in enumerate(costs):
        extra=slope[i]*(hi[i]-lo[i])
        if d>0:
            u=(c/(2*d))**2
            if v<u<v+extra:
                candidates.append((p+d*(u-v)-c*sqrt(u),j,(u-v)/slope[i],u))
        v+=extra
        p+=d*extra
        candidates.append((p-c*sqrt(v),j,hi[i]-lo[i],v))
    value,k,step,v=min(candidates)
    for j,(_,i) in enumerate(costs):
        if j<k:w[i]=hi[i]
        if j==k:w[i]+=step
    return value,sqrt(v),w

def test(a,m,l,u,c):
    h,t,w=relaxation(a,m,l,u,c)
    pairs=list(zip(a,m,l,u))
    b=c*(sum(q*q*x*y for _,q,x,y in pairs)-t*t)/(2*t)
    dual=b+sum(min((r-c*q*q*(x+y)/(2*t))*z for z in (x,y)) for r,q,x,y in pairs)
    assert isclose(dual,h,abs_tol=1e-9)
    vertices=product(*zip(l,u))
    minimum=min(fsum(r*x for r,x in zip(a,z))-c*sqrt(sum((q*x)**2 for q,x in zip(m,z))) for z in vertices)
    partial=[i for i,x in enumerate(w) if l[i]+1e-11<x<u[i]-1e-11]
    assert len(partial)<=1
    error=0.
    for i in partial:
        error=c*(m[i]**2*(u[i]**2-l[i]**2))**2/(8*t**3)
    assert h-1e-8<=minimum<=h+error+1e-8
    return h,t,w

if __name__=='__main__':
    h,t,w=test([1],[1],[1],[2],1)
    assert isclose(h,-1/12) and isclose(w[0],17/12) and t==1.5
    assert test([.75],[1],[1],[2],1)==(-.5,2.,[2])
    test([1,1,1],[1,1,1],[1,1,1],[2,2,2],2)
    rng=Random(20261213)
    for j in range(300):
        n=1+j%6
        l=[rng.randint(1,3) for _ in range(n)]
        u=[x+rng.randint(0,4) for x in l]
        a=[rng.randint(-4,12) for _ in range(n)]
        m=[1]+[rng.randint(0,4) for _ in range(n-1)]
        test(a,m,l,u,rng.randint(1,8)/2)
    # The derivative ceiling and adjusted sign for the two-type construction.
    assert Fraction(228000)/(103-19*Fraction(2,3))**2 < 28
    assert Fraction(400,813)**2>Fraction(56**2,2*6500)
    print('303 scale and vertex tests passed, including a strict secant gap. Adjusted sign bound passed.')

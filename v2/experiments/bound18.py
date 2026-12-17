"""T2 using only integer arithmetic and rational ratios. m denotes positive source masses."""
from fractions import Fraction as F
from itertools import product
import math
S=1<<56

def dot(a,b):return sum(x*y for x,y in zip(a,b))
def extreme(a,b,high=True,c=0):
    """Exact extremum of (c+a.w)/b.w over [1,2]. Dinkelbach residual oracle."""
    assert len(a)==len(b) and min(b)>=0 and sum(b)>0
    x=c+sum(a);y=sum(b);p=x;q=y
    while True:
        g,h=x,y
        if high:
            for t,u in zip(a,b):
                if t*q>u*p:g+=t;h+=u
        else:
            for t,u in zip(a,b):
                if t*q<u*p:g+=t;h+=u
        if g*q==p*h:return F(p,q)
        assert (g*q>p*h)==high
        p,q=g,h
def ratio_range(a,b,norm,points):
    if points is None:
        return extreme(a,b,False)*norm,extreme(a,b)*norm
    # Common positive scale of each direction cancels.
    vals=[F(dot(a,w),dot(b,w)) for w in points]
    return min(vals)*norm,max(vals)*norm
def clip(a,v):
    """Every vertex of the cube intersected with a.y<=0 is old or on a cut edge."""
    assert len(v)<=10
    out=set();n=len(v)
    for y in product([0,1],repeat=n):
        z=dot(a,y)
        if z>0:continue
        w=tuple(3-vi if yi else vi for vi,yi in zip(v,y))
        out.add(w)
        if z==0:continue
        for i in range(n):
            delta=a[i]*(1-2*y[i])
            if delta+z<=0:continue
            w1=[t*delta for t in w]
            w1[i]-=z*(3-2*w[i])
            out.add(tuple(w1))
    assert v in out
    return sorted(out)
def polygon(ab,cd,ef):
    a,b=ab;c,d=cd;e,f=ef
    assert 0<a<=1<=b and 0<c<=1<=d and 0<e<=1<=f
    pts=set(product(ab,cd))
    for z in (e,f):
        for r in [a,b]:pts.add((r,r/z))
        for r in [c,d]:pts.add((z*r,r))
    return sorted((u,v)for u,v in pts if a<=u<=b and c<=v<=d and e*v<=u<=f*v)
def root(a,v,m,k):
    mv=dot(m,v)
    g=[(2*vi-3)*ai for ai,vi in zip(a,v)]
    t=extreme(g,m,True,-dot(g,v))*mv
    assert t>=0
    # Verify the original inequality is tight, including the zero case.
    q=t.denominator*mv;p=t.numerator
    assert sum(max(0,-q*x-p*y*(3-2*z))for x,y,z in zip(a,m,v))==p*mv
    return t*F(100,k*S)
def column(t,u,v):
    X=dot(t,v);Y=dot(u,v)
    assert 0<=X<=Y and Y>0
    return [a*Y-b*X for a,b in zip(t,u)],u,Y
def fold(poly,x,y,Y,Z,d,tot):
    # Each term is rounded DOWN before summation, never toward zero.
    weights=[(r*S/(Y*Y),s*S/(Z*Z))for r,s in poly]
    den=math.lcm(*(q.denominator for z in weights for q in z))
    ints=[(int(r*den),int(s*den))for r,s in weights]
    for i,(a,b)in enumerate(zip(x,y)):
        if a or b:tot[i]+=min((a*j-b*l)*d[i]for j,l in ints)//den
def t2(pair,v,m,tight=False):
    """pair[k][j] contains two lists t,u of native integers."""
    v=tuple(v);n=len(v);k=len(pair)
    assert n==len(m)>0 and set(v)<={1,2}and min(m)>0
    d=[3-2*x for x in v];mv=dot(m,v)
    columns=[(column(t,u,v),column(T,U,v))for (t,u),(T,U) in pair]
    ranges=[];points=None
    bounds=[]
    for step in range(4 if tight else 1):
        b=[0]*n;a=[0]*n
        for idx,((x,u,Y),(y,z,Z)) in enumerate(columns):
            r=[ratio_range(m,u,F(Y,mv),points),ratio_range(m,z,F(Z,mv),points),ratio_range(z,u,F(Y,Z),points)]
            if step==0:
                ranges.append(r)
                fold(list(product(r[0],r[1])),x,y,Y,Z,d,b)
            else:
                r=[(max(lo,i),min(hi,j))for (lo,hi),(i,j)in zip(r,ranges[idx])]
                ranges[idx]=r
            fold(polygon(*r),x,y,Y,Z,d,a)
        if step==0:
            t0=root(b,v,m,k)
            assert all(x>=y for x,y in zip(a,b))
        else:assert all(x>=y for x,y in zip(a,last))
        bounds.append(root(a,v,m,k))
        assert 0<=bounds[-1]<=(bounds[-2]if step else t0)
        if not tight or not bounds[-1]or (step and last==a)or step==3:break
        points=clip(a,v);last=a
    return [t0,bounds[0],bounds[-1]],len(bounds)
def as_pair(t,u):
    return [tuple((t[:,j,i].tolist(),u[:,j,i].tolist())for j in range(2))for i in range(t.shape[-1])]

"""Honour Thesis. Exact fixed-share linear oracle and independent prefix replay.
A proposed linear direction can be approximate. Chord coefficients must be integers.
"""
from fractions import Fraction as F
from itertools import accumulate
from math import gcd

def split(labels):
    groups = [[i for i,x in enumerate(labels) if x==j] for j in sorted(set(labels))]
    assert groups and sorted(i for r in groups for i in r)==list(range(len(labels)))
    return groups

def feasible(w,groups,A):
    assert A>=1 and all(type(x) is int and x>0 for x in w)
    assert max(w)<=A*min(w)
    assert sorted(i for r in groups for i in r)==list(range(len(w)))
    assert all(sum(w[i] for i in r)*len(w)==len(r)*sum(w) for r in groups)

def solve(a,groups):
    """Minimise a.z, sum(z[g]) = len(g)*t, t free. Return integer numerators, denominator, optimum."""
    assert all(type(x) is int for x in a)
    orders=[sorted(g,key=a.__getitem__) for g in groups]
    changes={}
    slope=0
    for g in orders:
        n=len(g)
        slope+=n*a[g[0]]
        for j in range(1,n):
            if a[g[j]]!=a[g[j-1]]:
                q=F(j,n)
                changes[q]=changes.get(q,0)+n*(a[g[j]]-a[g[j-1]])
    # Slopes are nondecreasing. Take the first point with nonnegative right slope.
    t=F(0)
    if slope<0:
        for x in sorted(changes):
            slope+=changes[x]
            if slope>=0:
                t=x
                break
        else:
            t=F(1)
    d=t.denominator
    z=[0]*len(a)
    for g in orders:
        b=len(g)*t.numerator
        for j,i in enumerate(g):
            z[i]=min(d,max(0,b-j*d))
        assert sum(z[i] for i in g)==b
    return z,d,F(sum(v*x for v,x in zip(z,a)),d)

def replay(a,groups):
    """Enumerate all knots with exact prefix costs independently of the slope crossing."""
    pref=[];ts={F(0),F(1)}
    for g in groups:
        s=sorted(a[i] for i in g)
        pref.append((list(accumulate([0]+s)),s+[0]))
        ts.update(F(j,len(g)) for j in range(1,len(g)))
    def eval_at(t):
        cost=0
        for b,x in pref:
            j,r=divmod((len(x)-1)*t.numerator,t.denominator)
            cost+=b[j]*t.denominator+r*x[j]
        return F(cost,t.denominator)
    return min(map(eval_at,ts))

def vertex(gradient,groups,A):
    pairs=[float(x).as_integer_ratio() for x in gradient]
    m=max(q for p,q in pairs)
    assert all(m%q==0 for p,q in pairs)
    z,d,_=solve([p*(m//q) for p,q in pairs],groups)
    w=[A.denominator*d+(A.numerator-A.denominator)*x for x in z]
    g=gcd(*w)
    w=[x//g for x in w]
    feasible(w,groups,A)
    return w

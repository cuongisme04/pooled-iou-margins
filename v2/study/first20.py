"""Linear surrogate minima with a common original-observation normalisation.
Give a primal optimiser and check the residual sign by a different oracle.
"""
from fractions import Fraction as F
from math import lcm
from itertools import accumulate
from quota import solve,feasible

def coefficients(t,u,D):
    n,_,k=t.shape
    x,y=([int(a) for a in z.sum(0).flat] for z in (t,u))
    den=lcm(*y)**2
    top=D*F(k*den,100)
    assert top.denominator==1 and min(y)>0
    a=[top.numerator]*n
    for j,(x0,y0) in enumerate(zip(x,y)):
        s=n*(1 if j<k else -1)*(den//y0**2)
        for i,(tx,uy) in enumerate(zip(t[:,j//k,j%k],u[:,j//k,j%k])):
            a[i]+=s*(int(tx)*y0-int(uy)*x0)
    assert sum(a)==top*n
    return a,F(100,k*den)

def whole(a,sizes):
    # The smallest ratios get weight two. Check by clearing the candidate denominator.
    p,q=sum(a),sum(sizes)
    best=F(p,q)
    for x,size in sorted(zip(a,sizes),key=lambda z:F(*z)):
        p+=x;q+=size;best=min(best,F(p,q))
    v=[x*best.denominator-best.numerator*s for x,s in zip(a,sizes)]
    assert sum(v)+sum(min(0,x) for x in v)==0
    return best

def fixed(a,G):
    ords=[sorted(g,key=a.__getitem__)for g in G]
    prefix=[list(accumulate([0]+[a[j] for j in g]))for g in ords]
    knots={F(i,len(g)) for g in G for i in range(len(g)+1)}
    def ratio(t):
        p,q=t.numerator,t.denominator
        x=q*sum(a)
        for g,b in zip(ords,prefix):
            j,r=divmod(len(g)*p,q)
            x+=q*b[j]+(r*a[g[j]] if r else 0)
        return F(x,(q+p)*len(a))
    v=min(map(ratio,knots))
    res=[x*v.denominator-v.numerator for x in a]
    z,d,cost=solve(res,G)
    w=[d+x for x in z];feasible(w,G,F(2))
    assert cost+sum(res)==0 and sum(x*b for x,b in zip(a,w))==v*sum(w)
    return v

def linear(t,u,D,G):
    a,s=coefficients(t,u,D)
    r=dict(full=whole(a,[1]*len(a)),group=whole([sum(a[i]for i in g)for g in G],list(map(len,G))),fixed=fixed(a,G))
    assert s*r['full']<=s*min(r['group'],r['fixed'])<=s*max(r['group'],r['fixed'])<=D
    return {k:str(v*s)for k,v in r.items()}

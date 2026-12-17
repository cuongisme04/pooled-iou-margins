"""Evaluate a 2x claim on supplied counts or the four-unit demonstration.
In the extracted archive use python3 -IB experiments/compare_shares.py demo
or supply an .npz with T,U (unit,model,class) and integer group vector G.
Both models must be ordered by the unweighted score. Output is aggregate only.
"""
from fractions import Fraction as F
from pathlib import Path
import sys
if not __debug__:raise ValueError('Enable checks')
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1])]
from quota import split, feasible, solve, vertex
from verify import components,score
from pools import Minimise,lead
from profile15 import H,S,Q
import numpy as np
import replay19
CAPS=(F(2),)

def propose(t, u, v):
    """The paired twofold fit, stopping before any threshold inversion."""
    n = len(v)
    anchor = [x*H for x in v]
    _, g, rows, _, _ = Q.terms(t, u, anchor, F(2), True, False)
    a = np.asarray(v, float)
    tau, diag, shift = Q.select(np.asarray(g, float)/S, rows, 1.-a, 2.-a, 180)
    W = [Q.square(x, b, cap, r) for (x, b, cap), r in zip(rows, tau)]
    e = [max(1, int(np.ceil(float(x)*S))) for x in diag]
    retry = 0
    if not Q.certified_diagonal(W, e):
        e = [x + x//10 + 1 for x in e]
        retry = 1
    y = [round(float(z)*H) for z in shift]
    assert len(e) == len(y) == n and len(tau) == 2*t.shape[-1]
    return dict(v=v, tau=tau.tolist(), e=e, y=y, retry=retry,
                failed=bool(retry and not Q.certified_diagonal(W, e)))


def replay_profile(t, u, C, G, record):
    v, tau, e, y = (record[k] for k in ('v', 'tau', 'e', 'y'))
    n, _, k = t.shape
    anchor = [x*H for x in v]
    f, g, rows, _, eps = Q.terms(t, u, anchor, F(2), True, False)
    W = [Q.square(x, b, cap, r) for (x, b, cap), r in zip(rows, tau)]
    assert Q.certified_diagonal(W, e) == (not record['failed'])
    if record['failed']:
        return {cap: (F(-100), F(-100)) for cap in CAPS}
    low, upper, checked = replay19.certify(C, F(2), v, list(map(F, tau)), e, y, F(1), G, CAPS)
    assert low == checked[F(2)][0] and upper == score(C, v) == F(100, k)*f
    eps += sum(F(n*(2*sum(map(abs, row)) + n), S*S) for row in W)
    r = [Q.dot(row, y) for row in W]
    base, slopes = Q.dot(r, r), []
    for i, col in enumerate(zip(*W)):
        c = g[i]*S*H - 2*Q.dot(r, col)
        z = H - anchor[i]
        base += c*z - S*e[i]*(z - y[i])**2
        slopes.append(c - 2*S*e[i]*(z - y[i]))
    for cap in CAPS:
        h = int(H*(cap-1))
        edge = [p - S*d*h for p, d in zip(slopes, e)]
        opt = sum(min(0, s) for s in edge), solve(edge, G)[2]
        expected = tuple(F(100, k)*(f-eps+F(base+h*z, (S*H)**2)) for z in opt)
        assert expected == checked[cap] and expected[0] <= expected[1]
    return checked


def fixed_search(t, u, G, cap):
    """The fixed19 convention, including the equal-weight start and at most 12 moves."""
    opt, w, seen = Minimise(t, u), [1]*len(t), set()
    best, chosen = None, None
    for j in range(13):
        if tuple(w) in seen:
            break
        seen.add(tuple(w))
        feasible(w, G, cap)
        val = lead(t, u, np.asarray(w, dtype=np.int64))
        if best is None or val < best:
            best, chosen = val, w
        if j == 12:
            break
        a = np.asarray(w, dtype=float)
        d = a @ opt.y
        q = (a @ opt.x)/d
        grad = opt.x @ (opt.s/d) - opt.y @ (q*opt.s/d)
        w = vertex(grad, G, cap)
    return chosen, str(best), len(seen)


def trial(t, u, cap):
    v = Minimise(t, u).trial(cap)
    return v.tolist(), str(lead(t, u, v))




def run(t,u,labels,margin):
    assert t.dtype.kind in 'iu' and u.dtype.kind in 'iu' and t.shape==u.shape
    assert t.ndim==3 and t.shape[1]==2 and t.shape[2]>=1 and len(t)==len(labels)
    assert labels.ndim==1 and labels.dtype.kind in 'iu'
    assert all(4*len(t)*sum(v)<2**63 for p in components(t.tolist(),u.tolist()) for a,v in p)
    t,u=t.astype('int64'),u.astype('int64')
    g=split(labels.tolist())
    def bounds(x,y,gg):
        c=components(x.tolist(),y.tolist())
        w,v=trial(x,y,F(2))
        assert F(v)==score(c,w)
        fit=propose(x,y,w)
        low,fixed=replay_profile(x,y,c,gg,fit)[F(2)]
        return low,fixed,F(v)
    tg,ug=(np.stack([x[r].sum(0) for r in g]) for x in (t,u))
    c=components(t.tolist(),u.tolist())
    d=score(c,[1]*len(t))
    if d<=0 or margin<0:raise ValueError('Require leader first and nonnegative margin')
    l,q,z=bounds(t,u,g)
    lg,_,zg=bounds(tg,ug,[list(range(len(g)))])
    w,x,_=fixed_search(t,u,g,F(2))
    feasible(w,g,F(2))
    x=F(x)
    assert x==score(c,w)
    out={}
    print('Unweighted lead',d,'required',margin)
    for name,a,b in [('unrestricted',l,min(x,z,zg)),('group only',max(l,lg),zg),('fixed shares',q,x)]:
        assert a<=b<=d
        status='initial failure' if d<=margin else 'protected' if a>margin else 'refuted' if b<=margin else 'open'
        print(name,status,'lower',str(a),'feasible',str(b))
        out[name]=status
    return out

if __name__=='__main__':
    if sys.argv[1:]==['demo']:
        t=np.array([[80,50],[20,46]]*2,dtype=np.int64)[:,:,None]
        u=np.array([[100,100],[80,92]]*2,dtype=np.int64)[:,:,None]
        ans=run(t,u,np.array([0,0,1,1]),F(0))
        assert ans=={'unrestricted':'refuted','group only':'protected','fixed shares':'refuted'}
    else:
        with np.load(sys.argv[1],allow_pickle=False)as z:run(z['T'],z['U'],z['G'],F(sys.argv[2]) if len(sys.argv)>2 else F(0))

"""Deterministic lower bounds for the raw paired sum of ratios on a box.

Only the search for trial values uses floating point. All accepted bounds use
Python integers and fractions. With K classes, multiply the sum by 100/K only
at output. No adjusted sample objectives or standard errors are computed.
"""
from fractions import Fraction as F
from math import gcd, isqrt
import numpy as np

S = 10**18
H = 1 << 40
R = 10**36


def dot(x,y):
    return sum(i*j for i,j in zip(x,y))


def pooled(T,U,w):
    """Integer totals and rational sum, for a dyadic or integer witness."""
    assert T.shape == U.shape and T.shape[0]==len(w) and T.shape[1]==2
    assert min(w)>0 and all(type(j)==int for j in w)
    def totals(x):
        return [dot(w,map(int,t)) for row in x.transpose(1,2,0) for t in row]
    k=T.shape[-1]
    return sum(sign*F(t,u) for sign,t,u in zip([1]*k+[-1]*k,totals(T),totals(U)))


def sub(x,y):
    """Subtract two vectors represented as a list of integer numerators, common divisor."""
    a,r=x
    b,s=y
    if r==s:
        return [i-j for i,j in zip(a,b)],r
    m=gcd(r,s)
    return [(s//m)*i-(r//m)*j for i,j in zip(a,b)],(r//m)*s


def components(t,u,w):
    """x_i=(T_i-r U_i)/U(w*), b_i=U_i/U(w*), w*=w/H."""
    t,u=list(map(int,t)),list(map(int,u))
    v,j=dot(t,w),dot(u,w)
    assert 0<=v<=j and j>0 and all(0<=a<=b for a,b in zip(t,u))
    return ([H*(a*j-v*b) for a,b in zip(t,u)],j*j),([H*i for i in u],j)


def minratio(x,y,L):
    """Exact lower bound on x.w/y.w over the box, with positive denominator."""
    a,b=x
    c,d=y
    assert len(a)==len(c) and min(a)>=0 and min(c)>=0 and sum(c)>0
    i,j=sum(a),sum(c)
    while True:
        m,h=L.denominator*sum(a),L.denominator*sum(c)
        for u,v in zip(a,c):
            if j*u<i*v:
                m+=(L.numerator-L.denominator)*u
                h+=(L.numerator-L.denominator)*v
        if j*m==i*h:
            return F(m*d,h*b)
        assert j*m<i*h
        i,j=m,h


def terms(T,U,w,L,reverse,scaled):
    """At w*=w/H, d=w_trial-w*, and h=1 or sum(w_trial)/sum(w*),
    h * F(w_trial) = F(w*) + c.d - sum gamma_j(w_trial)*(a_j.d)*(b_j.d).
    Each retained product has 0 < gamma_j <= cap_j. Replace
    gamma_j*x*y by at most cap_j*(t*x+y)^2/(4t), t>0.
    """
    n,_,k=T.shape
    assert L>=1 and H%L.denominator==0 and H<=min(w)<=max(w)<=L*H
    f=pooled(T,U,w)
    # When scaled, bound h F rather than F. The final transfer uses the
    # larger endpoint of h if the bound is positive and the smaller otherwise.
    s=F(sum(w),H)
    m=([H]*n,sum(w)) if scaled else ([0]*n,1)
    bend=(F(n)/s,L*F(n)/s) if scaled else (F(1),F(1))
    c=[(S*f*m[0][0])//m[1]]*n
    rows=[]
    for j in range(k):
        (x0,b0),(x1,b1)=[components(T[:,i,j],U[:,i,j],w) for i in (0,1)]
        a=sub(x0,x1)
        c=[i+S*q//a[1] for i,q in zip(c,a[0])]
        # p_m = b_m.w_trial. Signed residuals use numerator x_m.d.
        # h(a0/p0 - a1/p1) = a - a*(p0-h)/p0 - a1*(p0-p1)*h/(p0*p1).
        # Replacing p0 with p1 in term one and a1 with a0 in term two
        # is the same identity. Here aj denotes xj.d, and a=a0-a1.
        p0,p1=[F(sum(v),d) for v,d in [b0,b1]]
        cap=1/(p0*p1)
        if scaled:
            cap=min(1/(p0*minratio(b1,m,L)),1/(p1*minratio(b0,m,L)))
        rows.append((a,sub(b1 if reverse else b0,m),1/(p1 if reverse else p0)))
        rows.append((x0 if reverse else x1,sub(b0,b1),cap))
    # Signed d makes floors alone insufficient. Bound every gradient error.
    eps=F((k+int(scaled))*n,S)*(L-1)
    return f, c, rows, bend, eps


def factors(rows):
    x,y,w=zip(*rows)
    def real(a):
        return np.asarray([[q/d for q in v] for v,d in a])
    return real(x),real(y),np.sqrt(np.asarray(list(map(float,w))))[:,None]/2


def select(c,rows,l,h,iters=180):
    """Heuristic only. Search diagonal ellipsoids and product scales.

    For each D, a box-constrained tangent point improves the diagonal
    bound. The low-rank dual update balances D against the current chord
    error. A small positive ridge keeps all active directions visible.
    """
    x,y,g=factors(rows)
    n=len(c)
    m=len(x)
    width=h-l
    assert np.all(width>0)
    lim=np.maximum(abs(c),max(1e-13,1e-3*abs(c).mean()))
    t=np.sqrt(((y*y)@(1/lim)+1e-20)/((x*x)@(1/lim)+1e-20))
    init=np.log(np.clip(t,1e-6,1e6))
    logt=init.copy()
    v=np.zeros(n)
    value=-np.inf
    eye=np.eye(m)
    dual=eye*1e-5
    for k in range(iters):
        t=np.exp(logt)[:,None]
        W=g*(x*np.sqrt(t)+y/np.sqrt(t))
        M=dual@W
        q=np.maximum(np.sum(W*M,axis=0),0)
        delta=c-2*(v@W.T)@W
        d=np.maximum(np.sqrt(delta**2+4*q)/width,1e-15)
        A=(W/d)@W.T
        z=np.linalg.eigvalsh(A)[-1]
        assert np.isfinite(z)
        D=d*(max(z,1.)*1.00001)
        mid=(l+h)/2
        v=np.clip(mid-delta/(2*d),l,h)
        yr=W@v
        lin=c-2*yr@W
        score=(yr@yr)+np.minimum(lin*l-D*(l-v)**2,lin*h-D*(h-v)**2).sum()
        if score>value:
            value=score
            best=(t[:,0].copy(),D.copy(),v.copy(),W.copy())
        B=(A+eye)/2
        dual=B@dual@B.T
        dual=(dual+dual.T)/2+1e-19*eye
        if k>=25:
            grad=(M/d+yr[:,None]*v)*g*(x*np.sqrt(t)-y/np.sqrt(t))
            step=np.clip(grad.sum(axis=1)/(1e-18+np.abs(grad).sum(axis=1)), -1,1)
            logt=np.clip(logt-0.08*step/np.sqrt(1+(k-25)*0.02),init-2,init+2)
    t,D,v,W=best
    for k in range(40):
        v=np.clip(mid-(c-2*(W@v)@W)/(2*D),l,h)
    return t,D,v


def square(x,y,cap,t):
    """Rational upper square-root, then downward rounding of signed slopes."""
    t=F(float(t))
    assert t>0 and cap>0
    a,b=x
    u,v=y
    m=cap/(4*t)
    r=isqrt((S*S*m.numerator)//m.denominator)+1
    assert F(r*r,S*S)>=m
    d=b*v*t.denominator
    return [(r*(t.numerator*v*i+t.denominator*b*j))//d for i,j in zip(a,u)]


def posdef(a):
    """Exact Sylvester criterion via Bareiss elimination. a is symmetric."""
    n=len(a)
    prev=1
    for k in range(n):
        p=a[k][k]
        if p<=0:
            return False
        for i in range(k+1,n):
            for j in range(i,n):
                z=a[i][j]*p-a[k][i]*a[k][j]
                q,r=divmod(z,prev)
                assert r==0
                a[i][j]=q
        prev=p
    return True


def certified_diagonal(W,D):
    """W/S and diag(D/S) satisfy the Schur condition if the test passes.

    Round the *whole* reciprocal upwards, before multiplication with a
    column outer product. This is an order on PSD matrices, not entries.
    """
    assert min(D)>0 and all(type(v)==int for v in D)
    a=np.asarray(W,object)
    assert a.shape[1]==len(D) and all(type(v)==int for v in a.ravel())
    q=np.asarray([(R+v-1)//v for v in D],object)
    G=((a*q)@a.T).tolist()
    return posdef([[int(i==j)*R*S-v for j,v in enumerate(row)] for i,row in enumerate(G)])


def lower(T,U,w,L,reverse=False,scaled=False,iters=180):
    f,c,rows,bend,eps=terms(T,U,w,L,reverse,scaled)
    n=len(w)
    l=[H-v for v in w]
    h=[H*L.numerator//L.denominator-v for v in w]
    t,d,y=select(np.asarray(c,float)/S,rows,np.asarray(l,float)/H,np.asarray(h,float)/H,iters)
    W=[square(x,b,v,j) for (x,b,v),j in zip(rows,t)]
    # Per row, |e.d| <= n*(L-1)/S. Cover the square perturbation.
    eps+=sum(F(n*(2*sum(map(abs,row))+n),S*S)*(L-1)**2 for row in W)
    D=[max(1,int(np.ceil(float(x)*S))) for x in d]
    # A certificate is required, even if the floating optimizer reports success.
    if not certified_diagonal(W,D):
        D=[x+x//10+1 for x in D]
        if not certified_diagonal(W,D):
            return None
    v=[round(float(a)*H) for a in y]
    r=[dot(row,v) for row in W]
    # -||Wd||² >= -sum D_i(d_i-y_i)² - 2 <Wy,Wd> + ||Wy||².
    # Each concave term attains its minimum at a coordinate endpoint.
    val=dot(r,r)
    for i,col in enumerate(zip(*W)):
        a=c[i]*S*H-2*dot(r,col)
        val+=min(a*z-S*D[i]*(z-v[i])**2 for z in [l[i],h[i]])
    ans=f+F(val,(S*H)**2)-eps
    return min(ans/j for j in bend)

"""Honour Thesis | Rational gradient and paired-ratio enclosures. Python 3.9+."""
from fractions import Fraction as F
from math import isqrt
from numbers import Integral

S=10**15
def rational(x):
    # Fraction may retain fixed-width NumPy integers. Never multiply them.
    q=F(x)
    return F(int(q.numerator),int(q.denominator))
def upper(a,b):
    return -((-a)//b)
def minimum(A,B,a,b):
    """Minimum of A.w / B.w over w in [b,a], as two integers."""
    n,d=sum(A),sum(B)
    if min(B)<0 or d<=0 or not a>=b>0:raise ValueError('unsupported ratio')
    while True:
        m,h=b*sum(A),b*sum(B)
        for x,y in zip(A,B):
            if x*d<y*n:
                m+=(a-b)*x
                h+=(a-b)*y
        if m*d==n*h:return m,h
        if m*d>n*h:raise ArithmeticError('ratio increased')
        n,d=m,h
def bounds(A,B,a,b,scale=S):
    n,d=minimum(A,B,a,b)
    x,y=minimum([-t for t in A],B,a,b)
    return scale*n//d,-(scale*x//y)
def prepare(rows):
    n=len(rows)
    k=len(rows[0][0])
    if n<1 or k<1 or any(len(r)!=4 or any(len(v)!=k for v in r) for r in rows):
        raise ValueError('inconsistent dimensions')
    if not all(isinstance(x,Integral) for r in rows for v in r for x in v):
        raise ValueError('counts must be integral')
    D=F(0)
    classes=[]
    g=[F(0)]*n
    for j in range(k):
        def terms(offset):
            T=[int(r[offset][j]) for r in rows]
            U=[int(r[offset+1][j]) for r in rows]
            t,u=sum(T),sum(U)
            if not u or not all(0<=x<=y for x,y in zip(T,U)):raise ValueError('invalid class')
            return F(t,u),u*u,[x*u-y*t for x,y in zip(T,U)],[y*u for y in U]
        d0,v,A,B=terms(0)
        d1,w,V,C=terms(2)
        D+=d0-d1
        P,Q,V,B,C=zip(*[(a*w-x*v,b*w-y*v,x*v,b*w,y*v) for a,b,x,y in zip(A,B,V,C)])
        for i,t in enumerate(P):g[i]+=F(t,v*w)
        classes.append((P,Q,V,B,C,v*w))
    return D,sum(map(abs,g)),classes
def paired(info,L,c,details=None):
    """Return a lower limit on the adjusted objective, a raw lower limit and a spread ceiling."""
    D,g1,classes=info
    L,c=rational(L),rational(c)
    if L<1 or c<0:raise ValueError('bad shift or coefficient')
    a,b=L.numerator,L.denominator
    left=[0]*len(classes[0][0])
    right=left.copy()
    raw=err=F(0)
    for P,Q,V,B,C,k in classes:
        Y=bounds(V,C,a,b)
        H=bounds(Q,C,a,b)
        RR=[bounds([S*p-y*q for p,q in zip(P,Q)],B,a,b,1) for y in Y]
        R=min(t[0] for t in RR),max(t[1] for t in RR)
        raw+=F(R[0],S)
        err+=F(max(map(abs,R)),S)+F(max(map(abs,Y))*sum(map(abs,Q)),S*k)
        for i,(p,q,v,u,w) in enumerate(zip(P,Q,V,B,C)):
            corners=[S*S*p-S*y*q-h*(S*v-y*w) for y in Y for h in H]
            low=min(corners)-S*R[1]*u
            high=max(corners)-S*R[0]*u
            # Signed derivative interval, in units of 1/S, denominator in [1,L].
            left[i]+=low//(k*S) if low<=0 else (low*b)//(a*k*S)
            right[i]+=upper(high,k*S) if high>=0 else upper(high*b,a*k*S)
    scale=F(100,len(classes))
    rho=(L-1)/(L+1)
    lead=scale*(D+max(raw,-rho*(g1+err)))
    ss=sum(max(abs(x),abs(y))**2 for x,y in zip(left,right))
    h=isqrt(ss)
    spread=scale*L*F(h+int(h*h<ss),S)
    if details is not None: details.update(left=left,right=right)
    return lead-c*spread,lead,spread

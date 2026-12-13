"""Honour Thesis | Rational lower endpoint for paired pooled IoU on an unrestricted box.

Rows are (T0,U0,T1,U1), each entry an integer vector over K scored classes.
The coefficient c must be a rational upper bound on the desired critical value.
No libraries beyond Python 3.9+. No training, bootstrap, or local optimisation.
"""
from fractions import Fraction as F
from math import isqrt
from numbers import Integral

SCALE=10**15
def ceiling(y):
    return -((-y.numerator*SCALE)//y.denominator)
def root_up(y):
    # The elementary floor identity floor(sqrt(floor(u))) = floor(sqrt(u)).
    v=isqrt((y.numerator*SCALE**2)//y.denominator)
    return F(v+1,SCALE)

def coefficients(rows):
    n=len(rows)
    K=len(rows[0][0])
    if n<1 or K<1 or any(len(row)!=4 or any(len(v)!=K for v in row) for row in rows):
        raise ValueError('inconsistent dimensions')
    if not all(isinstance(x,Integral) for r in rows for col in r for x in col):
        raise ValueError('counts must be integers')
    scale=F(100,K)
    D,F1,F2=F(0),F(0),F(0)
    g=[F(0)]*n
    E=[[F(0)]*n for _ in range(3)]
    for k in range(K):
        def terms(b):
            t=[int(r[b][k]) for r in rows]
            u=[int(r[b+1][k]) for r in rows]
            U,T=sum(u),sum(t)
            if U<=0 or not all(0<=z<=y for z,y in zip(t,u)):
                raise ValueError('unsupported class or invalid intersections')
            return F(T,U),[F(z*U-y*T,U*U) for z,y in zip(t,u)],[F(y,U) for y in u]
        d0,A,B=terms(0)
        d1,V,C=terms(2)
        D+=scale*(d0-d1)
        P=[x-y for x,y in zip(A,V)]
        Q=[x-y for x,y in zip(B,C)]
        p,v,q=[sum(map(abs,a)) for a in (P,V,Q)]
        F1+=scale*p
        F2+=scale*v*q
        for i in range(n):
            g[i]+=scale*P[i]
            E[0][i]+=scale*abs(P[i])
            E[1][i]+=scale*(p*B[i]+abs(V[i])*q+v*abs(Q[i]))
            E[2][i]+=scale*(v*q*(B[i]+C[i]))
    if sum(g)!=0:raise ArithmeticError('nonzero radial derivative')
    X=[tuple(ceiling(y) for y in col) for col in [list(map(abs,g)),*E]]
    return D,sum(map(abs,g)),sum(y*y for y in g),F1,F2,X

def endpoint(info,L,c):
    D,g1,s2,p,vq,X=info
    L,c=F(L),F(c)
    if L<1 or c<0:raise ValueError('bad shift or critical value')
    w=(L-1)/(L+1)
    s=1/(1-w)
    dlow=D-w*g1-w*w*(s*p+s*s*vq)
    weights=(F(1),w*s,w*s*s,w*w*s**3)
    # Each input column is rounded upwards in units of 1/SCALE.
    m2=sum(sum(a*b for a,b in zip(weights,col))**2 for col in zip(*X))/SCALE**2
    spread=(1+w)*root_up(m2)
    return dlow-c*spread,dlow,spread

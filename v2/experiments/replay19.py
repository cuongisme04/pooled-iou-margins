"""Fixed-share proof replay adapted from the frozen profile checker. No calls to the proposer.
Counts may be read with verify.components. All decoded certificate vectors
are Python integers or fractions. NumPy is used only for object-array dot products.
"""
from fractions import Fraction as F
from math import isqrt
import numpy as np
from verify import score
from quota import replay
S,H,R=10**18,25<<40,10**36

def schur(mat,diag):
    assert all(type(v)==int and v>0 for v in diag)
    m=len(mat)
    # Outer products of integer columns. Separate lower triangular evaluation.
    x=np.array(mat,dtype=object)
    z=x*np.array([-(-R//v) for v in diag],dtype=object)
    a=[]
    for i in range(m):
        row=(-z[:i+1]@x[i]).tolist()
        row[i]+=R*S
        a.append(row)
    # Bareiss elimination on the lower triangle.
    previous=1
    for k in range(m):
        diag=a[k][k]
        assert diag>0
        for i in range(k+1,m):
            for j in range(k+1,i+1):
                value=a[i][j]*diag-a[i][k]*a[j][k]
                assert value%previous==0
                a[i][j]=value//previous
        previous=diag

def certify(C,L,w,scales,e,y,at,groups,caps):
    n=len(C[0][0][0]);k=len(C)
    assert __debug__ and 1<=at<=L and H%L.denominator==0 and H%at.denominator==0
    assert len(w)==len(e)==len(y)==n and len(scales)==2*k
    assert all(type(j)==int for v in [w,e,y] for j in v)
    assert min(w)>=L.denominator and max(w)<=L.numerator
    assert all(isinstance(v,F) and v>0 for v in scales)
    E=L.denominator
    g=[0]*n;W=[]
    def row(x,den,b,base,cap):
        t=scales[len(W)]
        h=cap*S*S/(4*t)
        root=1+isqrt(h.numerator//h.denominator)
        assert root**2>=h
        W.append([(root*(t.numerator*p*base+q*t.denominator*den))//(den*base*t.denominator) for p,q in zip(x,b)])
    def parts(t,u):
        p=sum(x*v for x,v in zip(t,w))
        d=sum(x*v for x,v in zip(u,w))
        return [E*(d*x-p*j)for x,j in zip(t,u)],[E*j for j in u],d
    for pair in C:
        x,b,d=parts(*pair[0]);z,c,f=parts(*pair[1])
        v=[i*f*f-j*d*d for i,j in zip(x,z)]
        g=[i+(S*j)//(d*d*f*f)for i,j in zip(g,v)]
        row(v,d*d*f*f,c,f,F(f,sum(c)))
        row(x,d*d,[p*f-q*d for p,q in zip(b,c)],d*f,F(d*f,sum(b)*sum(c)))
    schur(W,e)
    a=[sum(q*z for q,z in zip(v,y)) for v in W]
    eps=F(n*k,S)*(L-1)+F(n*(sum(2*abs(i)for v in W for i in v)+n*len(W)),S*S)*(L-1)**2
    s=score(C,w)
    # Rebuild the polynomial at each endpoint instead of using the hinge transform.
    m=[p*S*H-2*sum(i*j for i,j in zip(col,a))for p,col in zip(g,zip(*W))]
    lo=[H-(H//E)*v for v in w]
    def direct(test):
        gap=int(H*(test-1))
        value=sum(i*i for i in a)
        for p,d,r,l in zip(m,e,y,lo):
            u=l+gap
            value+=min(l*p-S*d*(l-r)**2,u*p-S*d*(u-r)**2)
        return s+F(100,k)*(F(value,S*S*H*H)-eps)
    lower=direct(L)
    checks={}
    for cap in caps:
        assert 1<=cap<=L and H%cap.denominator==0
        h=int((cap-1)*H)
        y0=sum(i*i for i in a)
        edge=[]
        for p,d,r,l in zip(m,e,y,lo):
            a0=l*p-S*d*(l-r)**2
            a1=(l+h)*p-S*d*(l+h-r)**2
            y0+=a0
            edge.append(a1-a0)
        q=replay(edge,groups)
        fixed=s+F(100,k)*(F(y0+q,S*S*H*H)-eps)
        whole=direct(cap)
        assert whole<=fixed and fixed<=score(C,[1]*n)
        checks[cap]=(whole,fixed)
    return lower,s,checks

"""Stand-alone simultaneous lower-profile checker. No calls to the proposer.
Counts may be read with verify.components. All decoded certificate vectors
are Python integers or fractions. NumPy is used only for object-array dot products.
"""
from fractions import Fraction as F
from math import isqrt
import numpy as np
from verify import score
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

def centred(C,L,w,scales,e,y,at):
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
    # The exact diagonal test was performed on this same digest by recheck15.py.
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
    # polynomial in integer displacement, then in x=(lambda-1)/(lambda+1).
    mid=(int(H*L)+H)//2
    assert mid*2==H*(L+1)
    old=[v+mid-H for v in lo]
    c0=sum(i*i for i in a)+sum(p*z-S*d*(z-r)**2 for p,d,r,z in zip(m,e,y,old))
    c1=mid*sum(abs(p-2*S*d*(z-r))for p,d,r,z in zip(m,e,y,old))
    c2=S*sum(e)*mid**2
    scale=F(100,k*S*S*H*H)
    C0=s-F(100,k)*eps+scale*c0
    C1=scale*c1;C2=scale*c2
    def at_factor(u):
        x=(u-1)/(u+1)
        return C0-C1*x-C2*x*x
    assert lower==at_factor(L) and C2>0 and C1>=0
    J=1<<20
    l=J;h=int(L*J)+1
    while h>l+1:
        pivot=(l+h)//2
        if at_factor(F(pivot,J))>0:l=pivot
        else:h=pivot
    q=L if lower>0 else F(l,J)
    def coord(u):
        # separate evaluation directly at the two endpoints of the scaled box
        bottom=F(H)*(L+1)/(u+1);top=bottom*u
        den=bottom.denominator*top.denominator
        v1=(bottom-H)*den;v2=(top-H)*den
        assert v1.denominator==v2.denominator==1
        v1,v2=int(v1),int(v2)
        value=sum(i*i for i in a)*den*den
        for p,d,r,z in zip(m,e,y,lo):
            x=z*den+v1;j=z*den+v2
            value+=min(p*x*den-S*d*(x-r*den)**2,p*j*den-S*d*(j-r*den)**2)
        return s-F(100,k)*eps+scale*F(value,den*den)
    assert at_factor(q)==coord(q) and (q==1 or coord(q)>0)
    if q+F(1,J)<=L:assert at_factor(q+F(1,J))==coord(q+F(1,J))<=0
    assert lower<=s
    return {'radius':str(q),'mark':float(at_factor(q)),'coeff':[str(C0),str(C1),str(C2)],'at2':float(at_factor(F(2))) if L>=2 else None}

def verify_centre(C,path,L,b):
    with np.load(path,allow_pickle=False)as z:
        return centred(C,L,z['anchor'].tolist(),[F(float(t))for t in z['scale']],list(map(int,z['diagonal'])),list(map(int,z['tangent'])),F(b['radius']))

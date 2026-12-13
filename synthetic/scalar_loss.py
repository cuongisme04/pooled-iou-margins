"""Exact synthetic checks of uniform summary bounds on paired segmentation scores.
Uses no benchmark data or solver. Class confusion matrices are constructed directly.
"""
from fractions import Fraction as F
from math import lcm
from itertools import product
from random import Random
def matrix(rows):
    k=len(rows)
    assert all(len(x)==k and all(isinstance(i,int) and i>=0 for i in x) for x in rows)
    t=[row[i] for i,row in enumerate(rows)]
    u=[sum(row)+sum(r[i] for r in rows)-t[i] for i,row in enumerate(rows)]
    return t,u
def score(model,q):
    T,U=zip(*map(matrix,model))
    tk=list(zip(*T))
    uk=list(zip(*U))
    weightsum=lambda row:sum(x*y for x,y in zip(q,row))
    return F(100,len(tk))*sum(F(weightsum(a),weightsum(b)) for a,b in zip(tk,uk))
def summaries(model):
    T,U=zip(*map(matrix,model))
    n=len(model); k=len(T[0])
    sig=[F(0)]*n
    for a,b in zip(zip(*T),zip(*U)):
        old=F(sum(a),sum(b))
        for i in range(n):sig[i]+=F(n*100,k*sum(b))*(a[i]-b[i]*old)
    assert sum(sig)==0
    return score(model,[1]*n),sig
def bounds(pair,L,q):
    left,right=pair
    (a,u),(b,v)=map(summaries,pair)
    psi=[x-y for x,y in zip(u,v)]
    actual=score(left,q)-score(right,q)
    proxy=a-b+F(2,len(q))/(L+1)*sum(x*y for x,y in zip(psi,q))
    # Squared comparison avoids rounding the square root.
    assert (actual-proxy)**2*27*(L+1)**2<=100**2*(L-1)**4
    e=a-b-(L-1)/(L+1)*sum(map(abs,psi))/len(psi)
    assert e<=proxy
    if all(w==(L if x<0 else 1) for w,x in zip(q,psi)):assert e==proxy
    return actual
def example(K,L):
    t=L/(L+1)
    f=((1-t)/(2-t)+t/(1+t))/2
    delta=(L-1)**2/(6*(L+2)*(1+2*L))
    assert F(1,3)-f==delta
    u=(2*f/(1+f)+F(1,2))/2-t/4
    N=lcm(4,u.denominator)
    def build(i,kind):
        x=[[0]*K for _ in range(K)]
        for j in range(0,K-1,2):
            ok=[N//2,N//2] if kind==0 else [N*(1-i),N*i] if kind==1 else [int(N*(u+F(i,4)))]*2
            for b in [0,1]:
                x[j+b][j+b]=ok[b]
                x[j+b][j+1-b]=N-ok[b]
        if K%2:x[-1][-1]=N
        assert all(sum(row)==N for row in x)
        return x
    A,C,B=[[build(i,k) for i in range(2)] for k in range(3)]
    assert summaries(A)==summaries(C) and summaries(B)[1][0]!=0
    assert summaries(A)[0]>summaries(B)[0]
    a,b=[bounds((leader,B),L,[1,L]) for leader in (A,C)]
    assert a>0>b and a-b==F(2*(K//2),K)*100*delta
    for q in ([L,1],[1,1],[1,(1+L)/2]):
        assert bounds((A,B),L,q)>=a and bounds((C,B),L,q)>=b
def small_image(L):
    # Fractions of three image types on a fixed, 16-pixel support.
    t=L/(1+L)
    f=((1-t)/(2-t)+t/(1+t))/2
    v=(2*f/(1+f)+F(1,2))/2
    b=(1+L)*v-3*L/4
    p=[F(1,2)-4*b/3,4*b/3,F(1,2)]
    assert sum(p)==1 and min(p)>F(1,8)
    def cm(a,b):
        return [[a,8-a],[8-b,b]]
    A=[cm(4,4)]*3
    C=[cm(8,0),cm(8,0),cm(0,8)]
    B=[cm(0,0),cm(3,3),cm(6,6)]
    def profile(model):
        Ts,Us=zip(*map(matrix,model))
        base=score(model,p)
        mean=lambda x:sum(a*w for a,w in zip(x,p))
        influence=[F(0)]*3
        for a,u in zip(zip(*Ts),zip(*Us)):
            r=mean(a)/mean(u)
            for i in range(3):influence[i]+=50*(a[i]-u[i]*r)/mean(u)
        assert mean(influence)==0
        return base,influence
    assert profile(A)==profile(C) and profile(A)[0]>profile(B)[0]
    assert len(set(profile(B)[1]))==3
    def leads(q):
        w=[x*y for x,y in zip(q,p)]
        return [score(model,w)-score(B,w) for model in [A,C]]
    a,c=leads([1,1,L])
    assert a>0>c and a-c==100*(L-1)**2/(6*(L+2)*(1+2*L))
    for q in product([1,(1+L)/2,L],repeat=3):
        x,y=leads(q)
        assert x>=a and y>=c
if __name__=='__main__':
    assert __debug__
    for L in map(F,['1.0001','1.1','1.25','2','5','100']):
        for k in [2,3,4,5,19]:example(k,L)
    for i in range(1,51):small_image(1+F(i,100))
    print('50 three-type constructions with fixed image size and probability floor verified.')
    rng=Random(1613)
    for _ in range(20):
        n,k=3,3
        totals=[[rng.randrange(1,35) for _ in range(k)] for _ in range(n)]
        def make():
            def draw(count):
                x=rng.choices(range(k),k=count)
                return [x.count(i) for i in range(k)]
            return [[draw(t) for t in a] for a in totals]
        pair=(make(),make())
        for L in map(F,['1.01','1.25','2','5']):
            for q in product([1,(1+L)/2,L],repeat=n):bounds(pair,L,q)
    print('30 paired constructions, 2160 rational weight checks, identical scalar releases and opposite worst signs verified.')

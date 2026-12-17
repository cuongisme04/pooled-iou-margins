from fractions import Fraction as R
from numbers import Integral
def components(X,Y):
    n=len(X)
    assert len(Y)==n>0
    k=len(X[0][0])
    assert k>0 and all(len(r)==2 and all(len(x)==k for x in r) for a in [X,Y]for r in a)
    def pair(j,h):
        x=[r[h][j]for r in X];u=[r[h][j]for r in Y]
        assert all(isinstance(a,Integral)and isinstance(b,Integral)and 0<=a<=b for a,b in zip(x,u))
        assert sum(map(int,u))>0
        return list(map(int,x)),list(map(int,u))
    return [[pair(j,0),pair(j,1)]for j in range(k)]

def dot(x,w):
    return sum(a*b for a,b in zip(x,w))

def score(C,w):
    return R(100,len(C))*sum(R(dot(a,w),dot(b,w))*s for pair in C for s,(a,b)in zip([1,-1],pair))

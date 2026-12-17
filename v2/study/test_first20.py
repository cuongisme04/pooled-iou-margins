"""Small public analytical and exhaustive tests for the first-order predictions."""
from fractions import Fraction as F
from itertools import product
import random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from first20 import coefficients,linear
def test():
    rng=random.Random(192)
    for n in range(2,7):
        for run in range(12):
            t,u=[np.zeros((n,2,2),dtype='int64')for _ in (1,2)]
            for key in np.ndindex(t.shape):
                u[key]=rng.randint(1,50);t[key]=rng.randint(0,int(u[key]))
            def R(a,b):
                return 50*sum([(-1)**j*F(int(a[j,k]),int(b[j,k]))for j,k in np.ndindex((2,2))])
            d=R(t.sum(0),u.sum(0))
            k=rng.randint(1,n-1);G=[list(range(k)),list(range(k,n))]
            lin=linear(t,u,d,G)
            # direct first variation on mean-one weights
            def first(w):
                x,y=[m.sum(0)for m in (t,u)]
                a,b=[np.array(w,dtype=object)@m.reshape(n,4)for m in (t,u)]
                der=50*sum((-1)**(j//2)*(a[j]*y0-x0*b[j])/F(y0*y0)for j,(x0,y0) in enumerate(zip(map(int,x.flat),map(int,y.flat))))
                return d+n*der/sum(w)
            corners=list(product((F(1),F(2)),repeat=n))
            assert F(lin['full'])==min(map(first,corners))
            assert F(lin['group'])==min(first(w) for w in corners if all(len(set(w[i]for i in g))==1 for g in G))
            # One equality. Enumerate vertices by leaving a single coordinate free.
            A=[n-k]*k+[-k]*(n-k);pts=set()
            for corner in corners:
                for j in range(n):
                    v=list(corner);v[j]-=sum(a*b for a,b in zip(v,A))/A[j]
                    if 1<=v[j]<=2:pts.add(tuple(v))
            assert F(lin['fixed'])==min(map(first,pts))
    print('60 count fixtures passed on all three domains')
if __name__=='__main__':test()

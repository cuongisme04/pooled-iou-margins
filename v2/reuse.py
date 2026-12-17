"""Use with the extracted v2 release, assertions enabled.

For the twofold certificate of an oriented pair, vary translation and common
placement while retaining the anchor, squared rows, rounding and diagonal.
The ceiling concerns that family alone. A fresh proof uses a new fit.
"""
from fractions import Fraction as F
from pathlib import Path
import sys, tempfile, time, math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from profile15 import profile,Q,S,H as J0
from proof15 import decode
from verify import components
from audit import demo,analyse
from pools import Minimise,lead

if not __debug__:
    raise RuntimeError('Use Python with assertions enabled.')

class Bound:
    def __init__(self,root,t,u):
        start=time.perf_counter()
        with np.load(root,allow_pickle=False) as x:
            self.v=x['anchor'].tolist();self.y=list(map(int,x['tangent']))
            self.e=list(map(int,x['diagonal']));sc=x['scale']
        self.k=k=t.shape[2];n=len(t)
        f,self.c,R,_,eps=Q.terms(t,u,[a*J0 for a in self.v],F(2),True,False)
        self.w=[Q.square(a,b,d,p) for (a,b,d),p in zip(R,sc)]
        assert Q.certified_diagonal(self.w,self.e)
        eps+=sum(F(n*(2*sum(map(abs,row))+n),S*S)for row in self.w)
        self.base=f-eps
        self.W=np.asarray(self.w,float)/S;self.grad=np.array(self.c,float)/S;self.E=np.array(self.e,float)/S
        self.setup=time.perf_counter()-start
    def direct(self,a,b,Y,feas=True):
        # q, the gradient and the diagonal are represented at scales 1, S, S.
        # Integer displacement denominator m includes both endpoints exactly.
        m=math.lcm(J0,a.denominator,b.denominator)
        L=int(m*a);R=int(m*b)
        yy=Y if feas else [z*(m//J0)for z in self.y]
        r=[Q.dot(row,yy)for row in self.w]
        quad=Q.dot(r,r)
        lower=quad;upper=-quad;gap=0
        for v,c,e,col,y in zip(self.v,self.c,self.e,zip(*self.w),yy):
            l=L-v*m;u=R-v*m
            if feas:assert l<=y<=u
            p=c*S*m-2*Q.dot(r,col)
            lower+=min(p*l-S*e*(l-y)**2,p*u-S*e*(u-y)**2)
            if feas:
                upper+=c*S*m*y+S*e*(y-l)*(y-u)
                grad=p+S*e*(2*y-l-u)
                gap+=max((y-l)*grad,(y-u)*grad)
        unit=lambda x:F(100,self.k)*(self.base+F(x,(S*m)**2))
        if feas:
            assert upper-lower==gap>=0
            return unit(lower),unit(upper)
        return unit(lower)
    def refit(self,a,b,initial=None):
        start=time.perf_counter()
        l=float(a)-np.asarray(self.v);u=float(b)-np.asarray(self.v);mid=(l+u)/2
        m=math.lcm(J0,a.denominator,b.denominator)
        L=int(a*m);R=int(b*m)
        z=mid;y=mid
        if initial is None:
            # Step on the convex alphaBB program in the diagonal norm.
            # Identical accelerated iteration budget for the two placements.
            for h in range(512):
                x=np.clip(mid+((z@self.W.T)@self.W-self.grad/2)/self.E,l,u)
                z=x+(h/(h+3))*(x-y)
                y=x
            ys=[min(R-v*m,max(L-v*m,round(r*m))) for r,v in zip(y,self.v)]
        else:ys=initial
        lo,hi=self.direct(a,b,ys)
        took=time.perf_counter()-start
        return dict(lo=str(lo),hi=str(hi),elapsed=took),ys

def ceiling(b,L,s,y):
    """Exact rational calculation on the ray of one feasible iterate."""
    den=math.lcm(J0,s.denominator,(s*L).denominator)
    x=[(F(j,den)+v)/s for j,v in zip(y,b.v)]
    assert all(1<=j<=L for j in x)
    def shifted(h):
        z=[h*j-v for j,v in zip(x,b.v)]
        q=b.base+sum(c*zi for c,zi in zip(b.c,z))/S
        q-=sum((sum(a*zi for a,zi in zip(row,z))/S)**2 for row in b.w)
        q+=h*h*sum(e*(j-1)*(j-L) for e,j in zip(b.e,x))/S
        return F(100,b.k)*q
    zero,one,two=map(shifted,map(F,(0,1,2)))
    quad=(two-2*one+zero)/2
    slope=one-zero-quad
    assert quad<=0
    candidates=[F(1),F(2)/L]
    if quad<0:
        x0=-slope/(2*quad)
        if 1<=x0<=F(2)/L:candidates.append(x0)
    return shifted(s),max(map(shifted,candidates))

def check(t,u,dest,L):
    assert 1<L<2 and J0%L.denominator==0
    original=analyse(t,u,dest)['base']
    if 'failure' in original:raise ArithmeticError('No outer proof')
    b=Bound(dest/'base.npz',t,u)
    assert b.direct(F(1),F(2),None,False)==F(original['lower'])
    maxima=[];achieved=[]
    for title,s in [('fixed face',F(1)),('centred',F(3)/(1+L))]:
        raw=b.direct(s,s*L,None,False)
        tuned,y=b.refit(s,s*L)
        hi,upper=ceiling(b,L,s,y)
        assert max(raw,F(tuned['lo']))<=hi==F(tuned['hi'])<=upper
        maxima.append(upper);achieved.extend([raw,F(tuned['lo'])])
        print(title,'stored / tuned / gap',float(raw),float(F(tuned['lo'])),float(hi-F(tuned['lo'])))
    assert max(achieved)<=min(maxima)
    print('upper bound over all common placements and translations',float(min(maxima)))
    w=Minimise(t,u).trial(L)
    path=dest/'fresh.npz'
    fresh=profile(t,u,L,w,path)
    if fresh.get('failed'):
        print('No fresh certificate.');return
    lo,_,hi=decode(components(t.tolist(),u.tolist()),path,L,F(fresh['radius']))
    assert hi==lead(t,u,w) and max(achieved+[lo])<=hi
    print('fresh lower / feasible',float(lo),float(hi))

if __name__=='__main__':
    if sys.argv[1:]==['demo']:
        with tempfile.TemporaryDirectory() as tmp:
            for i,(t,u)in enumerate(demo()):check(t,u,Path(tmp)/str(i),F(3,2))
    else:
        src,ratio,out=sys.argv[1:]
        with np.load(src,allow_pickle=False)as q:
            t,u=q['T'],q['U']
            assert t.dtype.kind in 'iu' and u.dtype.kind in 'iu' and np.all(t<=u)
            assert 0<=t.min() and 0<=u.min() and int(u.max())*len(u)*(1<<21)<1<<63
            check(t.astype('int64'),u.astype('int64'),Path(out),F(ratio))

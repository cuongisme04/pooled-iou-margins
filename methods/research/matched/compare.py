"""Honour Thesis. Diagnostic at Lambda=2 on the original joint partition.
Reproduce the heap key and witness set in research/joint/joint.py. Add four
arms without changing the split order. All lower endpoints are in class-sum
units internally. Only the final display uses points.
"""
import sys,time
from pathlib import Path
from fractions import Fraction as F
from heapq import heappop,heappush
import numpy as np

here=Path(__file__).resolve().parent
if (here.parent/'joint').is_dir():
    sys.path.insert(0,str(here.parent/'joint'))
import joint as J
from paired import S,prepare,paired,bounds,rational
from bands import refined
from joint import box_sum,envelope,local,sq_up,witness,out

# From locked S17 reference.py, terminating with an affine minorant rather
# than a scalar minimum. No full-population plane or optimiser is reused.
def planes(cl,L):
    # Separate paired class change r. y in [a,b], q=Qw in [s,t].
    # y q <= a q + t [b-a+(V-bC)w/L] and
    # y q <= b q + s [a-b+(V-aC)w/L], including q=0.
    P,Q,V,B,C,k=cl
    n=len(P);A,E=L.numerator,L.denominator
    a,b=bounds(V,C,A,E)
    lo,hi=[F((A-E)*sum(min(0,sign*q) for q in Q)*sign,E*k) for sign in (1,-1)]
    assert lo<=0<=hi
    rr=[bounds([S*x-y*q for x,q in zip(P,Q)],B,A,E,1) for y in (a,b)]
    u,v=min(t[0] for t in rr),max(t[1] for t in rr)
    yield [u]+[0]*n
    # Floor intercept and coefficients to 1/S. Inputs remain Python integers.
    for y,z,q in [(a,b,hi),(b,a,lo)]:
        m,h=q.numerator,q.denominator
        for f,d in [(u,L),(v,F(1))]:
            c=f-q*(z-y)/d
            scale=h*A
            row=[c//1]
            for p,j,i,l,w in zip(P,Q,V,B,C):
                x=scale*(S*p-y*j-f*l)-m*E*(S*i-z*w)
                row.append((x*d.denominator)//(scale*k*d.numerator))
            yield row

def mixture(info,L,steps=96):
    # Feasible dual weights only. Floating calculations select a candidate.
    D,_,classes=info
    arrays=[list(planes(cl,L)) for cl in classes]
    mat=np.array(arrays,float)/S
    cnt,nb,p=mat.shape
    alpha=np.full((cnt,nb),1./nb)
    best=-np.inf
    for j in range(steps):
        a=alpha.ravel() @ mat.reshape(-1,p)
        w=np.where(a<0,float(L),1.);w[0]=1.
        vals=mat@w
        score=float((alpha*vals).sum())
        if score>best:
            choice,best=alpha.copy(),score
        z=vals-vals.mean(axis=1,keepdims=True)
        z/=np.maximum(np.abs(z).max(axis=1,keepdims=True),1.e-10)
        alpha*=np.exp(z*(2./np.sqrt(j+1)))
        alpha/=alpha.sum(axis=1,keepdims=True)
    # Recompute the chosen affine minimum exactly. No dual optimality assumption.
    H=1<<32
    total=[0]*p
    for weights,arr in zip(choice,arrays):
        z=[int(x*H) for x in weights]
        z[z.index(max(z))]+=H-sum(z)
        assert min(z)>=0 and sum(z)==H
        for m,t in zip(z,arr):
            if m:total=[v+m*j for v,j in zip(total,t)]
    return D+F(total[0],H*S),[x//H for x in total[1:]]

def replay(rows,c,budget=8):
    if not __debug__: raise RuntimeError('require assertions')
    c=rational(c)
    if c<0 or type(budget)!=int or budget<0:raise ValueError('inputs')
    n=len(rows)
    t=time.process_time()
    info=prepare(rows)
    scale=F(100,len(info[2]))
    root,ext={},{}
    classic=paired(info,2,c,root)
    _,base=refined(info,c,details=ext)
    plane=ext['intercept'],ext['line']
    root['left']=[max(x,y) for x,y in zip(root['left'],ext['left'])]
    root['right']=[min(x,y) for x,y in zip(root['right'],ext['right'])]
    assert all(a<=b for a,b in zip(root['left'],root['right']))
    a=time.process_time()
    more=mixture(info,F(2))
    mix_cpu=time.process_time()-a
    coeff=(c,F('1.96'),F(0))
    initial=tuple((base[1]-b*base[2])/scale for b in coeff)
    heap=[]
    incumbent=None
    paths=[]
    timing=[0.,0.]
    def node(l,h,d,depth,prior,inherited):
        nonlocal incumbent
        if depth:
            left,right,other,raw=local(info,l,h,d,root)
            candidates=[plane,other]
        else:
            left,right=root['left'],root['right']
            raw=base[1]/scale
            candidates=[plane]
        m=[max(-x,y) for x,y in zip(left,right)]
        def lower(p):return p[0]+F(box_sum(p[1],l,h)[0],S*d)
        raw=max([raw,base[1]/scale]+[lower(p) for p in candidates])
        s=F(sq_up(sum((v*x)**2 for v,x in zip(m,h))),d*S)
        sep=max(inherited[0],raw-c*s)
        sep5=max(inherited[1],sep,lower(more)-c*s)
        tick=time.process_time()
        both=max([prior[0],sep]+[envelope(p,m,l,h,d,c) for p in candidates])
        timing[0]+=time.process_time()-tick
        tick=time.process_time()
        both5=max(inherited[2],sep5,both,envelope(more,m,l,h,d,c))
        timing[1]+=time.process_time()-tick
        # Original fixed-normal and raw tie breakers are part of the heap key.
        original=(both,)+tuple(max([old,raw-z*s]+[envelope(p,m,l,h,d,z) for p in candidates])
                          for old,z in zip(prior[1:],coeff[1:]))
        if not depth:
            vertex=[y if v<0 else x for v,x,y in zip(plane[1],l,h)]
            v,b=witness(rows,vertex)
            incumbent=v-c*b
        v,b=witness(rows,[x+y for x,y in zip(l,h)])
        incumbent=min(incumbent,v-c*b)
        assert sep<=both<=both5<=v-c*b and sep<=sep5<=both5
        split=max(range(n),key=lambda i:(h[i]-l[i])*(1 if depth%4==3 else 1+m[i]))
        heappush(heap,(original,depth,d,l,h,split,(sep,sep5,both5)))
    node([1]*n,[2]*n,1,0,initial,(initial[0],)*3)
    for step in range(budget+1):
        joint=min(x[0][0] for x in heap)
        sep,sep5,joint5=(min(x[-1][j] for x in heap) for j in range(3))
        assert initial[0]<=sep<=joint<=joint5<=incumbent and sep<=sep5<=joint5
        result=[out(scale*x,-1) for x in (sep,joint,sep5,joint5)]+[out(scale*incumbent,1)]
        if step:
            assert all(a<=b for a,b in zip(paths[-1][:4],result[:4])) and paths[-1][4]>=result[4]
        paths.append(result)
        if step==budget or joint==incumbent:break
        pri,depth,d,l,h,i,otherpri=heappop(heap)
        x,y=[2*v for v in l],[2*v for v in h]
        left=y.copy();right=x.copy()
        left[i]=right[i]=l[i]+h[i]
        node(x,left,2*d,depth+1,pri,otherpri)
        node(right,y,2*d,depth+1,pri,otherpri)
    return dict(base=out(base[0],-1),root=paths[0],end=paths[-1],seconds=time.process_time()-t,
                mix=mix_cpu,tangent=timing[0],extra=timing[1],splits=len(paths)-1)

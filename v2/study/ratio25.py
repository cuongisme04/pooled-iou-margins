"""A checked lower bound for the pooled lead at cap two.
All HiGHS outputs are suggestions only. No objective, feasibility or
optimality status is trusted. The branch partition and replay are rational.
"""
from fractions import Fraction as F
from time import perf_counter as clock
from math import ceil
import heapq
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix

def maximum(y,d):
    p,q=sum(y),sum(d)
    for _ in range(len(y)+2):
        a,b=sum(y),sum(d)
        for i,j in zip(y,d):
            if i*q>j*p:
                a+=i
                b+=j
        if a*q==b*p:
            assert sum((2*r if r>0 else r)for r in (i*q-j*p for i,j in zip(y,d)))==0
            return F(p,q)
        assert a*q>b*p
        p,q=a,b
    raise ArithmeticError('No exact ratio extremum')

def prepare(t,u):
    t,u=map(np.asarray,(t,u))
    if not (t.ndim==3 and t.shape==u.shape and min(t.shape)>0 and t.shape[1]==2
            and all(x.dtype.kind in 'iu' for x in (t,u)) and (t>=0).all() and (t<=u).all()):
        raise ValueError('Expect paired integer intersections and unions')
    terms=[]
    for arm,sgn in enumerate((-1,1)):
        for top,bot in zip(t[:,arm].T,u[:,arm].T):
            idx=np.flatnonzero(bot)
            if idx.size==0:raise ValueError('Absent denominator')
            d=bot[idx].tolist()
            y=[sgn*i for i in top[idx].tolist()]
            a,b=-maximum([-i for i in y],d),maximum(y,d)
            assert a<=F(sum(y),sum(d))<=b
            terms.append((idx.tolist(),y,d,sum(d),a,b,np.array(y,float),np.array(d,float)))
    return terms

def verify(n,terms,bounds,duals):
    """Any convex blends and nonnegative branch multipliers are sufficient."""
    if len(terms)!=len(bounds) or len(bounds)!=len(duals) or len(terms)%2:raise ValueError('Dimension')
    grid=1<<120
    coef=[0]*n
    intercept=0
    for (idx,y,d,D,A,B,_,_),(a,b),(alpha,l,h) in zip(terms,bounds,duals):
        if not all(type(x) is F for x in (a,b,alpha,l,h)) or not (
                A<=a<=b<=B and 0<=alpha<=1 and min(l,h)>=0):
            raise ValueError('Invalid range or multiplier')
        # Add l*(y-a*d)/D + h*(b*d-y)/D. Each addition is nonnegative on this node.
        intercept+=ceil(grid*(alpha*a+(1-alpha)*b))
        c=(alpha+l)/D
        v=((1-alpha)/2-h)/D
        g,e=c+v,-a*c-b*v
        k=grid*g.numerator*e.denominator
        s=grid*e.numerator*g.denominator
        z=g.denominator*e.denominator
        for i,p,q in zip(idx,y,d):
            coef[i]-=(-k*p-s*q)//z
    return F(-200*(intercept+sum(x+max(0,x) for x in coef)),grid*len(terms))

def node(n,terms,box,end):
    num=len(terms)
    scale=1.e5
    cols,vals,off,rhs,branches=[],[],[0],[],[]
    for j,((idx,y,d,D,A,B,Y,V),(a,b)) in enumerate(zip(terms,box)):
        for r,k in ((a,1),(b,2)):
            cols.extend(idx)
            vals.extend(((float(r)*V-Y)*(scale/(D*k))).tolist())
            cols.append(n+j)
            vals.append(1.)
            rhs.append(scale*float(r))
            off.append(len(vals))
        if a>A:branches.append((j,1,a,1))
        if b<B:branches.append((j,2,b,-1))
    for j,pos,r,sgn in branches:
        idx,y,d,D,A,B,Y,V=terms[j]
        cols.extend(idx)
        vals.extend(((float(r)*V-Y)*(sgn*scale/D)).tolist())
        rhs.append(0.)
        off.append(len(vals))
    matrix=csr_matrix((vals,cols,off),shape=(len(rhs),n+num))
    left=end-clock()
    if left<=0:return None,'deadline'
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
        r=linprog(np.r_[np.zeros(n),-np.ones(num)],A_ub=matrix,b_ub=rhs,
                  bounds=[(1.,2.)]*n+[(None,None)]*num,method='highs-ds',
                  options={'time_limit':left,'threads':1})
    if not r.success:return None,'solver_'+str(r.status)
    mu=-r.ineqlin.marginals
    if not np.isfinite(mu).all() or not np.isfinite(r.x).all():return None,'invalid'
    mix=[[F(max(0.,min(1.,float(mu[2*j])))),F(0),F(0)] for j in range(num)]
    for i,(j,k,_,_) in enumerate(branches):
        mix[j][k]=F(max(0.,float(mu[2*num+i])))
    val=verify(n,terms,box,mix)
    gaps=[]
    w=np.clip(r.x[:n],1.,2.)
    for j,((idx,_,_,_,_,_,y,d),(a,b)) in enumerate(zip(terms,box)):
        if b>a:
            z=w[idx]
            gaps.append((r.x[n+j]/scale-(y@z)/(d@z),-j))
    split=-max(gaps)[1] if gaps else None
    return (val,split,mix),'complete'

def solve(t,u,end,limit=128,log=None):
    """Return the root, best in-time bound, and completed-split count.
    The log keeps exact inputs to a second proof reader, including late roots.
    """
    start=clock()
    terms=prepare(t,u)
    n=len(t)
    initial=tuple((a,b) for _,_,_,_,a,b,_,_ in terms)
    def work(box,ident):
        obj,code=node(n,terms,box,end)
        if obj and log is not None:
            v,j,mix=obj
            log.append([ident,j,str(v),[[str(x) for x in row] for row in mix]])
        return obj,code
    root,code=work(initial,1)
    spent=clock()
    ans=dict(root=None,root_s=spent-start,splits=0,best=None,stop=code,elapsed=spent-start)
    if not root:return ans
    val,j,_=root
    ans['root']=val
    if spent>end:
        ans['stop']='late_root'
        return ans
    heap=[(val,1,j,initial)]
    ans['best']=val
    while ans['splits']<limit:
        if clock()>=end:
            ans['stop']='deadline'
            break
        old,key,j,box=heap[0]
        if j is None:
            ans['stop']='constant'
            break
        a,b=box[j]
        mid=(a+b)/2
        kids=[]
        for h,piece in enumerate(((a,mid),(mid,b))):
            child=box[:j]+(piece,)+box[j+1:]
            ind=key*2+h
            hit,code=work(child,ind)
            if not hit or clock()>end:
                ans['stop']=code if not hit else 'late_child'
                break
            lower,split,_=hit
            kids.append((max(old,lower),ind,split,child))
        if len(kids)<2:break
        heapq.heappop(heap)
        for item in kids:heapq.heappush(heap,item)
        proof=heap[0][0]
        assert old<=proof
        if clock()>end:
            ans['stop']='late_child'
            break
        ans['best']=proof
        ans['splits']+=1
    else:ans['stop']='split_limit'
    ans['elapsed']=clock()-start
    return ans

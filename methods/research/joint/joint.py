"""Honour Thesis. Integer enclosures for a common weight vector. No empirical inputs.
Internal gradients/planes use 1/S units of a SUM of class ratios, not points.
Box coordinates are integers in units 1/d. A witness is scale invariant.
"""
from fractions import Fraction as F
from math import isqrt, inf, nextafter
from heapq import heappush, heappop
from paired import prepare, paired, S, upper, rational, Integral
from bands import refined

def out(x,sign):
    y=float(x)
    return nextafter(y,sign*inf) if (F(y)-x)*sign<0 else y

def sq_up(q):
    a=isqrt(q)
    return a+int(a*a<q)

def witness(rows,w):
    # Exact score and a lower norm, even after cancellations.
    n=len(rows)
    g=[0]*n
    total=F(0)
    K=len(rows[0][0])
    if any(not isinstance(x,Integral) for x in w):raise ValueError('use integer-scaled witnesses')
    w=[int(x) for x in w]
    if len(w)!=n or min(w)<=0: raise ValueError('witness')
    for j in range(K):
        for h,sign in ((0,1),(2,-1)):
            a=[x*int(r[h][j]) for x,r in zip(w,rows)]
            b=[x*int(r[h+1][j]) for x,r in zip(w,rows)]
            t,u=sum(a),sum(b)
            total+=sign*F(t,u)
            den=u*u
            for i,(p,q) in enumerate(zip(a,b)):
                g[i]+=sign*S*(p*u-q*t)//den
    # Each of the 2K signed contributions rounded down independently.
    ss=sum(max(0,v,-v-2*K)**2 for v in g)
    return total,F(isqrt(ss),S)

def box_sum(x,l,h):
    a=b=0
    for v,i,j in zip(x,l,h):
        if v>=0:a+=v*i;b+=v*j
        else:a+=v*j;b+=v*i
    return a,b

def local(info,l,h,d,orig):
    """Enclose paired gradients, and a common affine minorant, on a subbox.
    Simple interval ranges shrink with box diameter. Intersect gradient with
    the independently certified root range. Outward integer divisions only.
    """
    D,_,classes=info
    n=len(l)
    left,right,line=[0]*n,[0]*n,[0]*n
    intercept=raw=D
    for P,Q,V,B,C,k in classes:
        bl,bh=box_sum(B,l,h)
        cl,ch=box_sum(C,l,h)
        pl,ph=box_sum(P,l,h)
        ql,qh=box_sum(Q,l,h)
        vl,vh=box_sum(V,l,h)
        def div(x,y,a,b):
            return x//(a if x<0 else b),upper(y,b if y<0 else a)
        Y=div(S*vl,S*vh,cl,ch)
        H=div(S*ql,S*qh,cl,ch)
        products=[q*y for q in (ql,qh) for y in Y]
        t,r=div(S*pl-max(products),S*ph-min(products),bl,bh)
        raw+=F(t,S)
        intercept+=F(t,S)-F((Y[1]-Y[0])*max(-ql,qh),2*bh*S)
        for i,(p,q,v,u,w) in enumerate(zip(P,Q,V,B,C)):
            line[i]+=d*(2*S*p-sum(Y)*q-2*t*u)//(2*bh)
            vals=[S*S*p-S*y*q-z*(S*v-y*w) for y in Y for z in H]
            lo,hi=div(d*(min(vals)-S*r*u),d*(max(vals)-S*t*u),bl*S,bh*S)
            left[i]+=lo
            right[i]+=hi
    left=[max(x,y) for x,y in zip(left,orig['left'])]
    right=[min(x,y) for x,y in zip(right,orig['right'])]
    assert all(a<=b for a,b in zip(left,right))
    return left,right,(intercept,line),raw

def envelope(plane,m,l,h,d,c):
    """Lower bound on affine minus c times sqrt(secant sum).
    Evaluate a tangent first at max V, then one near its optimal scale.
    Each candidate is valid independently of how the scale is chosen.
    """
    intercept,line=plane
    m2=[x*x for x in m]
    hi2=sum(a*y*y for a,y in zip(m2,h))
    raw=intercept+F(box_sum(line,l,h)[0],d*S)
    if not hi2 or not c:return raw
    a,b=c.numerator,c.denominator
    q=[(x+y)*v*a for v,x,y in zip(m2,l,h)]
    edge=a*sum(x*y*v for v,x,y in zip(m2,l,h))
    def at(t):
        linear=sum(min((2*b*t*p-j)*x,(2*b*t*p-j)*y)
                   for x,y,p,j in zip(l,h,line,q))
        return intercept+F(linear+edge-a*t*t,2*b*t*d*S)
    # The active endpoint switches at t=q_i/(2*b*line_i).
    # Bisection locates the maximum of the minimum of tangents.
    top=sq_up(hi2)
    ans=at(top)
    lo,hi=1,top
    for _ in range(10):
        t=(lo+hi)//2
        v=sum(r*(y if 2*b*t*p<j else x)**2 for r,x,y,p,j in zip(m2,l,h,line,q))
        if v>t*t:lo=t
        else:hi=t
    return max(ans,at(hi))

def run(rows,shift,c,budget,normal=F('1.96'),trace=False):
    if not __debug__:raise RuntimeError('require assertions')
    L,c,normal=map(rational,(shift,c,normal))
    if c<0 or normal<0 or L<1 or type(budget)!=int or budget<0:raise ValueError('inputs')
    info=prepare(rows)
    n=len(rows)
    scale=F(100,len(info[2]))
    root={}
    classic=paired(info,L,c,root)
    planes=[]
    if L==2:
        ext={}
        _,base=refined(info,c,details=ext)
        planes.append((ext['intercept'],ext['line']))
        root['left']=[max(x,y) for x,y in zip(root['left'],ext['left'])]
        root['right']=[min(x,y) for x,y in zip(root['right'],ext['right'])]
    else:base=classic
    # Initialise lower bounds for the fixed, normal, and raw objectives.
    coeff=(c,normal,F(0))
    initial=tuple((base[1]-b*base[2])/scale for b in coeff)
    heap=[]
    incumbent=None
    path=[]
    def node(l,h,d,depth,prior):
        nonlocal incumbent
        if depth or L!=2:
            left,right,other,raw=local(info,l,h,d,root)
            candidates=planes+[other]
        else:
            left,right=root['left'],root['right']
            raw=base[1]/scale
            candidates=planes
        m=[max(-x,y) for x,y in zip(left,right)]
        raw=max([raw,base[1]/scale]+[p+F(box_sum(a,l,h)[0],S*d) for p,a in candidates])
        upper_s=F(sq_up(sum((v*x)**2 for v,x in zip(m,h))),d*S)
        bounds=tuple(max([old,raw-z*upper_s]+[envelope(p,m,l,h,d,z) for p in candidates])
                     for old,z in zip(prior,coeff))
        w=[x+y for x,y in zip(l,h)]
        if depth==0:
            # A second feasible vertex based on the lead plane.
            vertex=[y if t<0 else x for t,x,y in zip(candidates[0][1],l,h)]
            v,s=witness(rows,vertex)
            incumbent=v-c*s
        v,s=witness(rows,w)
        incumbent=min(incumbent,v-c*s)
        assert bounds[0]<=v-c*s and bounds[1]<=v-normal*s and bounds[2]<=v
        use_width=depth%4==3
        split=max(range(n),key=lambda i: (h[i]-l[i])*(1 if use_width else 1+m[i]))
        heappush(heap,(bounds,depth,d,l,h,split))
    node([L.denominator]*n,[L.numerator]*n,L.denominator,0,initial)
    for step in range(budget+1):
        b=tuple(min(item[0][j] for item in heap) for j in range(3))
        assert b[0]<=incumbent and b[0]>=initial[0]
        if trace:path.append(tuple(scale*x for x in (*b,incumbent)))
        if step==budget or L==1 or b[0]==incumbent:break
        pri,depth,d,l,h,i=heappop(heap)
        x,y=[2*v for v in l],[2*v for v in h]
        left=y.copy();right=x.copy()
        left[i]=right[i]=l[i]+h[i]
        node(x,left,2*d,depth+1,pri)
        node(right,y,2*d,depth+1,pri)
    # A lower bound for larger c also bounds F_normal. Reuse it if
    # different tangent locations incurred extra numerical relaxation.
    if c>=normal:
        b=(b[0],max(b[:2]),max(b))
    result=dict(classic=out(classic[0],-1),baseline=out(base[0],-1),
            low=out(scale*b[0],-1),high=out(scale*incumbent,1),
            fixed_normal=out(scale*b[1],-1),raw=out(scale*b[2],-1))
    return (result,path) if trace else result

def solve(A0,B0,A1,B1,shift,c,budget):
    if len({len(x) for x in (A0,B0,A1,B1)})!=1 or not len(A0):raise ValueError('shape')
    return run(list(zip(A0,B0,A1,B1)),shift,c,budget)

"""Honour Thesis | Refine the paired inequality at Lambda=2 by conditioning on class union mass."""
from fractions import Fraction as F
from math import isqrt
from paired import S,bounds,paired,upper,rational

def curve(X,B,k,m):
    # Maximum of x.X/k given 0<=x<=1 and x.B/k <= j/m, j=0..m.
    assert sum(B)==k and sum(X)==0 and min(B)>=0
    free=sum(x for x,b in zip(X,B) if b==0 and x>0)
    order=sorted(((F(x,b),b,x) for x,b in zip(X,B) if b>0 and x>0),reverse=True)
    idx=used=0
    out=[]
    for j in range(m+1):
        while idx<len(order) and m*(used+order[idx][1])<=k*j:
            _,w,y=order[idx]
            used+=w
            free+=y
            idx+=1
        value=F(free,k)
        if idx<len(order):
            value+=order[idx][0]*F(k*j-m*used,m*k)
        out.append(value)
    return out

def changes(X,B,k,m):
    hi=curve(X,B,k,m)
    lo=curve([-x for x in X],B,k,m)
    return [(-min(lo[j+1],hi[m-j]),min(hi[j+1],lo[m-j])) for j in range(m)]

def divide(interval,l,h,limits):
    assert 0<l<=h
    vals=[x/d for x in interval for d in (l,h)]
    lo,hi=max(limits[0],min(vals)),min(limits[1],max(vals))
    assert lo<=hi
    return lo,hi

def outwards(interval):
    a,b=interval
    return (a*S)//1,-((-b*S)//1)

def refined(info,c,m=8,details=None):
    """Return the previous result and its refinement as exact rational triples."""
    c=rational(c)
    if type(m)!=int or m<1:raise ValueError("invalid band count")
    classic=paired(info,2,c)
    D,_,classes=info
    n=len(classes[0][0])
    left=[0]*n
    right=[0]*n
    line=[0]*n
    intercept=F(0)
    raw=F(0)
    for P,Q,V,B,C,k in classes:
        # P,Q,V,B,C in units of 1/k.
        ys,hs=[bounds(x,C,2,1) for x in [V,Q]]
        y0,y1=[F(z,S) for z in ys]
        Y=y0,y1
        H=tuple(F(z,S) for z in hs)
        rr=[bounds([S*p-y*q for p,q in zip(P,Q)],B,2,1,1) for y in ys]
        R=F(min(t[0] for t in rr),S),F(max(t[1] for t in rr),S)
        # Conditional ranges. The band variable is B.w=1+B.(w-1).
        E,Fq,J=[changes(x,B,k,m) for x in (P,Q,V)]
        ranges=[]
        for j in range(m):
            l,h=1+F(j,m),1+F(j+1,m)
            cl,ch=max(1,l-Fq[j][1]),min(2,h-Fq[j][0])
            Yj=divide(J[j],cl,ch,Y)
            Hj=divide(Fq[j],cl,ch,H)
            prod=[y*q for y in Yj for q in Fq[j]]
            Rj=divide((E[j][0]-max(prod),E[j][1]-min(prod)),l,h,R)
            ranges.append((m+j,m+j+1,outwards(Yj),outwards(Hj),outwards(Rj)))
        # A single common affine minorant of the raw change, rounded down.
        t=min(a[4][0] for a in ranges)
        raw+=F(t,S)
        intercept+=F(t,S)-F((ys[1]-ys[0])*sum(map(abs,Q)),8*k*S)
        for i,(p,q,v,u,w) in enumerate(zip(P,Q,V,B,C)):
            line[i]+=(2*S*p-sum(ys)*q-2*t*u)//(4*k)
            lower=higher=None
            ss=S*S*p
            for l,h,sy,sh,sr in ranges:
                # Bilinear extrema lie at corners, as in paired().
                vals=[ss-S*y*q-a*(S*v-y*w) for y in sy for a in sh]
                lo=m*(min(vals)-S*sr[1]*u)
                hi=m*(max(vals)-S*sr[0]*u)
                down=lo//((l if lo<0 else h)*k*S)
                up=upper(hi,(h if hi<0 else l)*k*S)
                lower=down if lower is None else min(lower,down)
                higher=up if higher is None else max(higher,up)
            left[i]+=lower
            right[i]+=higher
    shared=intercept+F(sum(min(x,2*x) for x in line),S)
    scale=F(100,len(classes))
    lead=max(classic[1],scale*(D+max(raw,shared)))
    ss=sum(max(abs(x),abs(y))**2 for x,y in zip(left,right))
    h=isqrt(ss)
    spread=min(classic[2],2*scale*F(h+int(h*h<ss),S))
    sharper=lead-c*spread,lead,spread
    assert sharper[0]>=classic[0]
    if details is not None: details.update(left=left,right=right,intercept=D+intercept,line=line)
    return classic,sharper

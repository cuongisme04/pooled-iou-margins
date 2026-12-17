import time
import quadratic as Q
from pools import lead,sha,F,np
H=Q.H=25<<40
S=Q.S
J=1<<20
def profile(T,U,L,w,out):
    tic=time.perf_counter()
    n,_,k=T.shape
    assert H%L.denominator==0
    anchor=[int(v)*(H//L.denominator) for v in w]
    f,c,rows,bend,eps=Q.terms(T,U,anchor,L,True,False)
    assert bend==(F(1),F(1)) and f*F(100,k)==lead(T,U,w)
    limit=L.numerator*(H//L.denominator)
    low=np.array([H-a for a in anchor],float)/H;upper=np.array([limit-a for a in anchor],float)/H
    t,d,y=Q.select(np.array(c,float)/S,rows,low,upper,180)
    W=[Q.square(x,b,s,r) for (x,b,s),r in zip(rows,t)]
    eps+=sum(F(n*(2*sum(map(abs,row))+n),S*S)*(L-1)**2 for row in W)
    D=[max(1,int(np.ceil(float(x)*S))) for x in d]
    retry=0
    if not Q.certified_diagonal(W,D):
        retry=1;D=[x+x//10+1 for x in D]
        if not Q.certified_diagonal(W,D):
            return dict(failed=True,elapsed=time.perf_counter()-tic,L=str(L))
    v=[round(float(a)*H)for a in y]
    r=[Q.dot(row,v) for row in W]
    intercept=Q.dot(r,r);slope=[]
    for i,col in enumerate(zip(*W)):
        a=c[i]*S*H-2*Q.dot(r,col)
        z=H-anchor[i]
        intercept+=a*z-S*D[i]*(z-v[i])**2
        slope.append(a-2*S*D[i]*(z-v[i]))
    base=f-eps+F(intercept,(S*H)**2)
    def margin(h):
        return F(100,k)*(base-F(h*sum(max(0,S*b*h-a) for a,b in zip(slope,D)),(S*H)**2))
    bound=margin(limit-H)
    elapsed=time.perf_counter()-tic
    assert bound<=lead(T,U,w)
    lo=0;hi=((L-1)*J).__floor__()+1
    if bound>0:radius=L
    elif base<=0:radius=F(1)
    else:
        while hi>lo+1:
            mid=(hi+lo)//2
            if margin(mid*(H//J))>0:lo=mid
            else:hi=mid
        radius=1+F(lo,J)
    mark=margin(int((radius-1)*H))
    assert mark>0 or radius==1
    total=time.perf_counter()-tic
    with out.open('xb')as a:
        np.savez_compressed(a,anchor=w,scale=t,diagonal=np.array(list(map(str,D))),tangent=np.array(list(map(str,v))),
                lower=str(bound),radius=str(radius),mark=str(mark))
    return dict(L=str(L),lower=float(bound),upper=float(lead(T,U,w)),radius=str(radius),mark=float(mark),retry=retry,
                cert=sha(out),elapsed=elapsed,all_time=total,eps=float(eps)*100/k)

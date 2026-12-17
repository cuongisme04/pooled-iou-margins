"""Two sufficient integer checks of the original Schur condition.
The first proposes a rounded factor. A floating point value never certifies it.
The second uses integer Schur complements rounded conservatively.
"""
import numpy as np
S=10**18
R=10**36
B=R*S

def inputs(W,D):
    assert __debug__ and len(D)>0 and len(W)>0
    assert all(type(e)==int and e>0 for e in D)
    assert all(len(row)==len(D) and all(type(v)==int for v in row) for row in W)

def by_column(W,D):
    # Sum exact weighted outer products, skipping only zero entries.
    inputs(W,D)
    n=len(W)
    a=[[B if i==j else 0 for j in range(i+1)] for i in range(n)]
    for v,d in zip(zip(*W),D):
        q=(R+d-1)//d
        active=[]
        for i,z in enumerate(v):
            if z:
                t=q*z
                active.append((i,z))
                row=a[i]
                for j,x in active:row[j]-=t*x
    return a

def by_row(W,D):
    # Independently compute lower-triangle dot products over row supports.
    inputs(W,D)
    x=np.asarray(W,dtype=object)
    q=np.array([-(-R//e)for e in D],dtype=object)
    a=[]
    for i in range(len(W)):
        loc=np.flatnonzero(x[i])
        v=(-(x[:i+1,loc]@(q[loc]*x[i,loc]))).tolist()
        v[i]+=S*R
        a.append(v)
    return a

def residual(a):
    # Verify B0 * scale^2 = B * L_int L_int' + E where E is strictly
    # diagonally dominant with positive diagonal. B0 has lower triangle a.
    n=len(a);scale=1<<54
    x=np.array([[a[max(i,j)][min(i,j)]/B for j in range(n)] for i in range(n)])
    for delta in (1e-9,1e-11,1e-13):
        try:l=np.linalg.cholesky(x-delta*np.eye(n))
        except np.linalg.LinAlgError:continue
        if not np.isfinite(l).all():continue
        y=np.array([[round(float(z)*scale)for z in row]for row in l],dtype=object)
        margin=[0]*n
        for i,row in enumerate(a):
            r=(y[:i+1,:i+1]@y[i,:i+1]).tolist()
            for j,z in enumerate(row):
                gap=z*scale*scale-B*r[j]
                if i==j:margin[i]+=gap
                else:
                    margin[i]-=abs(gap)
                    margin[j]-=abs(gap)
        if min(margin)>0:return True
    return False

def eliminate(a):
    # If the pivot is positive, floor every entry of its exact Schur
    # complement, subtract its remaining dimension on the diagonal and
    # iterate. The exact complement minus this matrix is positive definite
    # by strict diagonal dominance. Success suffices, failure is inconclusive.
    n=len(a);a=[row[:]for row in a]
    for k in range(n):
        p=a[k][k]
        if p<=0:return False
        vec=[a[i][k]for i in range(k+1,n)]
        for i in range(k+1,n):
            row=a[i];mult=-row[k]
            if mult:
                for j in range(k+1,i+1):row[j]+=mult*vec[j-k-1]//p
            row[i]-=n-k-1
    return True

def diagonal(W,D):
    return residual(by_column(W,D))

def certify(W,D):
    assert eliminate(by_row(W,D)), 'No independent integer PD check'

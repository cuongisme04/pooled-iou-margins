"""Raw empirical target brackets, independent of the calibrated sample replay."""
from pathlib import Path
from fractions import Fraction as F
from itertools import permutations
import csv, hashlib, json, multiprocessing as mp, os, sys,time
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]/'joint'),str(here.parent/'stats')]
from paired import prepare,bounds,S,paired
from bands import refined
from joint import out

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
    A,E=L.numerator,L.denominator
    s=total[0]*E+sum(min(A*x,E*x) for x in total[1:])
    return F(100,len(classes))*(D+F(s,H*S*E)),[A if x<0 else E for x in total[1:]]

def exact(T,U,w):
    # Directly pool integer counts using the integer witness. No floating aggregates.
    K=T.shape[-1];N=len(T)
    assert len(w)==N and min(w)>0
    def term(x,j):
        return sum(int(v)*int(u) for v,u in zip(x,w))
    return F(100,K)*sum(sign*F(term(T[:,h,j],j),term(U[:,h,j],j))
                    for h,sign in [(0,1),(1,-1)] for j in range(K))

def reference(task):
    k,i,j=task
    start=time.process_time()
    T,U=[x[[i,j]].transpose(1,0,2) for x in inputs]
    L=F(factors[k])
    rows=[(p[0],q[0],p[1],q[1]) for p,q in zip(T,U)]
    info=prepare(rows)
    low,vertex=mixture(info,L)
    standard=(refined(info,F(0))[1] if L==2 else paired(info,L,0))[1]
    v,w=S23.W.solve_box(T.astype(float),U.astype(float),float(L),np.random.default_rng([20261213,165,k,i,j]))
    assert np.isfinite(v) and w.min()>=1 and w.max()<=float(L)
    dyadic=[round(float(x)*(1<<40)) for x in w]
    assert min(dyadic)>=1<<40 and max(dyadic)<=L*(1<<40)
    value=exact(T,U,dyadic)
    assert abs(float(value)-v)<1.e-7
    assert min(vertex)>=L.denominator and max(vertex)<=L.numerator
    hi,chosen=min((value,dyadic),(exact(T,U,vertex),vertex))
    assert max(low,standard)<=hi
    ident=f'witness/{k}_{i}_{j}.npy'
    if Path(ident).exists():
        assert np.array_equal(np.load(ident,allow_pickle=False),chosen)
    else:
        partial=ident+'.'+str(os.getpid())+'.part'
        with open(partial,'xb') as f:np.save(f,np.asarray(chosen,np.int64))
        os.link(partial,ident)
        Path(partial).unlink()
    return [float(L),i,j,out(max(low,standard),-1),out(hi,1),out(low,-1),out(standard,-1),
            str(hi),hashlib.sha256(Path(ident).read_bytes()).hexdigest(),time.process_time()-start]

if __name__=='__main__':
    import external as E
    if not __debug__ or not os.environ.get('PBS_JOBID'):raise RuntimeError('PBS and assertions required')
    os.chdir(here.parent/'stats')
    meta=E.verify(os.environ['LOCK'])
    digest=E.load_data(meta)
    E.C.dependencies(False)
    S23=E.C.CACHE['S']; inputs=E.C.CACHE['T'],E.C.CACHE['U']
    factors=E.C.FACTORS
    os.chdir(here)
    record=Path('bound_inputs.json')
    state={'count_sha256':digest,'lock':os.environ['LOCK'],'code':E.C.sha('raw.sha256')}
    if record.exists():
        assert json.loads(record.read_text())==state
    else:
        assert not Path('references.csv').exists() and not Path('witness').exists()
        with record.open('x') as f:json.dump(state,f)
    Path('witness').mkdir(exist_ok=True)
    fname=Path('references.csv')
    cols=['shift','i','j','lo','hi','mixture','prior','exact','wsha','seconds']
    previous=list(csv.DictReader(fname.open())) if fname.exists() else []
    done={(factors.index(float(r['shift'])),int(r['i']),int(r['j'])) for r in previous}
    assert len(previous)==len(done)
    todo=[(k,i,j) for k in range(3) for i,j in permutations(range(10),2) if (k,i,j) not in done]
    print('COUNT_SHA',digest,'remaining',len(todo),flush=True)
    with mp.get_context('fork').Pool(int(os.environ['PBS_NCPUS'])) as pool, fname.open('a') as f:
        writer=csv.writer(f)
        if f.tell()==0:writer.writerow(cols)
        for row in pool.imap_unordered(reference,todo,chunksize=1):
            writer.writerow(row);f.flush()
    assert len(list(csv.DictReader(fname.open())))==270

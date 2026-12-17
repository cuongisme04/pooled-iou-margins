"""Portable two-stage certificate. No network, original benchmark or cluster required.
Input .npz with T,U integer arrays (unit,2,class). Orient the leader first.
Run in this directory with Python 3.11 and NumPy, python3 -IB audit.py demo OUT.
Use a fresh directory for OUT. Never post restricted proofs publicly.
"""
from pathlib import Path as P
import sys,json
sys.path.insert(0,str(P(__file__).resolve().parent))
import numpy as np
from fractions import Fraction as F
from pools import Minimise,lead,sha
from profile15 import profile
from verify import components,score
from proof15 import decode
from centre import verify_centre
from direct15 import bracket

def demo():
    # Two binary segmentation images. Each contains sixty pixels of each class.
    result=[]
    for values in [[(30,30),(30,30)],[(60,0),(0,60)]]:
        t=np.asarray(list(zip(values,[(17,17),(36,36)])),dtype=np.int64)
        u=120-t[:,:,::-1]
        result.append((t,u.copy()))
    return result

def analyse(t,u,dest):
    assert __debug__ and t.dtype.kind in 'iu' and u.dtype.kind in 'iu'
    assert t.shape==u.shape and t.ndim==3 and t.shape[1]==2
    C=components(t.tolist(),u.tolist());n=len(t)
    assert all(sum(b)*2**21<2**63 for entry in C for a,b in entry)
    t,u=t.astype('int64'),u.astype('int64')
    d=score(C,[1]*n)
    if d<=0:raise ValueError('Put the strict unweighted leader first')
    dest.mkdir(exist_ok=False,parents=True)
    def one(w,A,name):
        path=dest/(name+'.npz')
        r=profile(t,u,A,w,path)
        if r.get('failed'):return {'factor':str(A),'failure':'no diagonal certificate','upper':str(score(C,w.tolist()))}
        l,m,h=decode(C,path,A,F(r['radius']))
        b=verify_centre(C,path,A,r)
        assert h==score(C,w.tolist()) and h==lead(t,u,w)
        return dict(factor=str(A),lower=str(l),upper=str(h),centred=b,sha=sha(path))
    opt=Minimise(t,u)
    q=opt.trial(F(2))
    base=one(q,F(2),'base')
    res=dict(D=str(d),base=base)
    if F(base['upper'])<=0:
        L,w=bracket(t,u,opt)
        res['edge']=one(w,L,'edge')
    with (dest/'report.json').open('x')as f:json.dump(res,f,indent=1)
    return res
if __name__=='__main__':
    assert __debug__
    src,out=sys.argv[1:];root=P(out)
    if src=='demo':
        for i,(t,u)in enumerate(demo()):
            r=analyse(t,u,root/str(i))
            truth=[F(400,813),-F(185,542)][i]
            assert F(r['base']['lower'])<=truth<=F(r['base']['upper'])
            print(i,float(truth),float(F(r['base']['lower'])),float(F(r['base']['upper'])))
    else:
        with np.load(src,allow_pickle=False)as z:r=analyse(z['T'],z['U'],root)
        print(root/'report.json')

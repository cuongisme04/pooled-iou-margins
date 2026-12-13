"""Honour Thesis | Synthetic paired segmentation example. Python 3.10+, C++17."""
from fractions import Fraction as Q
from math import floor, sqrt
from pathlib import Path
from random import Random
from statistics import NormalDist
import json, os, subprocess, tempfile

assert __debug__
ROOT = Path(__file__).resolve().parent
N = 4000
ALPHA = 0.05
B = 1000
SEED = 20261213

def score(t, variant):
    a = ((1-t)/(2-t)+t/(1+t))/2 if variant else Q(1,3)
    return 100*(a-(17+19*t)/(103-19*t))

def derivative(t, variant):
    da = (1/(1+t)**2-1/(2-t)**2)/2 if variant else 0
    return 100*(da-2280/(103-19*t)**2)

def at_fixed_weights(k, variant):
    # k copies of type 2, each carrying weight 2. The other N-k carry 1.
    if k==0 or k==N:return None
    t = 2*k/(N+k)
    se = abs(derivative(t,variant))*t*(1-t)*sqrt(1/k+1/(N-k))
    return float(score(t,variant)), se

def calibration(variant):
    value,se=at_fixed_weights(N//2,variant)
    rng=Random(SEED)
    pivots=[]
    for _ in range(B):
        # A draw of N binary observations from the balanced empirical sample.
        k=rng.getrandbits(N).bit_count()
        draw=at_fixed_weights(k,variant)
        if draw and draw[1]>0:pivots.append((draw[0]-value)/draw[1])
    if not pivots:return None
    pivots.sort()
    rank=(len(pivots)-1)*(1-ALPHA)
    ix=floor(rank)
    crit=pivots[ix]+(rank-ix)*(pivots[min(ix+1,len(pivots)-1)]-pivots[ix])
    return max(crit,NormalDist().inv_cdf(1-ALPHA)), len(pivots), value,se

def rows(variant):
    a=[(60,0),(0,60)] if variant else [(30,30),(30,30)]
    b=[(17,17),(36,36)]
    # Correct foreground and background counts determine the two unions.
    def union(tp,tn):return [120-tn,120-tp]
    return [(list(x),union(*x),list(y),union(*y)) for x,y in zip(a,b)]

def run(exe,variant):
    from envelope import coefficients,endpoint
    from paired import prepare
    from bands import refined
    from test_bracket import individual
    t=Q(1,2)
    start=score(t,variant)
    psi=abs(derivative(t,variant))/2
    linear=start-psi/3
    assert start==Q(2800,561) and psi==Q(456000,34969) and linear==Q(67600,104907)
    minimum=score(Q(2,3),variant)
    assert minimum==[Q(400,813),-Q(185,542)][variant]
    c,m,D,se=calibration(variant)
    assert abs(D-float(minimum))<1e-10
    data=[(N//2,*r) for r in rows(variant)]
    ungrouped=[v[1:] for v in data for _ in range(v[0])]
    info=coefficients(ungrouped)
    assert info[0]==start and abs(sqrt(info[2]*N)-float(psi))<1e-10
    direct=endpoint(info,2,Q(c))[0]
    basic,band=refined(prepare(ungrouped),Q(c))
    better,tighter=basic[0],band[0]
    payload=f'2 2 2 {c:.17g} 0.00001 200000\n'
    for n,*entries in data:
        payload+=' '.join(map(str,[n]+sum(entries,[])))+'\n'
    a,b,nodes,*weights=map(float,subprocess.check_output([exe],text=True,input=payload).split())
    assert abs(individual(data,weights,2,c)-b)<1e-8
    assert max(float(direct),float(better),float(tighter))<=a+1e-8 and a<=b and a<=D-c*se+1e-8
    assert b-a<=1e-5 and (a>0 if not variant else b<0)
    return dict(pair="A' vs B" if variant else 'A vs B',lead=str(start),influence_size=str(psi),
                linear_minimum=str(linear),raw_minimum=str(minimum),usable=m,c=round(c,8),se=round(se,8),
                direct_lower=round(float(direct),8),paired_lower=round(float(better),8),
                refined_lower=round(float(tighter),8),
                bracket=[round(a,8),round(b,8)],
                supported_positive=bool(a>0))

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    with tempfile.TemporaryDirectory() as temp:
        exe=Path(temp)/'solve'
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-ffp-contract=off',
                        str(ROOT/'bracket.cpp'),'-o',str(exe)],check=True)
        print(json.dumps([run(exe,k) for k in [False,True]],indent=2))

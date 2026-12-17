"""S17. Margins certified in exactly one arm on the fixed exported endpoint grid.
Recount with python3 -IB study/intervals26.py from the extracted archive.
No predictions, licensed files or further fitting needed.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
from statistics import median
import json, hashlib
here=Path(__file__).resolve().parent
S=10**12
panels=['voc','bdd','coco','city','muses']
grid=[0,S//4,S//2,S,2*S]
def endpoints(row):
    controls={m:row[m] for m in ('R','I','M','S','K0','L') if row.get(m) is not None}
    assert row['P_in'] and row['P_s']<=row['budget'] and row['L']>=row['root']
    C=max(controls.values())
    D,H,P=(row[m] for m in ('D','H','P'))
    assert all(type(x) is int for x in (D,H,P,C)) and D>0 and max(C,P)<=H<=D
    return dict(key=row['key'],pair=row['pair'],D=D,H=H,C=C,P=P,
                best=sorted(m for m,x in controls.items() if x==C))
def contrast(r):
    C,P=[min(r['D'],max(0,r[k])) for k in ('C','P')]
    lo,hi=sorted([C,P])
    return dict(**r,arm='P' if P>C else 'C' if C>P else '=',lo=lo,hi=hi,width=hi-lo)
def policy(key,rows):
    return contrast(dict(key=key,n=len(rows),**{k:min(x[k] for x in rows)for k in ('D','H','C','P')}))
def describe(rows):
    x=dict(n=len(rows),same=sum(r['arm']=='='for r in rows))
    for a in ('P','C'):
        values=sorted(r['width']for r in rows if r['arm']==a)
        x[a]=dict(n=len(values),total=sum(values),median_twice=int(2*median(values)) if values else None,
                  max=max(values,default=None),sign=sum(r['arm']==a and r['lo']==0 for r in rows),
                  at_least_quarter=sum(v>=S//4 for v in values))
    assert sum(x[k]['n'] for k in 'PC')+x['same']==len(rows)
    return x
def study(data):
    rows=[contrast(endpoints(r)) for r in data if r['key'].split('_')[0] in panels]
    assert len(rows)==len({r['key'] for r in rows})==141
    groups={p:[r for r in rows if r['key'].split('_')[0]==p] for p in panels}
    winners={}
    for name,g in groups.items():
        if name in panels[:3]:
            assert len(g)==45 and set(combinations(range(1,11),2))=={tuple(sorted(r['pair'])) for r in g}
            i,=[i for i,n in Counter(r['pair'][0]for r in g).items() if n==9]
            wins=[r for r in g if r['pair'][0]==i]
            winners[name]=dict(leader=i,**policy(name,wins))
        else: assert len(g)==3
    checks=Counter()
    for r in rows:
        for tau in grid:
            if r['D']<=tau:continue
            checks['eligible']+=1
            if r['H']<=tau:checks['refuted']+=1
            elif r['P']<=tau and r['C']<=tau:checks['open']+=1
            for k in 'PC':
                active=(r[k]>tau)
                checks[k]+=active
                if active and r['C' if k=='P' else 'P']<=tau:
                    assert r['arm']==k and r['lo']<=tau<r['hi']
                    checks[k+'_extra']+=1
            assert (r['lo']<=tau<r['hi'])==((r['C']>tau)!=(r['P']>tau))
    assert checks==Counter(eligible=631,refuted=254,P=370,C=342,open=7,P_extra=28)
    return dict(scale=S,grid=checks,summary={p:describe(g)for p,g in {**groups,'all':rows}.items()},
                winners=winners,city_all=policy('city_all',groups['city']),rows=rows)
if __name__=='__main__':
    p=here/'cases25.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='207682a87259f6cf21f7076a8294e9f2e32f62c51dbf2efe0a4e6cee549300ba'
    print(json.dumps(study(json.loads(p.read_bytes())),sort_keys=True,indent=1))

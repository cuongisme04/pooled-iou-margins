"""Recount decisions from anonymised, outward endpoints. No third-party libraries."""
from collections import Counter
from statistics import median
from pathlib import Path
import json,sys,math

S=10**12
grid=[0,S//4,S//2,S,2*S]
panels=['voc','bdd','coco','city','muses']
def over(x,delta):return x is not None and x>delta
def record(v):
    assert all(isinstance(v[k],int)for k in ['D','H','splits','n','K'])
    assert v['D']>=v['H']
    assert v['P_in']==(v['P'] is not None and v['P_s']<=v['budget'])
    assert v['L'] is None or v['root']<=v['L']<=v['H']
    assert v['L'] is None or v['root_s']<=v['budget']+1e-8
    assert 0<=v['splits']<=128
    if 'nodes'in v:
        assert (v['nodes']==0 if v['root'] is None else 1+2*v['splits']<=v['nodes']<=3+2*v['splits'])
    for k in ('R','M','I','S','P','K0','root'):
        y=v.get(k)
        assert y is None or (type(y)is int and y<=v['H'])
    h=[v.get(k) for k in ['R','I','M','S','K0']]
    return dict(D=v['D'],H=v['H'],C=max(x for x in h if x is not None),P=v['P']if v['P_in']else None,
                L0=v['root'] if v['L'] is not None else None,L=v['L'],rawP=v['P'],rawL0=v['root'])
def label(x):return x['key'].split('_')[0]
def decisions(data):
    counts=Counter()
    extra=[]
    reverse=[]
    for v in data:
        r=record(v)
        for d in grid:
            if r['D']<=d:continue
            hit={k for k,x in r.items()if over(x,d)}
            counts['eligible']+=1
            if 'H' not in hit:
                assert hit=={'D'}
                counts['refuted']+=1
                continue
            for k in ('C','P','L0','L','rawP','rawL0'):
                counts[k]+=int(k in hit)
            counts['C_or_L']+=bool(hit&{'C','L'})
            counts['all']+=bool(hit&{'C','L','P'})
            counts['P_only']+=('P'in hit and 'L'not in hit)
            counts['L_only']+=('L'in hit and 'P'not in hit)
            counts['L_adds_to_C']+=('L'in hit and 'C'not in hit)
            counts['L_adds_to_root']+=('L'in hit and 'L0'not in hit)
            counts['new_P']+=('P'in hit and not hit&{'C','L'})
            counts['new_L']+=('L'in hit and not hit&{'C','P'})
            if hit&{'C','L','P'}=={'P'}:extra.append([v['key'],d/S])
            if hit&{'C','L','P'}=={'L'}:reverse.append([v['key'],d/S])
    counts['open']=counts['eligible']-counts['refuted']-counts['all']
    assert counts['new_P']==len(extra)and counts['new_L']==len(reverse)
    return dict(counts=dict(counts),extra=extra,reverse=reverse,
       pairs=len(data),extra_pairs=len(set(k for k,d in extra)),extra_signs=sum(d==0 for k,d in extra),
       medians={k:median(v[k]for v in data)for k in ('search_s','P_s','root_s','L_s','splits')},
       widths={k:median((r['H']-r[k])/S for r in map(record,data)if r[k] is not None)
               for k in ['P','L0','L'] if any(record(v)[k]!=None for v in data)},
       missing_P=sum(not v['P_in'] for v in data),missing_L=sum(v['L']==None for v in data),
       improved=sum(v['L'] is not None and v['L']>v['root'] for v in data),
       overrun=max(0,max(v['L_s']-v['budget']for v in data)),
       completion=dict(Counter(v['stop'] for v in data)))
def run(data):
    old=[v for v in data if label(v) in panels]
    assert len(old)==len(set(v['key']for v in old))==141
    by={k:[v for v in old if label(v)==k]for k in panels}
    groups={**by,'primary':by['voc']+by['bdd'],'decoder':by['city']+by['muses'],'combined':old}
    out={k:decisions(vals)for k,vals in groups.items()}
    for k,n in [('primary',(427,107,306,316)),('coco',(190,141,33,47)),('decoder',(14,6,3,7))]:
        assert tuple(out[k]['counts'][m]for m in ('eligible','refuted','C','rawP'))==n
    for k in panels[:3]:
        cases=by[k]
        leader=[a for a,b in Counter(v['pair'][0]for v in cases).items()if b==9]
        assert len(leader)==1
        winner=[record(v)for v in cases if v['pair'][0]==leader[0]]
        out[k]['winner']=dict(number=leader[0],bounds={s:min(r[s]for r in winner)/S if all(r[s]is not None for r in winner)else None for s in winner[0]})
    fresh=sorted((v for v in data if label(v)=='choice'),key=lambda v:v['key'])
    if fresh:
        assert [v['key']for v in fresh]==['choice_'+str(j)for j in range(25001,25006)]
        assert all(v['pair']==['batch','image']for v in fresh)
        def arms(v):
            c=record(v)
            return {**{k:c[k]for k in ('D','H','P','L0','L')},**{k:v[k]for k in 'RIM'}}
        first=sum(v['D']>S//10 for v in fresh)
        refuted=sum(v['H']<=S//10 for v in fresh)
        protected={k:sum(over(arms(v)[k],S//10)for v in fresh)for k in ('R','I','M','L0','L','P')}
        out['choice']=dict(uniform=first,refuted=refuted,protected=protected,open=5-refuted-sum(any(over(arms(v)[k],S//10)for k in protected)for v in fresh),
           action={k:'retain'if refuted else ('switch'if n==5 else 'open')for k,n in protected.items()})
    return out
if __name__=='__main__':
    source=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().with_name('cases25.json')
    print(json.dumps(run(json.loads(source.read_bytes())),indent=1,sort_keys=True,allow_nan=False))

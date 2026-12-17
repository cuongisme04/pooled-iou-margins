"""Independent scalar checks for S5, S14, S15 and S17. Standard library only.
Reads the original public study records in the extracted verification archive.
The author can alternatively supply a path to the preceding aggregate ZIP.
"""
from fractions import Fraction as F
from collections import Counter
from statistics import median
from pathlib import Path
from zipfile import ZipFile
import json,sys
assert __debug__
here=Path(__file__).resolve().parent
def load(k):
    return json.loads((here/k).read_bytes())
def prior(k):
    if len(sys.argv)==1:return load(k)
    with ZipFile(sys.argv[1]) as z:return json.loads(z.read('study/'+k))
a=load('ranges26.json')
s=a['scale']
assert s==10**12
def row(r):
    best=max(v for k,v in r.items()if k in ['I','R','M','S','K0','L'] and v is not None)
    assert r['P_in'] and r['L'] is not None and r['H']>=max(best,r['P'])
    return r['D'],best,r['P'],r['H']
raw={r['key']:r for r in load('cases25.json')if not r['key'].startswith('choice_')}
rows={r['key']:r for r in a['rows']}
assert len(raw)==len(a['rows'])==141 and raw.keys()==rows.keys()
def check(r,values):
    d,c,p,h=values
    assert (r['D'],r['C'],r['P'],r['H'])==values and max(p,c)<=h<=d
    diff=max(0,p)-max(0,c)
    assert r['width']==abs(diff) and r['arm']==('P' if diff>0 else 'C' if diff<0 else '=')
    assert r['lo']==max(0,min(p,c)) and r['hi']==max(0,p,c)
    for m in {0,s//4,s//2,s,2*s,d,p,c,r['hi']-1,r['lo']-1}:
        assert (r['lo']<=m<r['hi'])==(0<=m<d and (p>m)!=(c>m))
extra=[]; checks=Counter()
for k,r in rows.items():
    z=raw[k]
    assert z['pair']==r['pair']
    check(r,row(z))
    for m in (0,s//4,s//2,s,2*s):
        if m>=r['D']:continue
        checks['eligible']+=1
        if m>=r['H']:checks['refuted']+=1
        elif m>=r['hi']:checks['open']+=1
        for method in 'CP':
            if m<r[method]:checks[method]+=1
        if r['lo']<=m<r['hi']:
            assert r['arm']=='P'
            checks['P_extra']+=1
            extra.append([k,m/s])
assert dict(checks)==a['grid']
b=load('summary25.json')
assert b['combined']['extra']==extra
assert len({k for k,_ in extra})==21 and sum(t==0 for k,t in extra)==7 and len(extra)==28
for panel,t in a['summary'].items():
    g=[x for k,x in rows.items() if panel=='all' or k.split('_')[0]==panel]
    assert len(g)==t['n']
    d=[max(0,x['P'])-max(0,x['C']) for x in g]
    assert d.count(0)==t['same']
    for method,sign in (('P',1),('C',-1)):
        widths=[v*sign for v in d if sign*v>0]
        q=t[method]
        assert (len(widths),sum(widths),max(widths,default=None))==(q['n'],q['total'],q['max'])
        assert q['median_twice']==(2*median(widths) if widths else None)
        assert q['at_least_quarter']==sum(v>=s//4 for v in widths)
        assert q['sign']==sum(x[method]>0 and min(x['C'],x['P'])<=0 for x in g)
    print(panel,'P, equal, C',sum(v>0 for v in d),d.count(0),sum(v<0 for v in d))
for panel,policy in {**a['winners'],'city':a['city_all']}.items():
    g=[v for k,v in raw.items()if k.split('_')[0]==panel]
    if panel!='city':
        winner=set(range(1,11))-{r['pair'][1]for r in g}
        assert winner=={policy['leader']}
        g=[r for r in g if r['pair'][0] in winner]
        assert len(g)==9
    else:assert len(g)==3
    check(policy,tuple(map(min,zip(*(row(r) for r in g)))))
    assert policy['n']==len(g)
    print(panel,'joint policy C, P, H',*[policy[k]/s for k in 'CPH'])
limited=[max(0,min(x['P'],2*s))-max(0,min(x['C'],2*s)) for x in rows.values() if x['width']]
assert (sum(t>0 for t in limited),sum(t<0 for t in limited),sum(t>=s//4 for t in limited))==(31,2,19)
assert max(-x for x in limited)<365*s//100000
assert all(r['pair'][1]==9 and r['best']==['I'] for k,r in rows.items() if k.startswith('voc')and r['arm']=='C')
assert all(r['best']==['S'] for k,r in rows.items() if k.startswith('bdd')and r['arm']=='C')
assert sum(r['P']>0 and r['C']>0 and r['lo']>=2*s and r['arm']=='P'for r in rows.values())==42
print('Width >0 within [0,2] for P, C and width >=0.25 for P:',31,2,19)
old=prior('six_audit22.json')['rows']
new=load('knots26.json')['rows']
assert len(old)==len(new)==6
for x,y in zip(old,new):
    assert all(x[k]==y[k]for k in ['panel','leader','trailer','margin','witness'])
    chord,ceiling,poly,tau=map(F,(x['fixed']['fixed'],x['fixed']['ceiling'],y['polynomial'],y['margin']))
    assert y['matched'] and chord==F(y['chord'])==F(y['archived_chord'])
    assert ceiling==F(y['ceiling'])==F(y['archived_ceiling'])
    assert chord<=ceiling<poly<=F(y['witness']) and poly-chord==F(y['gain'])
    assert (poly>tau)==(chord>tau)==y['protected'] and not y['added']
    groups={'cityframe':[267,59,174],'muses':[18,16,7,10,18,6,23,9],'fog':[80,21]}[x['panel']]
    assert y['knots']==len({F(j,n)for n in groups for j in range(n+1)})
    print(x['panel'],x['leader'],x['trailer'],'upper on chord, lower on polynomial, gain',-((-ceiling*10**6)//1)/1e6,(poly*10**6//1)/1e6,float(poly-chord))
assert sum(r['protected']for r in new)==1
fr=load('shares26.json')
assert 45==fr['pairs']==fr['nonzero']
print('MUSES frame-share drift, min / median / max',*[float(F(fr[k]))for k in ['min','median','max']])
z=load('boot26.json')
print('Percentile sensitivity, order by lower threshold')
for k in ('rank37','original','rank65'):
    r=z['summary'][k]
    print(k,r['individual_primary'],r['fixed_caps'][-1],r['margins']['0/1']['retuned'],r['margins']['1/1']['retuned'])
    assert r['fixed_by_panel']['cityframe']==[21,11,1] and r['fixed_deficits'][2][1]==1
assert {k for k,(a,b)in z['ranks_37_65'].items() if a<=0<b}=={'bdd:8/4','fog:4/7','fog:5/7'}
print('Scalar checks passed. No raw score reconstruction is implied.')

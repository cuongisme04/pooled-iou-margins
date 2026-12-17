"""Recount rounded COCO records with the standard library. No individual counts."""
from decimal import Decimal as N
from collections import Counter
from pathlib import Path
from statistics import median
import csv, itertools
assert __debug__
root=Path(__file__).resolve().parent/'coco'
def table(file):
    with (root/(file+'.csv')).open(newline='')as f:
        return list(csv.DictReader(f))
def classify(lo,hi,t):
    return 'protect' if lo>t else 'loss' if hi<=t else 'open'
def verdict(status,yes):
    if status=='open':return 'open'
    if status=='protect':return 'both protect' if yes else 'missed guarantee'
    return 'false assurance' if yes else 'both decline'
pairs=table('pairs')
mods=table('models')
order=sorted(range(1,11),key=lambda n:-N(mods[n-1]['score']))
assert len(mods)==10 and order==[10,4,9,3,7,6,2,5,1,8]
assert len(pairs)==45 and {tuple(sorted(map(int,r['pair'].split('/'))))for r in pairs}==set(itertools.combinations(sorted(order),2))
terms=table('margins')
grid=table('grid')
assert len(terms)==225 and len(grid)==270
counts=Counter()
changes=set()
miss=set()
over=set()
large=set()
for row in pairs:
    k=row['pair']
    a,b=map(int,k.split('/'))
    assert order.index(a)<order.index(b)
    assert (row['leader'],row['trailer'])==(mods[a-1]['name'],mods[b-1]['name'])
    x,y,lo,hi,gap,lin=[N(row[z])for z in ('old_lower','old_upper','verified_lower','feasible_upper','D','linear_min')]
    assert abs(gap-(N(mods[a-1]['score'])-N(mods[b-1]['score'])))<N('1e-9')
    assert lo<=hi<=gap and x<=y<=gap and hi-lo<y-x
    old=classify(x,y,0)
    new=classify(lo,hi,0)
    counts['old',old]+=1
    counts['new',new]+=1
    if old!=new:
        assert (old,new)==('open','protect')
        changes.add(k)
    margins=[r for r in terms if r['pair']==k]
    assert sorted(N(r['margin'])for r in margins)==list(map(N,['0','.25','.5','1','2']))
    for r in margins:
        m=N(r['margin'])
        assert int(r['eligible'])==int(gap>m)
        assert [N(r[z]) for z in ('original','linear','lower','upper')]==[gap,lin,lo,hi]
        assert r['previous']==classify(x,y,m) and r['audit']==classify(lo,hi,m)
        assert r['decision']==verdict(r['audit'],lin>m)
        if r['decision']=='missed guarantee':miss.add((k,m))
    sl,linear=N(row['safe']),N(row['linear_threshold'])
    loss=N(row['loss']or 'Infinity')
    assert sl<loss and (sl==2)==(lo>0) and (loss<=2)==(hi<=0)
    if linear>loss:over.add(k)
    if max(sl-linear,linear-loss)>=N('.05'):large.add(k)
    gs=[r for r in grid if r['pair']==k]
    assert sorted(N(r['ratio'])for r in gs)==list(map(N,['1.10','1.16','1.25','1.5','1.75','2']))
    for r in gs:
        u=N(r['ratio'])
        c='protect' if u<=sl else 'loss' if u>=loss else 'open'
        assert r['audit']==c and r['decision']==verdict(c,linear>u)
        assert r['linear']==('protect'if linear>u else 'loss')
assert [counts[m,t] for m in ['old','new']for t in ['protect','loss','open']]==[8,31,6,13,31,1]
assert changes=={'3/1','4/1','4/8','9/8','10/4'}
assert over=={'9/3'} and large=={'3/1','3/8','4/5'}
assert [round(median(N(r[c]) for r in pairs),3) for c in ('old_width','width')]==[N('1.199'),N('0.048')]
assert miss=={('3/1',0),('4/8',N('.25')),('9/8',N('.5')),('10/3',1),('10/9',1)}
assert sum(int(r['eligible'])for r in terms if N(r['margin'])>0)==145
assert Counter(r['decision']for r in grid if not r['decision'].startswith('both'))=={'missed guarantee':3,'open':1}
summ=table('summary')
assert len(summ)==5
for s in summ:
    group=[r for r in terms if r['margin']==s['margin']]
    assert len(group)==45 and sum(int(r['eligible'])for r in group)==int(s['eligible'])
    for name in ['both protect','both decline','false assurance','missed guarantee','open']:
        assert sum(r['decision']==name for r in group)==int(s[name])
rivals=[r for r in pairs if r['pair'].startswith('10/')]
assert len(rivals)==9 and min(N(r['safe'])for r in rivals)==2
w=table('winner')
for r in w:
    for z,f in [('lower','verified_lower'),('upper','feasible_upper'),('linear','linear_min'),('gap','D')]:
        assert N(r[z])==min(N(t[f])for t in rivals)
    assert r['lower_pair']==r['upper_pair']=='10/4'
assert [r['decision']for r in w]==['both protect','open']+['both decline']*3
win,full=table('ranking')
assert win['safe']=='2' and not win['loss'] and full['loss_pair']=='5/1'
assert N(full['safe'])==min(N(r['safe'])for r in pairs)>N('1.0047607')
assert N(full['loss'])==min(N(r['loss'])for r in pairs if r['loss'])<N('1.0047617')
print('COCO aggregate check passed. Ten pipelines, 45 pairs, 225 requirements, 270 grid decisions, winner and full order.')

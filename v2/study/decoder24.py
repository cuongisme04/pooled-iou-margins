"""Portable integer recount. No image data, fitted states or optimiser needed."""
from pathlib import Path
import json,sys
from fractions import Fraction as F
base=Path(__file__).resolve().parent
scale=10**12
assert __debug__
def score(x,kind='lower'):
    if kind=='upper':return f'{-(-x//10000000)/100000:.5f}'
    return f'{(x//10000000)/100000:.5f}'
def recount(rows):
    expected=[(p,s) for p in ['city','muses'] for s in range(23001,23004)]
    assert [(r['panel'],r['seed']) for r in rows]==expected
    outcomes=[]
    table=[]
    extra=[]
    for r in rows:
        d=r['D'];h=r['H'];b=r['bounds']
        assert set(b)==set(['R','I','P','M','K'])
        assert all(type(x) is int for x in [d,h,*b.values()])
        assert max(b.values())<=h<=d and d>0
        gap=F(r['gap'])
        assert d==int(abs(gap)*scale)
        assert abs(float(gap)-r['combined']+r['ce'])<1e-11
        assert (gap>0)==(r['panel']=='city')
        lead='Cityscapes' if gap>0 else 'MUSES'
        t0=max(b['R'],b['I'])
        tc=max(b['M'],b['K'],t0)
        for j in (0,25,50,100,200):
            t=j*(scale//100)
            if d<=t:continue
            proved={k for k,v in b.items() if v>t}
            assert h>t or not proved
            outcomes.append(dict(panel=r['panel'],seed=r['seed'],margin=j/100,proved=sorted(proved),
                first=t0>t,all_controls=tc>t,refuted=h<=t,paired=b['P']>t,open=max(tc,b['P'])<=t<h))
            if tc<=t<b['P']:extra.append((r['panel'],r['seed'],j))
        fields=[lead,str(r['seed']),f"{r['ce']:.4f}",f"{r['combined']:.4f}",f"{float(gap):+.5f}",
                score(t0),score(tc),score(b['P']),score(h,'upper')]
        table.append(' & '.join(fields[:2]+['$'+x+'$' for x in fields[2:]])+r'\\')
    assert extra==[('city',23001,25),('city',23002,25),('city',23003,25),('muses',23001,0)]
    summary={k:sum(z[k] for z in outcomes) for k in ['first','all_controls','refuted','paired','open']}
    assert len(outcomes)==14 and summary==dict(first=3,all_controls=3,refuted=6,paired=7,open=1)
    assert [sum(a in z['proved'] for z in outcomes) for a in 'RIPMK']==[3,0,7,3,0]
    assert all(not z['all_controls'] or z['paired'] for z in outcomes)
    assert [(z['panel'],z['seed'],z['margin'])for z in outcomes if z['open']]==[('muses',23003,0.)]
    return dict(summary=summary,requests=outcomes),r'\newcommand{\DecoderResults}{%'+'\n'+'\n'.join(table)+'\n}\n'
if __name__=='__main__':
    rows=json.loads((base/'decoder24.json').read_bytes())
    result,tex=recount(rows)
    assert tex==(base.parent/'tables/decoder24.tex').read_text()
    print(json.dumps(result,indent=1))

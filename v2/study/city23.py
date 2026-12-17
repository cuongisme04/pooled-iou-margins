"""Integer replay of a real group-only certificate from coarse, pooled shares.
Uses the separately checked city22 subdivision and public pooled score totals.
"""
from pathlib import Path as P
import sys, json, hashlib
from fractions import Fraction as F
sys.path.insert(0,str(P(__file__).resolve().parent))
import city22
S=100000
TARGET=F(52,100)
COST=F(1200,S)
SIZES=(267,59,174)

def rounded(groups):
    totals=city22.pool(groups,[1,1,1])
    assert len(totals)==38
    return [[[a*S//den,b*S//den] for (a,b),(_,den) in zip(row,totals)]for row in groups]

def check(body, ref):
    assert __debug__ and set(body)=={'fractions','scale'}
    shares=body['fractions']
    assert body['scale']==S and len(shares)==3
    assert all(len(r)==38 and all(type(a)==type(b)==int and 0<=a<=b<=S for a,b in r) for r in shares)
    assert all(S-3<sum(b for a,b in col)<=S for col in zip(*shares))
    # Check the recorded aggregate masses only. Per-frame feasibility needs the authorised replay.
    w=ref['witness']
    assert tuple(w['sizes'])==SIZES and w['minimum']==58 and w['maximum']==116
    assert w['group_sums']==[79*n for n in SIZES] and w['weight_sum']==79*sum(SIZES)
    # Link the original total T/U for every class to the rounded shares.
    for j,x in enumerate([4,3]):
        cur=ref['models'][x-1]
        for c,(t,u) in enumerate(cur['original_totals']):
            v=sum(s[j*19+c][0]for s in shares)
            assert v*u<=t*S<(v+3)*u
    leads={}
    for name in ['original','weighted']:
        totals=[row for j in [4,3] for row in ref['models'][j-1][name+'_totals']]
        leads[name]=city22.gap(totals)
        assert str(leads[name])==ref['witness'][name+'_gap']
    assert leads['weighted']<0<leads['original']
    cert=city22.certify(shares,TARGET)
    result=F(cert['group_lower'])-COST
    assert F('0.5')<result<=leads['original']
    return dict(squares=cert['nodes'],leaves=cert['leaves'],proof=cert['proof_sha256'],
                rounded_lower=cert['group_lower'],allowance=str(COST),
                certified=str(result),**{k:str(v) for k,v in leads.items()})

if __name__=='__main__':
    source=P(__file__).resolve().parent
    data=city22.read(source/'city_public23.json')
    assert set(data)=={'body','result','sha256'}
    assert city22.commit(data['body'])==data['sha256']
    got=check(data['body'],city22.reference(source))
    assert got==data['result']
    print('City-only guarantee',float(F(got['certified'])),'points on',got['squares'],'squares')
    print('Original and achieved fixed-share leads',*(float(F(got[k]))for k in ['original','weighted']))
    print('The masses and pooled scores check. Matching weights to images requires authorised inputs.')

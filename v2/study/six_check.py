"""Verify all six reported intervals and reproduce the two S15 tables.

Only the archived scalar summaries are needed. This audit checks the arithmetic
and the population of the table. It cannot reconstruct a plane from unit counts.
"""
from fractions import Fraction as F
from pathlib import Path as P
from decimal import Decimal as D
from hashlib import sha256
import argparse
import json
import math

HERE = P(__file__).resolve().parent
BASE = HERE / 'attribution.json'
OUT = HERE.parent / 'tables/restricted22.tex'
PIN = '0cf1c9c2b53bc8fec16dd0f8fdbb0068c2ae9b987a17e1a22f501f0cef0864e2'
DESIGN = [('cityframe',8,3,0),('muses',2,7,F(1,2)),('muses',9,4,0),
          ('muses',10,6,1),('muses',10,9,1),('fog',3,2,1)]
NAMES = dict(cityframe='Cityscapes', muses='MUSES', fog='Foggy Driving')
MARGINS = [0,F(1,4),F(1,2),1,2]


def get(data):
    def unique(items):
        assert len(dict(items)) == len(items)
        return dict(items)
    return json.loads(data, parse_float=D, object_pairs_hook=unique)


def label(row):
    return row['panel'], row['leader'], row['trailer']


def calculate(data):
    assert __debug__
    source = BASE.read_bytes()
    assert sha256(source).hexdigest() == PIN == data['input_sha256']
    full = get(source)['rows']
    records = {label(x): x for x in full}
    assert len(records) == len(full) == 135
    opened = []
    counts = {k:0 for k in 'PROI'}
    for key, entry in records.items():
        old = entry['fixed']
        d, lo, up = F(entry['D']), F(old['L']), F(old['U'])
        assert lo <= up <= d and len(old['status']) == 5
        for i, m in enumerate(MARGINS):
            kind = 'I' if d <= m else 'R' if up <= m else 'P' if lo > m else 'O'
            assert kind == old['status'][i]
            counts[kind] += 1
            if kind == 'O':
                opened.append((*key,m))
    assert counts == dict(P=436,R=144,O=6,I=89)
    assert opened == DESIGN == [(*label(r), F(r['margin'])) for r in data['rows']]
    out = []
    for r in data['rows']:
        key = label(r)
        old = records[key]['fixed']
        m = F(r['margin'])
        L, L0, U = (F(old[k]) for k in ('L','raw_L','U'))
        assert [L,L0,U] == [F(r[k]) for k in ('stored','stored_chord','witness')]
        assert L == max(F(records[key]['full']['L']),L0) <= m < U
        cases = {}
        for variant in ['free','fixed']:
            trial = r[variant]
            f,c,h,gap = (F(trial[k]) for k in ('free','fixed','ceiling','gap'))
            assert f <= c <= U
            assert gap == h - (f if variant=='free' else c) >= 0
            assert type(trial['status']) is int and 0 < trial['iterations'] <= 512
            assert trial['seconds'] > 0
            cases[variant] = f,c,h,gap
        (b,control,free_hi,fg),(a,tuned,hi,tg) = cases['free'],cases['fixed']
        best = max(L0,control,tuned)
        assert max(b,a,F(records[key]['full']['raw_L'])) <= free_hi
        assert best == F(r['best']) <= hi and hi-best == F(r['bracket'])
        combined = max(best,L)
        witness = F(r['fixed']['score'])
        assert F(r['combined']) == combined <= min(witness,U)
        assert r['new_win'] is (combined > m)
        assert r['no_chord'] is (hi <= m)
        assert r['diagnostic_refutes'] is (witness <= m)
        assert (r['new_win']+r['no_chord'] <= 1 and r['new_win']+r['diagnostic_refutes'] <= 1)
        assert r['seconds'] >= r['free']['seconds']+r['fixed']['seconds']
        out.append(dict(panel=key[0],pair=f'{key[1]}/{key[2]}',m=m, L0=L0,L=L,U=U,free_score=F(records[key]['full']['U']),
                        b=b, free_hi=free_hi, control=control,tuned=tuned,best=best,hi=hi,fg=fg,tg=tg,
                        gain=combined-L, delta=tuned-control, gap=hi-best,witness=witness,
                        win=combined>m, excluded=hi<=m, diagnostic=witness<=m))
    # Reconcile retrospective observations. These checks were added after dispatch.
    assert all(r['best']==r['tuned']>max(r['L'],r['control']) and r['control']<=r['m'] for r in out)
    assert all(r['gap']==r['tg'] < F(31,10**8) and r['fg']<F(39,10**8) for r in out)
    assert [(r['panel'], r['pair']) for r in out if r['win']] == [('muses','10/9')]
    assert all(r['win'] + r['excluded']==1 and not r['diagnostic'] for r in out)
    assert [r['pair'] for r in out if r['best']>r['free_score']] == ['9/4','10/6','10/9']
    assert all(F(m,100000) <= r['best']-r['free_score'] for r,m in zip(out[2:5], [10951,1626,1102]))
    assert all(r['witness'] >= r['U'] for r in out)
    assert [(i,k,r[k]['status']) for i,r in enumerate(data['rows']) for k in ['free','fixed']
            if r[k]['status']] == [(0,'free',9)]
    assert data['rows'][0]['free']['iterations']==512
    return out


def fmt(x, up=False, digits=5):
    u = 10**digits
    direction = -1 if up else 1
    a = direction * math.floor(direction*x*u)
    return ('-' if a<0 else '')+str(abs(a)//u)+'.'+str(abs(a)%u).zfill(digits)


def tex(rows):
    def line(row, cols):
        parts = [NAMES[row['panel']],row['pair'],str(row['m'])]
        for col in cols:
            if col in ('fg','tg'):
                val = fmt(row[col]*10**6,True,3)
            else:
                val = fmt(row[col],col in ['U','hi','free_hi','witness','free_score'])
            parts.append('$'+val+'$')
        return ' & '.join(parts)+r'\\'
    out = '% Exact inputs, rounded down for lower bounds and up for upper bounds and widths.\n'
    for key,fields in [('RestrictionRows',['L','U','control','tuned','hi']),
                       ('RestrictionChecks',['b','free_hi','fg','tg','witness','free_score'])]:
        out += r'\newcommand{'+chr(92)+key+'}{%\n'+'\n'.join(line(x,fields) for x in rows)+'\n}\n'
    return out


def main():
    opts=argparse.ArgumentParser()
    opts.add_argument('--write',action='store_true')
    opts.add_argument('--check',action='store_true')
    args=opts.parse_args()
    data=get((HERE/'six_audit22.json').read_bytes())
    rows=calculate(data)
    if args.write:
        assert not args.check
        OUT.write_text(tex(rows))
    if args.check:
        assert OUT.read_text()==tex(rows)
    print('Verified',len(rows),'of 6 cases and 586 original requests.')
    for a,r in zip(rows,data['rows']):
        print(a['panel'],a['pair'],*(f'{k}={float(a[k]):.8g}' for k in ['L0','L','U','control','tuned','hi','gain','gap','witness']),
              [(r[k]['iterations'],r[k]['status'],round(float(r[k]['seconds']),2)) for k in ['free','fixed']])
    print('counts', {k:sum(x[k] for x in rows) for k in ['win','excluded','diagnostic']})
    for k in ['gain','delta','gap','fg','tg']:
        print(k,'range',float(min(a[k] for a in rows)),float(max(a[k] for a in rows)))


if __name__ == '__main__':
    main()

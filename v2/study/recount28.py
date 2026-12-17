"""Recount Tables 6 and 7, the S9.5 transfer comparison and S18 from archived endpoints.

From the extracted research archive run python3 -IB study/recount28.py.
Requires Python 3.11+, standard library only. Does not re-fit any certificate.
"""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
from csv import DictReader
import json

if not __debug__:
    raise RuntimeError("Enable assertions")
ROOT = Path(__file__).resolve().parent
UNIT = 10**12
GRID = (0, UNIT // 4, UNIT // 2, UNIT, 2 * UNIT)
CAPS = (F(5, 4), F(3, 2), F(7, 4), F(2))


def read(name):
    return json.loads((ROOT / (name + '.json')).read_bytes())


def opening():
    with (ROOT.parent / 'external/pair_grid.csv').open() as src:
        rows = [r for r in DictReader(src) if r['pair']=='3/1' and F(r['cap'])==2]
    assert len(rows)==3 and {r['scheme'] for r in rows} == {'image', 'fixed', 'group'}
    group, = (r for r in rows if r['scheme']=='group')
    fixed, = (r for r in rows if r['scheme']=='fixed')
    assert len({(r['D'], r['boot_low']) for r in rows})==1
    d, lo, l, h = map(F, (group['D'], group['boot_low'], group['lower'], fixed['upper']))
    assert 0 < F(fixed['lower']) <= h == F(fixed['search']) < 1 < lo < l <= d
    assert (round(1000*d), int(1000*lo), int(1000*l), -(-1000*h//1)) == (3083,1131,2179,602)
    print('Foggy Driving 3/1, original, bootstrap low, group lower, fixed-share witness',
          *(f'{float(x):.8f}' for x in (d, lo, l, h)))


def margins():
    rows = read("cases25")
    assert len(rows) == len({r['key'] for r in rows}) == 146
    totals = [Counter(), Counter()]
    gained = set()
    extras = Counter()
    prospective = []
    for r in rows:
        name = r['key']
        if name.startswith('choice_'):
            prospective.append((r['D'], r['H']))
            continue
        assert r['P_in'] and r['P_s'] <= r['budget'] and r['L'] >= r['root']
        arms = {k: r[k] for k in ('R', 'I', 'M', 'S', 'K0', 'L') if r.get(k) is not None}
        c, p, hi, d = max(arms.values()), r['P'], r['H'], r['D']
        assert max(c, p) <= hi <= d
        for tau in GRID:
            if d <= tau:
                continue
            group = totals[int(tau > 0)]
            group['eligible'] += 1
            if hi <= tau:
                group['refuted'] += 1
            elif c > tau:
                assert p > tau
                group['controls'] += 1
            elif p > tau:
                group['extra'] += 1
                gained.add(name)
                extras[tau] += 1
            else:
                group['open'] += 1
    print("Claim type / eligible / refuted / controls / additional / open")
    for label, row, target in zip(('Sign', 'Positive margin'), totals,
                                 ((141, 53, 79, 7, 2), (490, 201, 263, 21, 5)), strict=True):
        values = tuple(row[k] for k in ('eligible', 'refuted', 'controls', 'extra', 'open'))
        assert values == target and values[0] == sum(values[1:])
        print(label, *values)
    assert len(gained) == 21 and [extras[t] for t in GRID] == [7, 6, 6, 5, 4]
    print('Additional proofs by margin (0, 0.25, 0.5, 1, 2)', *(extras[t] for t in GRID), 'on', len(gained), 'pairs')
    assert len(prospective) == 5 and all(d > UNIT//10 and hi < 0 for d, hi in prospective)
    print("S18: 5 equal-weight passes, 5 feasible reversals, retain per-image pooling.")
    b, = [r for r in rows if r['key'] == 'bdd_17']
    assert b['pair'] == [4, 3] and b['n'] == 6994 and b['K'] == 19
    assert max(b[k] for k in ('R','I','S','M','L')) == b['I'] <= UNIT < b['P'] <= b['H']
    assert (b['D'],b['I'],b['P'],b['H']) == (4095736409357,711940832396,1425032079551,1438325310781)
    print('BDD100K 4/3, 1e-12 point units', ' '.join(f'{k}={b[k]}' for k in ('D','I','P','H')))
    print("Best control I leaves one point open. P certifies it.")


def transfer(d, lower, cap, margin):
    """Strict comparison of max(L, extrapolated score minus the S1 allowance)."""
    assert 1 <= cap <= 2 and lower <= d
    s, t = F(1, 3), (cap - 1) / (cap + 1)
    a = d + (lower - d)*t/s - margin
    # Multiply the allowance by sqrt(3) and square only after checking the sign.
    b = 200*t*(s - t)/(3*(1 - s)*(1 - t))
    return lower > margin or (a > 0 and 3*a*a > b*b)


def reuse():
    def records(part):
        arr = [r for sub in ('pilot','panel') for r in read(part + '_' + sub)['rows']]
        assert len(arr) == len({x['key'] for x in arr}) == 90
        return {r['key']: r for r in arr}
    raw, tuned = records('reuse'), records('tuned')
    assert raw.keys() == tuned.keys()
    names = ('eligible', 'refuted', 'carried', 'transfer', 'centred', 'TF', 'TC', 'fresh')
    print('Cap', *names)
    total = Counter()
    for i, cap in enumerate(CAPS):
        tally = Counter()
        for k, r in raw.items():
            d = F(r['D'])
            outer, box = r['caps'][-1], r['caps'][i]
            assert tuned[k]['pair'] == r['pair'] and outer['cert'] == tuned[k]['cert']
            fit = tuned[k]['caps'][i]
            assert F(box['ratio']) == F(fit['ratio']) == cap
            lo = F(outer['fixed'])
            assert lo == F(outer['centred']) == F(outer['fresh'])
            hi = F(box['upper'])
            for tau in GRID[1:]:
                m = F(tau, UNIT)
                if d <= m:
                    continue
                ok = (lo > m, transfer(d, lo, cap, m), F(box['centred']) > m,
                      F(fit['tf']['lo']) > m, F(fit['tc']['lo']) > m, F(box['fresh']) > m)
                assert not (hi <= m and any(ok))
                assert all(not a or b for a,b in zip(ok,ok[1:]))
                tally.update(dict(zip(names, (1, hi <= m, *ok), strict=True)))
        assert tally['transfer'] == (266,249,247,247)[i]
        print(f'{float(cap):.2f}', *(tally[n] for n in names))
        total.update(tally)
    assert tuple(total[n] for n in names) == (1348,247,988,1009,1080,1084,1087,1097)
    print('All', *(total[n] for n in names))
    print('Stored centring adds 71 to transfer with no loss. Retuned centring adds 3 to TF.')


if __name__ == '__main__':
    assert not transfer(F(2),F(1),F(2),F(1))
    assert transfer(F(2),F(1),F(2),F(99,100))
    assert not transfer(F(2),F(1),F(3,2),F(2))
    opening()
    margins()
    reuse()

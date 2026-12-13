"""Honour Thesis | Frozen BDD100K comparison, conservative interval references."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C


def upper_guard(x, n):
    """One-sided 95% bound for a mean of independent [0,1] draw averages."""
    assert n > 0 and 0 <= x <= 1
    target = math.log(20) / n
    if x == 0:
        return -math.expm1(-target)
    if x == 1:
        return 1.
    low, high = x, 1.
    for _ in range(64):
        m = (low + high) / 2
        if m == high or m == low:
            break
        kl = x * math.log(x / m) + (1-x) * math.log((1-x)/(1-m))
        if kl < target:
            low = m
        else:
            high = m
    return high


def read_refs(path):
    data = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            k = C.FACTORS.index(float(r['shift']))
            i, j = int(r['i']), int(r['j'])
            lo, hi = float(r['lo']), float(r['hi'])
            assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
            assert (k, i, j) not in data
            data[k, i, j] = (lo, hi)
    assert set(data) == {(k, i, j) for k in range(3) for i in range(10) for j in range(10) if i != j}
    for k, i, j in data:
        assert data[k,i,j][0] + data[k,j,i][0] <= 1e-12
    return data


def read_rows(dirname, freeze_path):
    lock = json.loads(freeze_path.read_text())
    n = lock['nshards']
    rows, meta, hashes = {}, None, {}
    for u in range(n):
        path = dirname / ('rows_%02d.jsonl' % u)
        header = json.loads(Path(str(path)+'.meta').read_text())
        assert header.pop('shard') == u and header['nshards'] == n
        assert header['freeze_sha256'] == C.sha(freeze_path)
        assert header['models'] == lock['models'] and header['budget'] == lock['budget']
        assert header['candidate'] == lock['candidate'] and header['fit_sha256'] == lock['city_fit_sha256']
        if meta is not None:
            assert meta == header
        meta = header
        hashes[path.name] = C.sha(path)
        receipt = json.loads((dirname / ('finish_%02d.json' % u)).read_text())
        assert receipt['lock'] == header['freeze_sha256'] and receipt['digest'] == hashes[path.name]
        before = len(rows)
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                t = r['k'], r['d'], r['p']
                assert t not in rows and r['budget'] == lock['budget']
                assert tuple(sorted((r['i'], r['j']))) == C.PAIRS[r['p']]
                for name in C.METHODS:
                    assert r[name] is None or math.isfinite(r[name])
                assert r['status'] in ['ok', 'zero', 'pivots', 'support', 'tie']
                if r['status'] == 'ok':
                    assert r['usable'] >= 976 and r['c'] >= C.FLOOR
                    assert r['classic'] <= r['baseline'] <= r['low'] <= r['high']
                    assert r['low'] <= r['full'] + 1e-7 and r['low'] <= r['fixed_normal']
                    assert r['fixed_normal'] <= r['raw']
                else:
                    assert all(r[key] is None for key in ('classic','baseline','low','full','student','floor'))
                rows[t] = r
        assert len(rows) - before == receipt['calls']
    assert set(rows) == set(C.tasks())
    return rows, meta, hashes


def count(a):
    return int(np.sum(a))


def describe(vals, lo, hi):
    available = np.isfinite(vals)
    N = vals.size
    n = count(available)
    definite = count(vals > hi)
    possible = count(vals > lo)
    excess = vals[vals > hi] - hi[vals > hi]
    def cov(den):
        return [1-possible/den, 1-definite/den] if den else None
    return dict(calls=N, returned=n, availability=n/N, definite_miss=definite, possible_miss=possible,
                unconditional_coverage=cov(N), conditional_coverage=cov(n),
                worst_definite_excess=float(excess.max()) if definite else None,
                median_definite_excess=float(np.median(excess)) if definite else None)


def decisions(vals, lo, hi, t):
    declare = vals > t
    yes = lo > t
    no = hi <= t
    correct, wrong = count(declare & yes), count(declare & no)
    unresolved = count(declare & ~(yes | no))
    return dict(positive=count(declare), correct=[correct, correct + unresolved],
                wrong=[wrong, wrong + unresolved], unresolved_positive=unresolved)


def contrast(vals, other, lo, hi, threshold, resamples):
    """Range paired differences over unknown statuses before resampling draws."""
    delta = (vals > threshold).astype(int) - (other > threshold).astype(int)
    yes, no = lo > threshold, hi <= threshold
    unresolved = ~(yes | no)
    pessimistic = np.minimum(delta, 0)*unresolved
    optimistic = np.maximum(delta, 0)*unresolved
    gain = delta * yes
    error = delta * no
    per_draw = np.column_stack([a.mean(axis=1) for a in
                     (gain+pessimistic, gain+optimistic, error+pessimistic, error+optimistic)])
    point = per_draw.mean(axis=0)
    sampled = resamples @ per_draw / len(per_draw)
    good_ci = [float(np.quantile(sampled[:,0], .025)), float(np.quantile(sampled[:,1], .975))]
    error_ci = [float(np.quantile(sampled[:,2], .025)), float(np.quantile(sampled[:,3], .975))]
    upper = float(np.quantile(sampled[:,3], .95))
    # Positive increments before averaging dominate net increases, even when cancellations vary.
    new_errors = float(((delta > 0) & ~yes).mean())
    guard = upper_guard(new_errors, len(per_draw))
    upper = max(upper, guard)
    return dict(correct_difference=point[:2].tolist(), error_difference=point[2:].tolist(),
                paired_correct_95=good_ci, paired_error_95=error_ci, extra_possible_error_rate=new_errors,
                upper_error_95=upper, gain_gate=good_ci[0] > 0, error_gate=upper <= .01,
                passed=bool(good_ci[0] > 0 and upper <= .01),
                candidate_only=count(delta > 0), comparator_only=count(delta < 0))


def timing(rows):
    out = {}
    for key in ('seconds','cheap_sec','pivot_sec','full_sec','cert_sec'):
        arr = [r[key] for r in rows if key in r]
        if arr:
            out[key] = dict(n=len(arr), total=float(sum(arr)), median=float(np.median(arr)),
                            p95=float(np.quantile(arr,.95)), worst=float(max(arr)))
    return out


def evaluate(rows, refs, k, candidate, reps=10000):
    n, m = C.DRAWS[k], len(C.PAIRS)
    group = [rows[k,d,p] for d in range(n) for p in range(m)]
    lo, hi = np.array([refs[k,r['i'],r['j']] for r in group]).reshape(n,m,2).transpose(2,0,1)
    table = {name: np.array([r[name] for r in group], dtype=float).reshape(n,m)
             for name in C.METHODS}
    upper = np.array([r.get('high') for r in group], dtype=float).reshape(n,m)
    chosen = 'low' if candidate == 'joint' else 'baseline'
    base = 'baseline' if candidate == 'joint' else 'classic'
    counts = Counter(r['status'] for r in group)
    out = dict(draws=n, calls=n*m, status=dict(counts), timing=timing(group), methods={}, margins={},
               invalid_pivots=int(sum(1000-r['usable'] for r in group if r.get('sq') is not None)),
               complete_pivot_sets=sum(r.get('usable') == 1000 for r in group))
    pair_stats = {}
    for name, v in table.items():
        out['methods'][name] = describe(v, lo, hi)
    for p, (i,j) in enumerate(C.PAIRS):
        pair_stats[str(p)] = dict(pair=[i,j], reverse=sum(rows[k,d,p]['i'] == j for d in range(n)),
            methods={name: dict(**describe(v[:,p],lo[:,p],hi[:,p]),
                                zero=decisions(v[:,p],lo[:,p],hi[:,p],0)) for name,v in table.items()})
    rng = np.random.default_rng([C.BASE,164,k])
    w = rng.multinomial(n, np.full(n, 1./n), reps)
    for t in (0,1,2):
        low = table[chosen]
        crossings = (low <= t) & (upper > t)
        decisions_at_t = {name: decisions(v,lo,hi,t) for name,v in table.items()}
        comparisons = {name: contrast(low,v,lo,hi,t,w) for name,v in table.items() if name != chosen}
        out['margins'][str(t)] = dict(methods=decisions_at_t, contrasts=comparisons,
              sample_open=count(crossings), sample_ruled_out=count(upper <= t),
              sample_supported=count(low > t), sample_no_return=count(~np.isfinite(low)),
              ref_open=count((lo <= t) & (hi > t)), ref_ruled_out=count(hi <= t), ref_supported=count(lo > t))
    if k == 0:
        comps = out['margins']['0']['contrasts']
        out['primary_pass'] = comps[base]['passed']
        out['advantage_all_pass'] = all(comps[name]['passed'] for name in
                                        (base,'z','linear','city'))
    return out, pair_stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, default=Path('results'))
    p.add_argument('--freeze', type=Path, default=Path('freeze.json'))
    p.add_argument('--refs', type=Path, default=Path('../reference/references.csv'))
    args = p.parse_args()
    rows, meta, hashes = read_rows(args.rows, args.freeze)
    refs = read_refs(args.refs)
    summary = dict(meta=meta, sources=hashes, references_sha256=C.sha(args.refs),
                   analysis_sha256=C.sha(__file__), shifts={})
    tails = {}
    for k, L in enumerate(C.FACTORS):
        s, t = evaluate(rows, refs, k, meta['candidate'])
        summary['shifts'][str(L)] = s
        tails[str(L)] = t
    for name, obj in [('pairs',tails), ('summary',summary)]:
        with (args.rows / (name+'.json')).open('x') as f:
            print(json.dumps(obj,indent=1,sort_keys=True,allow_nan=False),file=f)
    print('Verified 31,500 calls. Results written.')


if __name__ == '__main__':
    main()

"""Honour Thesis | Calibrate on Cityscapes, then run locked BDD100K replay."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C

G = C.CACHE


def fitone(task):
    k, p = task
    L = C.FACTORS[k]
    T, U = G['city'][p]
    W = G['S'].W
    refs = []
    for direction in (0, 1):
        step = (1, -1)[direction]
        t, u = T[:, ::step].astype(float), U[:, ::step].astype(float)
        rng = np.random.default_rng([C.BASE, 163, k, p, direction])
        v, q = W.solve_box(t, u, L, rng)
        value, _ = W.lead_se(q, t, u)
        assert np.isfinite(v) and abs(value-v) < 1e-7 and np.all((q >= 1) & (q <= L))
        refs.append(float(value))
    ratios = []
    for ids in G['indices']:
        t, u = T[ids], U[ids]
        reverse, D = C.orient(t, u)
        if not D:
            continue
        if reverse:
            t, u = t[:, ::-1], u[:, ::-1]
        dx, se, _ = C.linearised(t, u, L)
        assert abs(dx - D) < 1e-8 and np.isfinite(se)
        if se > C.ZERO:
            ratios.append((D - refs[int(reverse)]) / se)
    return k, p, refs, ratios


def score(task):
    k, d, p = task
    if 'city' in G:
        T, U = G['city'][p]
        T, U = T[G['indices'][d]], U[G['indices'][d]]
    else:
        a, b = C.PAIRS[p]
        idx = G['indices'][d]
        T = np.stack([G['T'][a, idx], G['T'][b, idx]], axis=1)
        U = np.stack([G['U'][a, idx], G['U'][b, idx]], axis=1)
    return C.row(task, T, U, G['S'], G['solve'], G['multipliers'], G['budget'])


def fit(pool, path):
    assert not path.exists()
    tasks = [(k, p) for k in range(3) for p in range(len(C.PAIRS))]
    results = pool.map(fitone, tasks, chunksize=1)
    ref = {}
    values = [[] for _ in C.FACTORS]
    assert [(k, p) for k, p, _, _ in results] == tasks
    for k, p, ref_pair, ratios in results:
        ref[str(k) + '/' + str(p)] = ref_pair
        values[k].extend(ratios)
    values = [np.array(xs) for xs in values]
    assert all(len(v) > 0 and np.isfinite(v).all() for v in values)
    coeff = [float(np.quantile(v, .95, method='higher')) for v in values]
    obj = dict(factors=C.FACTORS, city_sha=C.CITY_SHA, draws=100, sample_size=500,
               sizes=list(map(len, values)), multipliers=coeff, references=ref,
               draws_sha=hashlib.sha256(G['indices'].astype('<i8').tobytes()).hexdigest(),
               script_sha=C.sha(__file__), core_sha=C.sha(HERE/'core.py'))
    with path.open('x') as f:
        print(C.dump(obj), file=f)
    print('CITY', coeff, obj['sizes'], C.sha(path), flush=True)


def loadfit(path):
    obj = json.loads(path.read_text())
    assert obj['factors'] == list(C.FACTORS) and obj['city_sha'] == C.CITY_SHA
    assert obj['core_sha'] == C.sha(HERE/'core.py') and obj['script_sha'] == C.sha(__file__)
    assert obj['sample_size'] == 500 and obj['draws'] == 100
    assert len(obj['multipliers']) == 3 and np.isfinite(obj['multipliers']).all()
    return obj['multipliers']


def benchmark(pool, args):
    assert not args.out.exists() and 1 <= args.samples <= 135
    # Cover all shifts and pairs before repeating any pair/shift combination.
    tasks = [(p % 3, p // 45, p % 45) for p in range(min(45, args.samples))]
    tasks += [((p + r) % 3, 0, p) for r in (1, 2) for p in range(45)]
    tasks = tasks[:args.samples]
    assert len(tasks) == len(set(tasks)) == args.samples
    start = time.monotonic()
    rows = pool.map(score, tasks, chunksize=1)
    elapsed = time.monotonic() - start
    wall = {}
    total = 0.
    for k, L in enumerate(C.FACTORS):
        group = [r for r in rows if r['k'] == k]
        if not group:
            continue
        wall[str(L)] = {col: float(np.mean([r.get(col, 0.) for r in group]))
                        for col in ['seconds', 'cert_sec', 'pivot_sec', 'full_sec', 'cheap_sec']}
        total += wall[str(L)]['seconds'] * C.DRAWS[k] * len(C.PAIRS)
    obj = dict(population='Cityscapes', calls=len(tasks), budget=G['budget'], times=wall,
               seconds_elapsed=elapsed, approx_cpu_SU=total*2/3600 if len(wall)==3 else None,
               ncpus=args.ncpus, unavailable=sum(r['status'] != 'ok' for r in rows))
    with args.out.open('x') as f:
        print(C.dump(obj), file=f)
    print('CITY_PILOT', C.dump(obj), flush=True)


def replay(pool, args, header):
    assert 0 <= args.shard < args.nshards
    # Keep each draw spread across shards in the same deterministic order.
    tasks = [t for j, t in enumerate(C.tasks()) if j % args.nshards == args.shard]
    expected = set(tasks)
    assert tasks and len(tasks) == len(expected)
    done = set()
    dest = args.out
    side = dest.with_suffix(dest.suffix + '.meta')
    if side.exists():
        assert json.loads(side.read_text()) == header
    else:
        assert not dest.exists()
        with side.open('x') as f:
            print(C.dump(header), file=f)
    if dest.exists():
        with dest.open() as f:
            for line in f:
                assert line.endswith('\n'), "Inspect interrupted final record before resuming"
                r = json.loads(line)
                key = r['k'], r['d'], r['p']
                assert key in expected and key not in done
                done.add(key)
    todo = [t for t in tasks if t not in done]
    print('BDD_SHARD', args.shard, len(done), 'done', len(todo), 'queued', flush=True)
    if not todo:
        raise RuntimeError('This shard is already complete')
    with dest.open('a') as f:
        for j, r in enumerate(pool.imap_unordered(score, todo, chunksize=1)):
            key = r['k'], r['d'], r['p']
            assert key in expected and key not in done
            done.add(key)
            print(C.dump(r), file=f, flush=True)
            if not (j+1) % 250:
                print('COMPLETE_CALLS', len(done), flush=True)
    assert done == expected
    print('FINISHED', len(done), C.sha(dest), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['fit', 'pilot', 'replay'])
    ap.add_argument('--fit', type=Path, default=Path('city_fit.json'))
    ap.add_argument('--input', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--ncpus', type=int, default=int(os.environ.get('PBS_NCPUS', 1)))
    ap.add_argument('--samples', type=int, default=24)
    ap.add_argument('--budget', type=int, choices=[0, 2, 8])
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--freeze', type=Path)
    args = ap.parse_args()
    assert os.environ.get('PBS_JOBID'), 'All full-size runs require a Gadi PBS allocation'
    assert 1 <= args.ncpus <= int(os.environ['PBS_NCPUS'])
    C.dependencies(args.mode != 'fit')
    if args.mode != 'replay':
        G['city'] = dict(C.city(os.environ['CITY_BUNDLE']))
        G['indices'] = np.random.default_rng(20261209).integers(0, 500, (100, 500))
    if args.mode != 'fit':
        assert args.budget is not None and args.out is not None
        G.update(multipliers=loadfit(args.fit), budget=args.budget)
    if args.mode == 'replay':
        assert args.input is not None and args.freeze is not None
        f = json.loads(args.freeze.read_text())
        assert f['budget'] == args.budget and f['city_fit_sha256'] == C.sha(args.fit)
        assert f['candidate'] in ['joint', 'baseline']
        assert f['nshards'] == args.nshards
        T, U, ids, models = C.bdd(args.input)
        assert f['models'] == models
        assert f['ids_sha256'] == hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()
        G.update(T=T, U=U, indices=[C.indices(d, len(ids)) for d in range(500)])
        header = dict(n=len(ids), models=models, data_sha256=C.sha(args.input),
                      fit_sha256=C.sha(args.fit), script_sha256=C.sha(__file__),
                      core_sha256=C.sha(HERE/'core.py'), freeze_sha256=C.sha(args.freeze),
                      candidate=f['candidate'], budget=G['budget'], nshards=args.nshards,
                      shard=args.shard, numpy=np.__version__)
    with mp.get_context('fork').Pool(args.ncpus) as pool:
        if args.mode == 'fit':
            fit(pool, args.fit)
        elif args.mode == 'pilot':
            benchmark(pool, args)
        else:
            replay(pool, args, header)


if __name__ == '__main__':
    main()

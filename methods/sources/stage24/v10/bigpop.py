"""v1.0 run R1 (7 Dec 2026, approved by the author): large-population head-to-head of the reweighting bounds.

For each public ranking (all 45 MUSES and 45 Cityscapes-frame pairs of bundle_public.npz, near-ties included) build a
smoothed population of POP_MULT * N units: unit j copies a benchmark unit s_j and multiplies the class-k counts of both
models (intersections and unions) by exp(SIG Z_jk - SIG^2/2). Truth B_Lambda(P_pop) is the paper's box solver on the
population. From it draw DRAWS i.i.d. samples of the benchmark's own size and compute, at level ALPHA:
  tboot    the paper's bound: solve_box on the sample, bootstrap-t at the fixed weights;
  wald     Wald at the same weights;
  bcwald   Wald after subtracting the bootstrap bias estimate mean(D*) - D_hat;
  linwald  linearised weights (Eq. 6: weight Lambda on the k* units with the smallest influence values), exact lead at
           those weights, Wald;
  lintboot the same linearised weights with the bootstrap-t.
Only summary numbers are written (no counts). Usage:
  python3 -I bigpop.py BUNDLE TAGS(comma) LAMS(comma) DRAWS BOOT NPROC OUT
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixedw as W  # noqa: E402

ALPHA, POP_MULT, SIG = 0.05, 20, 0.5
Z = NormalDist().inv_cdf(1 - ALPHA)


def psi_unit(T, U):
    n = len(T); K = T.shape[2]
    A0, C0, A1, C1 = T[:, 0].sum(0), U[:, 0].sum(0), T[:, 1].sum(0), U[:, 1].sum(0)
    return 100 / K * ((T[:, 0] - A0 / C0 * U[:, 0]) / (C0 / n) - (T[:, 1] - A1 / C1 * U[:, 1]) / (C1 / n)).sum(1)


def lin_weights(T, U, L):
    psi = psi_unit(T, U); o = np.argsort(psi); n = len(psi); S = np.concatenate([[0.0], np.cumsum(psi[o])]); k = np.arange(n + 1)
    kk = int(np.argmin((L * S + (S[-1] - S)) / (L * k + (n - k))))
    q = np.ones(n); q[o[:kk]] = L
    return q


def boot(q, T, U, B, rng):
    D, se = W.lead_se(q, T, U); N = len(q); ds, ts, bad = [], [], 0
    for _ in range(B):
        r = rng.integers(0, N, N); d, s = W.lead_se(q[r], T[r], U[r])
        if np.isfinite(d) and s > 0:
            ds.append(d); ts.append((d - D) / s)
        else:
            bad += 1
    ds, ts = np.array(ds), np.array(ts)
    return dict(est=D, se=se, wald=D - Z * se, tboot=D - np.quantile(ts, 1 - ALPHA) * se,
                bcwald=D - (ds.mean() - D) - Z * se), bad


def one(args):
    tag, i, pair, T, U, lams, draws, B = args
    rng = np.random.default_rng(20261207 + 1000 * (tag == 'cityframe') + i); t0 = time.time(); n = len(T)
    M = POP_MULT * n; s = rng.integers(0, n, M); e = np.exp(SIG * rng.standard_normal((M, T.shape[2])) - SIG ** 2 / 2)
    Tp, Up = T[s] * e[:, None, :], U[s] * e[:, None, :]
    lead_pop, _ = W.lead_se(np.ones(M), Tp, Up)
    truth = {L: W.solve_box(Tp, Up, L, rng)[0] for L in lams}
    rec = {L: {m: [] for m in ('tboot', 'wald', 'bcwald', 'linwald', 'lintboot', 'est', 'linest')} for L in lams}
    bad = 0; undefined = 0
    for _ in range(draws):
        smp = rng.integers(0, M, n); Ts, Us = Tp[smp], Up[smp]
        if (Us.sum(0) <= 0).any():
            undefined += 1; continue
        for L in lams:
            _, q = W.solve_box(Ts, Us, L, rng); r, b = boot(q, Ts, Us, B, rng); bad += b
            ql = lin_weights(Ts, Us, L); rl, b2 = boot(ql, Ts, Us, B, rng); bad += b2
            x = rec[L]
            x['tboot'].append(r['tboot']); x['wald'].append(r['wald']); x['bcwald'].append(r['bcwald']); x['est'].append(r['est'])
            x['linwald'].append(rl['wald']); x['lintboot'].append(rl['tboot']); x['linest'].append(rl['est'])
    out = dict(tag=tag, index=i, pair=pair, n=n, N_pop=M, lead_pop=float(lead_pop), undefined_samples=undefined,
               discarded_resamples=bad, resamples=2 * len(lams) * (draws - undefined) * B, seconds=None, L={})
    for L in lams:
        x = {k: np.array(v) for k, v in rec[L].items()}; tr = truth[L]
        out['L'][f'{L:g}'] = dict(truth=float(tr), **{f'cov_{m}': float((x[m] <= tr).mean()) for m in ('tboot', 'wald', 'bcwald', 'linwald', 'lintboot')},
                                  **{f'pos_{m}': float((x[m] > 0).mean()) for m in ('tboot', 'wald', 'bcwald', 'linwald', 'lintboot')},
                                  **{f'mean_{m}': float(x[m].mean()) for m in ('tboot', 'wald', 'bcwald', 'linwald', 'lintboot', 'est', 'linest')},
                                  agree_linwald=float(((x['linwald'] > 0) == (x['tboot'] > 0)).mean()),
                                  agree_wald=float(((x['wald'] > 0) == (x['tboot'] > 0)).mean()))
    out['seconds'] = round(time.time() - t0, 1)
    return out


def main(bundle, tags, lams, draws, B, nproc, outp):
    z = np.load(bundle); meta = json.loads(str(z['meta'])); jobs = []
    done = set()
    if Path(outp).exists():
        done = {(r['tag'], r['index']) for r in map(json.loads, open(outp))}
    for tag in tags:
        for i, m in enumerate([m for m in meta if m['tag'] == tag]):
            if (tag, i) not in done:
                jobs.append((tag, i, m['pair'], z[m['key'] + '_T'], z[m['key'] + '_U'], lams, draws, B))
    jobs.sort(key=lambda j: -len(j[3]))   # long jobs first
    with mp.get_context('fork').Pool(nproc) as pool:
        for row in pool.imap_unordered(one, jobs, chunksize=1):
            with open(outp, 'a') as fh:
                fh.write(json.dumps(row) + '\n')
            print(row['tag'], row['index'], row['seconds'], {L: round(v['cov_tboot'], 3) for L, v in row['L'].items()}, flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2].split(','), [float(x) for x in a[3].split(',')], int(a[4]), int(a[5]), int(a[6]), a[7])

"""v1.0 run R7 (7 Dec 2026, within the author's approval of new runs): an (A4)-free variant of the reweighting bound.

The paper's bound is LB = D(q_hat) - t* s(q_hat), with q_hat the sample minimiser of the lead and t* the bootstrap-t
quantile at q_hat. Its proof needs (A4): the spread at q_hat is not asymptotically smaller than at a population
minimiser. The variant minimises the studentised objective instead, with c = max(t*, z_{1-alpha}),
    LB_free = min over V in [1, Lambda]^n of  F(V) = D(V; P_n) - c s(V),
starting from q_hat (so LB_free <= LB) and improving by best single-unit moves to 1 or Lambda. At any population
minimiser v~, F(v~) = D(v~; P_n) - t* s(v~) is a pointwise lower bound for B_Lambda, so LB_free <= F(v~) is valid
without (A4), given that the search reaches the minimum of F (the analogue of (A3)).
On the R1 populations (same seeds as bigpop.py), records coverage and positivity of both bounds.
Usage: python3 -I a4free.py BUNDLE TAGS LAMS DRAWS BOOT NPROC OUT
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixedw as W  # noqa: E402
import bigpop as G  # noqa: E402

MAX_SWEEPS = 50


def F(q, T, U, c):
    D, se = W.lead_se(q, T, U)
    return D - c * se


def descend(q, T, U, L, c):
    q = q.copy(); f = F(q, T, U, c)
    for _ in range(MAX_SWEEPS):
        best, arg = f, None
        for i in range(len(q)):
            for v in (1.0, L):
                if q[i] == v:
                    continue
                old = q[i]; q[i] = v; g = F(q, T, U, c); q[i] = old
                if g < best - 1e-12:
                    best, arg = g, (i, v)
        if arg is None:
            break
        q[arg[0]] = arg[1]; f = best
    return f, q


def descend_vec(q, T, U, L, c):
    """vectorised best-improvement search over single-unit moves to 1 or Lambda (same result as descend)."""
    q = q.astype(float).copy(); n, _, K = T.shape; sgn = np.array([1.0, -1.0])
    Tf = T.reshape(n, 2 * K); Uf = U.reshape(n, 2 * K); f = F(q, T, U, c)
    for _ in range(MAX_SWEEPS):
        A = q @ Tf; C = q @ Uf
        cand_v = np.concatenate([np.ones(n), np.full(n, L)]); idx = np.concatenate([np.arange(n), np.arange(n)])
        d = cand_v - q[idx]; keep = np.abs(d) > 1e-12; cand_v, idx, d = cand_v[keep], idx[keep], d[keep]
        A2 = A[None] + d[:, None] * Tf[idx]; C2 = C[None] + d[:, None] * Uf[idx]; R2 = A2 / C2          # (m, 2K)
        s2 = np.repeat(sgn, K)[None]
        D2 = 100 / K * (s2 * R2).sum(1)
        a = s2 / C2; b = s2 * R2 / C2                                                                     # (m, 2K)
        core = (Tf @ a.T - Uf @ b.T) * (100 * n / K)                                                     # (n, m)
        Q = np.repeat(q[:, None], len(idx), 1); Q[idx, np.arange(len(idx))] = cand_v
        psi = Q * core
        se2 = np.sqrt((psi ** 2).sum(0)) / n
        g = D2 - c * se2; j = int(np.argmin(g))
        if g[j] >= f - 1e-12:
            break
        q[idx[j]] = cand_v[j]; f = float(g[j])
    return f, q


def one(args):
    tag, i, pair, T, U, lams, draws, B = args
    rng = np.random.default_rng(20261207 + 1000 * (tag == 'cityframe') + i); t0 = time.time(); n = len(T)
    M = G.POP_MULT * n; s = rng.integers(0, n, M); e = np.exp(G.SIG * rng.standard_normal((M, T.shape[2])) - G.SIG ** 2 / 2)
    Tp, Up = T[s] * e[:, None, :], U[s] * e[:, None, :]
    truth = {L: W.solve_box(Tp, Up, L, rng)[0] for L in lams}
    rec = {L: dict(tboot=[], free=[], moved=[]) for L in lams}
    for _ in range(draws):
        smp = rng.integers(0, M, n); Ts, Us = Tp[smp], Up[smp]
        for L in lams:
            _, q = W.solve_box(Ts, Us, L, rng); r, _ = G.boot(q, Ts, Us, B, rng)
            tq = max((r['est'] - r['tboot']) / r['se'], G.Z)     # c = max(bootstrap-t quantile, normal quantile)
            f, q2 = descend_vec(q, Ts, Us, L, tq)
            rec[L]['tboot'].append(r['tboot']); rec[L]['free'].append(min(f, r['tboot'])); rec[L]['moved'].append(float(np.mean(q2 != q)))
    out = dict(tag=tag, index=i, pair=pair, n=n, L={})
    for L in lams:
        x = {k: np.array(v) for k, v in rec[L].items()}; tr = truth[L]
        out['L'][f'{L:g}'] = dict(truth=float(tr), cov_tboot=float((x['tboot'] <= tr).mean()), cov_free=float((x['free'] <= tr).mean()),
                                  pos_tboot=float((x['tboot'] > 0).mean()), pos_free=float((x['free'] > 0).mean()),
                                  mean_gap=float((x['tboot'] - x['free']).mean()), moved=float(x['moved'].mean()))
    out['seconds'] = round(time.time() - t0, 1)
    return out


def main(bundle, tags, lams, draws, B, nproc, outp):
    z = np.load(bundle); meta = json.loads(str(z['meta'])); jobs = []
    done = {(r['tag'], r['index']) for r in map(json.loads, open(outp))} if Path(outp).exists() else set()
    for tag in tags:
        for i, m in enumerate([m for m in meta if m['tag'] == tag]):
            if (tag, i) not in done:
                jobs.append((tag, i, m['pair'], z[m['key'] + '_T'], z[m['key'] + '_U'], lams, draws, B))
    jobs.sort(key=lambda j: -len(j[3]))
    with mp.get_context('fork').Pool(nproc) as pool:
        for row in pool.imap_unordered(one, jobs, chunksize=1):
            with open(outp, 'a') as fh:
                fh.write(json.dumps(row) + '\n')
            print(row['tag'], row['index'], row['seconds'], {L: (round(v['cov_tboot'], 3), round(v['cov_free'], 3)) for L, v in row['L'].items()}, flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2].split(','), [float(x) for x in a[3].split(',')], int(a[4]), int(a[5]), int(a[6]), a[7])

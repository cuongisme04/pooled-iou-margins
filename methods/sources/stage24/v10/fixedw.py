"""Phase 3 (6 Dec 2026): plug-in minimiser + fixed-weight studentised bootstrap (after THEOREMS_CHECK.md).

Idea (Theorem 1 of THEOREMS.md, step 3, without the union): if the sample minimiser q_hat satisfies
D(q_hat; P_n) <= D(q*; P_n), then any valid one-sided lower bound for the lead at FIXED weights, evaluated at
q_hat, is a valid lower bound for the minimum, provided the plug-in spread at q_hat is not smaller than at q*
(one-sided condition). At fixed weights the lead is a smooth function of means, so the bootstrap-t has
second-order accuracy (corrects bias and skewness). No resample is re-optimised.

Box target: q_hat = best of a cold local search and STARTS random starts, each polished; lower bounds at fixed q_hat:
  wald  D_hat - z SE,   tboot  D_hat - Q_{1-a}(t*) SE  with t* = (D* - D_hat)/SE*,   basic  2 D_hat - Q_{1-a}(D*),
  pctf  Q_a(D*).  SE is the delta-method (influence-function) standard error.
Removal target: the sample problem is solved with LOOSENED constraints so that the population worst rule is
feasible in the sample with probability >= 1 - beta: budget f + z_b sd_s, floors kappa - z_b sd_k, with z_b the
Bonferroni normal quantile over the 1 + |K| constraints and sd from the plug-in rule at the nominal constraints;
the same four bounds are then computed at the fixed loosened rule, at level alpha - beta.
Usage:
  python3 -I fixedw.py box     bundle BUNDLE TAG N DRAWS BOOT NPROC OUT        (all pairs of TAG; N=0 means G)
  python3 -I fixedw.py box     ade COUNTS PIDX_LIST N DRAWS BOOT NPROC OUT
  python3 -I fixedw.py removal bundle BUNDLE TAG:KAPPA N DRAWS BOOT NPROC OUT
  python3 -I fixedw.py removal ade COUNTS PIDX_LIST:KAPPA N DRAWS BOOT NPROC OUT
"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ade_m1 as A  # noqa: E402
import box  # noqa: E402
import box_cov as C  # noqa: E402

ALPHA, BETA, F = 0.05, 0.01, 0.2
STARTS = int(os.environ.get('P3_STARTS', '4'))
POL = int(os.environ.get('P2_POLISH', '50'))


def lead_se(w, T, U):
    """Weighted lead and its delta-method SE (units i.i.d.; w = per-unit weights)."""
    A0 = w @ T[:, 0]; C0 = w @ U[:, 0]; A1 = w @ T[:, 1]; C1 = w @ U[:, 1]; K = T.shape[2]; n = len(w)
    R0, R1 = A0 / C0, A1 / C1
    D = 100 / K * float(np.sum(R0 - R1))
    psi = 100 / K * ((w[:, None] * (T[:, 0] - R0 * U[:, 0])) / (C0 / n) - (w[:, None] * (T[:, 1] - R1 * U[:, 1])) / (C1 / n)).sum(1)
    return D, float(np.sqrt(np.sum(psi ** 2)) / n)


def bounds_fixed(w, T, U, B, rng, level):
    D, se = lead_se(w, T, U); N = len(w); ds, ts = [], []
    for _ in range(B):
        r = rng.integers(0, N, N); d, s = lead_se(w[r], T[r], U[r])
        if np.isfinite(d) and s > 0:
            ds.append(d); ts.append((d - D) / s)
    ds, ts = np.array(ds), np.array(ts); z = NormalDist().inv_cdf(1 - level)
    return dict(est=D, se=se, wald=D - z * se, tboot=D - np.quantile(ts, 1 - level) * se,
                basic=2 * D - np.quantile(ds, 1 - level), pctf=np.quantile(ds, level))


def solve_box(T, U, L, rng):
    v, q = box.best_flip(T, U, L); v, q = box.polish(T, U, L, q, POL) if POL else (v, q)
    for _ in range(STARTS):
        v2, q2 = box.best_flip(T, U, L, np.where(rng.random(len(T)) < 0.4, L, 1.0))
        v2, q2 = box.polish(T, U, L, q2, max(POL, 20))
        if v2 < v:
            v, q = v2, q2
    return v, q


def greedy_set(T, U, Gt, n, f, floor_frac):
    Ts, Us, Gs = T.sum(0), U.sum(0), Gt.sum(0); floor = floor_frac * Gs; budget = f * n.sum(); spent = 0.0
    alive = np.ones(len(n), bool); Tr, Ur, Gr = Ts.copy(), Us.copy(), Gs.copy(); cur = float(A.lead(Tr, Ur)); rem = []
    while True:
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        Tn = Tr[None] - T[idx]; Un = Ur[None] - U[idx]; Gn = Gr[None] - Gt[idx]
        ok = (Gn > 0).all(1) & (Gn >= floor - 1e-9).all(1) & (Un > 0).all((1, 2)) & (spent + n[idx] <= budget + 1e-9)
        if not ok.any():
            break
        with np.errstate(divide='ignore', invalid='ignore'):
            v = A.lead(Tn, Un)
        rate = np.where(ok, (v - cur) / n[idx], np.inf); j = int(np.argmin(rate))
        if rate[j] >= 0:
            break
        g = idx[j]; Tr, Ur, Gr = Tn[j], Un[j], Gn[j]; cur = float(v[j]); spent += n[g]; alive[g] = False; rem.append(g)
    return np.array(rem, int)


def draw_box(args):
    T, U, B, seed = args
    rng = np.random.default_rng(seed); out = []
    for L in C.LAMS:
        v, q = solve_box(T, U, L, rng)
        b = bounds_fixed(q, T, U, B, rng, ALPHA); b['solver'] = v; out.append(b)
    return out


def draw_removal(args):
    T, U, Gt, n, kappa, B, seed = args
    rng = np.random.default_rng(seed); K = Gt.shape[1]; N = len(n)
    S0 = greedy_set(T, U, Gt, n, F, np.full(K, kappa)); ind = np.zeros(N); ind[S0] = 1.0
    s = (n * ind).sum() / n.sum(); sd_s = np.sqrt(((n * (ind - s)) ** 2).sum()) / n.sum()
    kept = 1 - ind; Lk = np.maximum(Gt.sum(0), 1e-12); rk = (Gt * kept[:, None]).sum(0) / Lk
    sd_k = np.sqrt(((Gt * (kept[:, None] - rk[None])) ** 2).sum(0)) / Lk
    zb = NormalDist().inv_cdf(1 - BETA / (1 + K))
    S = greedy_set(T, U, Gt, n, F + zb * sd_s, np.maximum(kappa - zb * sd_k, 0.0))
    w = np.ones(N); w[S] = 0.0
    b = bounds_fixed(w, T, U, B, rng, ALPHA - BETA); b['slack_budget'] = float(zb * sd_s); b['removed_share'] = float((n * (1 - w)).sum() / n.sum())
    w0 = np.ones(N); w0[S0] = 0.0
    b0 = bounds_fixed(w0, T, U, B, rng, ALPHA)                     # unloosened comparison
    return dict(loose=b, nominal=b0)


def cells(src_kind, src, sel):
    if src_kind == 'bundle':
        z = np.load(src)
        for i, m in enumerate([m for m in json.loads(str(z['meta'])) if m['tag'] == sel]):
            k = m['key']; yield sel, i, m['pair'], z[k + '_T'], z[k + '_U'], z[k + '_Gt'], z[k + '_n']
    else:
        M, pairs = A.load(src)
        for p in map(int, sel.split('+')):
            a, b, T, U, Gt = A.arrays(M, *pairs[p]); yield 'ade', p, [a, b], T, U, Gt, np.ones(len(T))


def main(target, src_kind, src, sel, N, draws, B, nproc, out):
    kappa = None
    if target == 'removal':
        sel, kappa = sel.split(':'); kappa = float(kappa)
    for tag, i, pair, T, U, Gt, n in cells(src_kind, src, sel):
        G = len(n); K = Gt.shape[1]; t0 = time.time(); Nn = N or G
        rng = np.random.default_rng(20261215 + 100 * i + 7 * Nn); jobs = []; tries = 0
        while len(jobs) < draws and tries < 20 * draws:
            tries += 1; keep = rng.integers(0, G, Nn)
            if (Gt[keep].sum(0) <= 0).any():
                continue
            seed = int(rng.integers(1 << 31))
            jobs.append((T[keep], U[keep], B, seed) if target == 'box' else (T[keep], U[keep], Gt[keep], n[keep], kappa, B, seed))
        with mp.get_context('fork').Pool(nproc) as pool:
            res = pool.map(draw_box if target == 'box' else draw_removal, jobs, chunksize=1)
        row = dict(target=target, tag=tag, pair=pair, pair_index=i, G=G, n=Nn, draws=len(res), boot=B, skipped=tries - len(jobs),
                   seconds=round(time.time() - t0, 1))
        meths = ('wald', 'tboot', 'basic', 'pctf')
        if target == 'box':
            pop = np.array([solve_box(T, U, L, np.random.default_rng(1))[0] for L in C.LAMS])
            row.update(lams=C.LAMS.tolist(), B_pop=pop.tolist())
            for m in meths:
                v = np.array([[b[m] for b in r] for r in res])
                row[f'cover_{m}'] = (v <= pop[None]).mean(0).tolist(); row[f'pos_{m}'] = (v > 0).mean(0).tolist()
                row[f'mean_lb_{m}'] = v.mean(0).tolist()
                lam_lb = np.array([C.lam_lb(x) for x in v]); ls = C.lam_star(pop)
                row[f'cover_lamLB_{m}'] = float((lam_lb < ls).mean()); row[f'median_lamLB_{m}'] = float(np.median(lam_lb))
            row['lam_star'] = None if not np.isfinite(C.lam_star(pop)) else C.lam_star(pop)
            est = np.array([[b['est'] for b in r] for r in res]); row['bias'] = (est.mean(0) - pop).tolist(); row['sd'] = est.std(0).tolist()
        else:
            W = A.greedy(T, U, Gt, n, F, np.full(K, kappa)); row.update(kappa=kappa, W_pop=W)
            for part in ('loose', 'nominal'):
                for m in meths:
                    v = np.array([r[part][m] for r in res])
                    row[f'cover_{part}_{m}'] = float((v <= W).mean()); row[f'pos_{part}_{m}'] = float((v > 0).mean())
                    row[f'mean_lb_{part}_{m}'] = float(v.mean())
            row['mean_slack_budget'] = float(np.mean([r['loose']['slack_budget'] for r in res]))
        with open(out, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        print(target, tag, i, pair, Nn, row['seconds'], flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], a[4], int(a[5]), int(a[6]), int(a[7]), int(a[8]), a[9])

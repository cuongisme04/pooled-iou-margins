"""Phase 2 (5 Dec 2026): coverage of the box-reweighting lower bound and of the reweighting threshold.

Population = the benchmark's units (their empirical distribution). Each draw is, by default (P2_DESIGN=iid), an
i.i.d. sample of G units with replacement, which matches the bootstrap's theory; P2_DESIGN=half gives the earlier
design (half the units without replacement), whose finite-population effect makes bootstrap bounds too wide
(found by the independent check, 5 Dec 2026). Minima are polished by projected gradient (P2_POLISH iterations)
because the minimum need not lie at a vertex. On each draw:
  B_hat(Lambda) by local search (box.best_flip) for every Lambda in LAMS;
  BOOT group-bootstrap resamples of the kept units, each solved the same way;
  pct LB(Lambda) = 5% quantile of resample minima (Zhao-type union percentile bound);
  basic LB(Lambda) = 2 B_hat - 95% quantile (comparison only);
  bshift LB(Lambda) = pct - b_hat, b_hat = max(0, mean over resamples of the lead at the sample's own worst
    weights held fixed - B_hat): a bootstrap estimate of the upward curvature bias of the lead at a fixed
    minimiser (random tilt shares raise a function near its minimum), added 5 Dec 2026 after diagnosis.
Reweighting threshold Lambda* = smallest grid Lambda with B(Lambda) <= 0 (population). Its lower bound:
largest grid Lambda at which the running minimum of LB stays > 0 (1.0 if none). Coverage of Lambda_LB is
P(Lambda_LB < Lambda*); pointwise coverage of LB at Lambda* implies it (same inversion as rb_bound.py).
Usage:
  python3 -I box_cov.py bundle BUNDLE TAG OUT.jsonl DRAWS BOOT NPROC
  python3 -I box_cov.py ade COUNTS_DIR PIDX_LIST OUT.jsonl DRAWS BOOT NPROC     (PIDX_LIST like 0+5+9)
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box  # noqa: E402

import os
LAMS = np.array([float(x) for x in os.environ.get('P2_LAMS', '1.1,1.25,1.5,2,2.5,3,4,5,7,10').split(',')])
DESIGN = os.environ.get('P2_DESIGN', 'iid')      # iid: n = G units drawn with replacement (matches bootstrap theory); half: old design
POLISH = int(os.environ.get('P2_POLISH', '50'))   # projected-gradient iterations after the vertex search (0 = none)


def solve(T, U, L):
    v, q = box.best_flip(T, U, L)
    if POLISH > 0:
        v, q = box.polish(T, U, L, q, iters=POLISH)
    return v, q


def curve_q(T, U):
    """B(Lambda) on LAMS with the minimising weights."""
    vals, qs = [], []
    for L in LAMS:
        v, q = solve(T, U, L); vals.append(v); qs.append(q)
    return np.array(vals), qs


def wlead(q, T, U):
    return float(box.lead(np.tensordot(q, T, 1), np.tensordot(q, U, 1)))


def curve(T, U):
    return np.array([solve(T, U, L)[0] for L in LAMS])


def lam_lb(lb):
    env = np.minimum.accumulate(lb); pos = np.flatnonzero(env > 0)
    return float(LAMS[pos[-1]]) if len(pos) else 1.0


def lam_star(B):
    hit = np.flatnonzero(B <= 0)
    return float(LAMS[hit[0]]) if len(hit) else np.inf


def one_draw(args):
    T, U, Gt, B, seed = args
    rng = np.random.default_rng(seed); N = len(T); w, qs = curve_q(T, U); bs = []; fx = []; tried = 0
    while len(bs) < B and tried < 3 * B:
        tried += 1; r = rng.integers(0, N, N)
        if (Gt[r].sum(0) <= 0).any():
            continue
        bs.append(curve(T[r], U[r]))
        fx.append([wlead(q[r], T[r], U[r]) for q in qs])       # lead at the sample's own worst weights, held fixed
    bs = np.array(bs); fx = np.array(fx)
    bhat = np.maximum(fx.mean(0) - w, 0.0)                      # bootstrap estimate of the curvature (tilt) bias
    pct = np.quantile(bs, 0.05, axis=0)
    return w, pct, 2 * w - np.quantile(bs, 0.95, axis=0), pct - bhat, pct - 2 * bhat


def run_cell(T, U, Gt, draws, B, nproc, seed):
    G = len(T); pop = curve(T, U); ls = lam_star(pop)
    rng = np.random.default_rng(seed); jobs = []; tries = 0
    while len(jobs) < draws and tries < 5 * draws:
        tries += 1
        keep = rng.integers(0, G, G) if DESIGN == 'iid' else np.sort(rng.choice(G, G // 2, replace=False))
        if (Gt[keep].sum(0) <= 0).any():
            continue
        jobs.append((T[keep], U[keep], Gt[keep], B, int(rng.integers(1 << 31))))
    drawlog = os.environ.get('P2_DRAWLOG')
    with Pool(nproc) as pool:
        if drawlog:                                   # save each draw as it finishes (survives a walltime kill)
            res = []
            for r in pool.imap_unordered(one_draw, jobs, chunksize=1):
                res.append(r)
                with open(drawlog, 'a') as fh:
                    fh.write(json.dumps(dict(pop=pop.tolist(), lam_star=None if not np.isfinite(ls) else ls,
                                             est=r[0].tolist(), pct=r[1].tolist(), basic=r[2].tolist(),
                                             bshift=r[3].tolist(), bshift2=r[4].tolist())) + '\n')
        else:
            res = pool.map(one_draw, jobs, chunksize=1)
    est = np.array([r[0] for r in res]); pct = np.array([r[1] for r in res]); bas = np.array([r[2] for r in res]); bsh = np.array([r[3] for r in res]); bsh2 = np.array([r[4] for r in res])
    row = dict(G=G, D=float(box.lead(T.sum(0), U.sum(0))), lams=LAMS.tolist(), B_pop=pop.tolist(),
               lam_star=None if not np.isfinite(ls) else ls, draws=len(res),
               bias=(est.mean(0) - pop).tolist(), sd=est.std(0).tolist(),
               cover_pct=(pct <= pop[None]).mean(0).tolist(), cover_basic=(bas <= pop[None]).mean(0).tolist(),
               mean_lb_pct=pct.mean(0).tolist(), pos_pct=(pct > 0).mean(0).tolist(),
               cover_bshift=(bsh <= pop[None]).mean(0).tolist(), mean_lb_bshift=bsh.mean(0).tolist(), pos_bshift=(bsh > 0).mean(0).tolist(),
               cover_bshift2=(bsh2 <= pop[None]).mean(0).tolist(), mean_lb_bshift2=bsh2.mean(0).tolist(), pos_bshift2=(bsh2 > 0).mean(0).tolist(),
               design=DESIGN, polish=POLISH)
    lp = np.array([lam_lb(x) for x in pct]); lb_ = np.array([lam_lb(x) for x in bas]); lbs = np.array([lam_lb(x) for x in bsh]); lbs2 = np.array([lam_lb(x) for x in bsh2])
    row.update(cover_lamLB_pct=float((lp < ls).mean()), cover_lamLB_basic=float((lb_ < ls).mean()),
               mean_lamLB_pct=float(lp.mean()), median_lamLB_pct=float(np.median(lp)),
               cover_lamLB_bshift=float((lbs < ls).mean()), median_lamLB_bshift=float(np.median(lbs)),
               cover_lamLB_bshift2=float((lbs2 < ls).mean()), median_lamLB_bshift2=float(np.median(lbs2)))
    return row


def main():
    a = sys.argv; kind, src, sel, out, draws, B, nproc = a[1], a[2], a[3], a[4], int(a[5]), int(a[6]), int(a[7])
    cells = []
    if kind == 'bundle':
        z = np.load(src)
        for m in json.loads(str(z['meta'])):
            if m['tag'] == sel:
                k = m['key']; cells.append((m['tag'], m['pair'], z[k + '_T'], z[k + '_U'], z[k + '_Gt']))
    else:
        import ade_m1
        M, pairs = ade_m1.load(src)
        for p in map(int, sel.split('+')):
            x, y, T, U, Gt = ade_m1.arrays(M, *pairs[p]); cells.append(('ade', [x, y], T, U, Gt))
    for i, (tag, pair, T, U, Gt) in enumerate(cells):
        t0 = time.time()
        row = run_cell(T, U, Gt, draws, B, nproc, 20261211 + i + (0 if kind == 'bundle' else 1000))
        row.update(tag=tag, pair=pair, seconds=round(time.time() - t0, 1))
        with open(out, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        print(tag, i, pair, row['seconds'], flush=True)


if __name__ == '__main__':
    main()

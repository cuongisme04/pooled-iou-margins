"""Phase 2 (5 Dec 2026): M1 coverage on ADE20K, self-contained (numpy only) for a Gadi CPU node.

Same design and methods as m1_repair.py + m1_slack.py (phase2_2026-12-05/), adapted to the ADE20K
count files (npz with model_id, ids, tp, pred, truth; 2,000 images x 150 classes; units = images).
Models are those within 1.0 pp of their published mIoU (as in ade20k_study/trace_ade.py); pairs are
all pairs of those models, oriented so model 0 leads on the full set.

For one (pair, kappa) the script draws DRAWS half-samples of the 2,000 images (in parallel over
NPROC worker processes) and on each forms one-sided 95% lower bounds for the fractional-greedy
worst-case lead W_{f,kappa} at f = 0.2:
  pct, basic, bcn (bias-corrected normal), moon2 (m = n/2), ndm (numerical delta, eps = n^-1/3),
  slack (budget and floor loosened by z sqrt(var), z = 2.326, 0.04 quantile).
Usage:
  python3 -I ade_m1.py COUNTS_DIR OUT.json PAIR_INDEX KAPPA DRAWS BOOT NPROC
  python3 -I ade_m1.py COUNTS_DIR --list            (print the pairs)
  python3 -I ade_m1.py COUNTS_DIR --time            (time one greedy on a half-sample)
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PUBLISHED = {'segformer-b0': 37.4, 'segformer-b1': 42.2, 'segformer-b2': 46.5, 'segformer-b3': 49.4, 'segformer-b4': 50.3,
             'segformer-b5': 51.0, 'mask2former-swin-tiny': 47.7, 'mask2former-swin-small': 51.3,
             'mask2former-swin-large': 56.1, 'oneformer_ade20k_swin_large': 57.0}
F, Z, QS = 0.2, 2.326, 0.04
MINIMG = 20      # phase 2 ADE20K estimand: classes present in >= MINIMG of the 2,000 images (frequent-class mIoU)
import os
DESIGN = os.environ.get('P2_DESIGN', 'iid')   # iid: G units with replacement; half: half the units without replacement
LITE = os.environ.get('P2_LITE', '1') == '1'      # skip moon2 and ndm on ADE20K (cost); pct, basic, bcn and slack remain


def short(mid):
    return next(k for k in PUBLISHED if k in mid)


def neighbours(pairs):
    """Indices of pairs adjacent in the published-score order used by load()."""
    order = []
    for a, b in pairs:
        for x in (a, b):
            if x not in order:
                order.append(x)
    return [i for i, (a, b) in enumerate(pairs) if abs(order.index(a) - order.index(b)) == 1]


def load(counts):
    M = {}
    for f in sorted(Path(counts).glob('*.npz')):
        z = np.load(f)
        M[short(str(z['model_id']))] = dict(tp=z['tp'].astype(float), pred=z['pred'].astype(float), truth=z['truth'].astype(float))
    score = {k: 100 * float(np.mean(m['tp'].sum(0) / (m['pred'] + m['truth'] - m['tp']).sum(0))) for k, m in M.items()}
    Q = sorted([k for k in M if abs(score[k] - PUBLISHED[k]) <= 1.0], key=lambda k: score[k])
    return M, [(a, b) for i, a in enumerate(Q) for b in Q[i + 1:]]


def arrays(M, a, b):
    A, B = M[a], M[b]
    T = np.stack([A['tp'], B['tp']], 1); U = np.stack([A['pred'] + A['truth'] - A['tp'], B['pred'] + B['truth'] - B['tp']], 1)
    Gt = A['truth'].copy()
    keep = np.flatnonzero((Gt > 0).sum(0) >= MINIMG)
    T, U, Gt = T[:, :, keep], U[:, :, keep], Gt[:, keep]
    Ts, Us = T.sum(0), U.sum(0)
    if np.mean(Ts[0] / Us[0] - Ts[1] / Us[1]) < 0:
        T, U, a, b = T[:, ::-1], U[:, ::-1], b, a
    return a, b, T, U, Gt


def lead(Tx, Ux):
    return 100 * np.mean(Tx[..., 0, :] / Ux[..., 0, :] - Tx[..., 1, :] / Ux[..., 1, :], axis=-1)


def greedy(T, U, Gt, n, budget_frac, floor_frac):
    """Fractional greedy (as scouting frac_greedy) with removal budget share and per-class label floor."""
    Ts, Us, Gs = T.sum(0), U.sum(0), Gt.sum(0); floor = floor_frac * Gs
    budget = budget_frac * n.sum(); spent = 0.0; alive = np.ones(len(n), bool)
    Tr, Ur, Gr = Ts.copy(), Us.copy(), Gs.copy(); cur = float(lead(Tr, Ur))
    while spent < budget - 1e-9:
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        Tn = Tr[None] - T[idx]; Un = Ur[None] - U[idx]; Gn = Gr[None] - Gt[idx]
        ok = (Gn > 0).all(1) & (Gn >= floor - 1e-9).all(1) & (Un > 0).all((1, 2))
        if not ok.any():
            break
        with np.errstate(divide='ignore', invalid='ignore'):
            v = lead(Tn, Un)
        rate = np.where(ok, (v - cur) / n[idx], np.inf); j = int(np.argmin(rate))
        if rate[j] >= 0:
            break
        g = idx[j]
        if spent + n[g] <= budget + 1e-9:
            Tr, Ur, Gr = Tn[j], Un[j], Gn[j]; cur = float(v[j]); spent += n[g]; alive[g] = False
        else:
            a = (budget - spent) / n[g]; cur = float(lead(Tr - a * T[g], Ur - a * U[g])); break
    return cur


def slacks(Gt, n, kappa):
    geff = n.sum() ** 2 / (n ** 2).sum()
    dk = Z * np.sqrt(kappa * (1 - kappa) * (Gt ** 2).sum(0)) / np.maximum(Gt.sum(0), 1e-12)
    return F + Z * np.sqrt(F * (1 - F) / geff), np.maximum(kappa - dk, 0.0)


def one_draw(args):
    T, U, Gt, n, kappa, B, seed = args
    rng = np.random.default_rng(seed); N = len(n); K = Gt.shape[1]; fl = np.full(K, kappa)
    g = lambda r, bf=F, ff=fl: greedy(T[r], U[r], Gt[r], n[r], bf, ff)
    allr = np.arange(N); w = g(allr)

    def boots(m, slack=False):
        out = []; tried = 0
        while len(out) < B and tried < 3 * B:
            tried += 1; r = rng.integers(0, N, m)
            if (Gt[r].sum(0) <= 0).any():
                continue
            if slack:
                bf, ff = slacks(Gt[r], n[r], kappa); out.append(g(r, bf, ff))
            else:
                out.append(g(r))
        return np.array(out)
    full = boots(N); m = N // 2; slk = boots(N, slack=True)
    sub = np.array([]) if LITE else boots(m)
    if len(full) < B // 2 or len(slk) < B // 2:
        return w, None
    eps = N ** (-1 / 3); nd = []
    for _ in range(0 if LITE else B):
        wt = 1 + eps * (rng.multinomial(N, np.full(N, 1 / N)) - 1.0)
        nd.append((greedy(T * wt[:, None, None], U * wt[:, None, None], Gt * wt[:, None], n * wt, F, fl) - w) / eps)
    lb = dict(pct=np.quantile(full, 0.05), basic=2 * w - np.quantile(full, 0.95), bcn=2 * w - full.mean() - 1.645 * full.std(ddof=1),
              slack=np.quantile(slk, QS))
    if not LITE:
        lb.update(moon2=w - np.sqrt(m / N) * np.quantile(sub - w, 0.95), ndm=w - np.quantile(nd, 0.95))
    return w, {k: float(v) for k, v in lb.items()}


def main(counts, out, pidx, kappa, draws, B, nproc):
    M, pairs = load(counts); a, b, T, U, Gt = arrays(M, *pairs[pidx]); G = len(T); n = np.ones(G); K = Gt.shape[1]
    t0 = time.time(); W_pop = greedy(T, U, Gt, n, F, np.full(K, kappa)); D = float(lead(T.sum(0), U.sum(0)))
    rng = np.random.default_rng(20261209 + 1000 * pidx + int(100 * kappa)); jobs = []
    while len(jobs) < draws:
        keep = rng.integers(0, G, G) if DESIGN == 'iid' else np.sort(rng.choice(G, G // 2, replace=False))
        if (Gt[keep].sum(0) <= 0).any():
            continue
        jobs.append((T[keep], U[keep], Gt[keep], n[keep], kappa, B, int(rng.integers(1 << 31))))
    with Pool(nproc) as pool:
        res = pool.map(one_draw, jobs, chunksize=1)
    failed = sum(r[1] is None for r in res); res = [r for r in res if r[1] is not None]
    ests = np.array([r[0] for r in res])
    row = dict(design=DESIGN, dataset='ade20k_val/images', classes=f'present in >= {MINIMG} images ({K})', pair=[a, b], kappa=kappa, G=G, W_pop=W_pop, D_pop=D,
               draws=len(res), failed_draws=failed,
               bias=float(ests.mean() - W_pop), sd_est=float(ests.std()), seconds=round(time.time() - t0, 1))
    for k in res[0][1]:
        v = np.array([r[1][k] for r in res])
        row[f'cover_{k}'] = float((v <= W_pop).mean()); row[f'mean_lb_{k}'] = float(v.mean()); row[f'pos_{k}'] = float((v > 0).mean())
    Path(out).write_text(json.dumps(row, indent=1) + '\n'); print(json.dumps(row), flush=True)


if __name__ == '__main__':
    a = sys.argv
    if a[2] == '--list':
        _, pairs = load(a[1]); [print(i, p) for i, p in enumerate(pairs)]
    elif a[2] == '--time':
        M, pairs = load(a[1]); _, _, T, U, Gt = arrays(M, *pairs[0]); h = np.arange(0, len(T), 2)
        for kappa in (0.0, 0.8):
            t0 = time.time(); greedy(T[h], U[h], Gt[h], np.ones(len(h)), F, np.full(Gt.shape[1], kappa))
            print(f'kappa {kappa}: one half-sample greedy {time.time() - t0:.2f} s')
    else:
        main(a[1], a[2], int(a[3]), float(a[4]), int(a[5]), int(a[6]), int(a[7]))

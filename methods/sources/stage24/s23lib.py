"""Stages 2 and 3 of the v1.1 revision (10 Dec 2026): shared code.

The v1.0 scripts are imported unchanged. LB° is searched with S6 (amendment A1: S4 plus the four perturbation starts
of S2 and the two deterministic starts of S5). Every v1.0 random stream is consumed exactly as v1.0 consumed it, so the
lead, z and the fixed-weight bound at v1.0's level reproduce v1.0; the S6 starts use their own seeds
default_rng([20261210, *seed_key, 2 or 3]) (search.py), with seed_key fixed per study from the ranking index.

Two ways to run S6:
  s6()                 the whole search in one call (search.search('S6')),
  s6_prepare()/s6_start()/s6_combine()   the same computation split into a preparation (S0, S1 and the 36 start
                       points) and one task per start, so that long ADE20K cases can be spread over many cores.
s6_combine(prepare, starts) == s6() exactly (checked in check_split.py).
"""
import os
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = Path(os.environ.get('STAGE1_SCRIPTS', HERE.parents[3] / 'reproducibility/inference/scripts'))
S1DIR = Path(os.environ.get('STAGE1_DIR', HERE.parents[0] / 'stage1'))
sys.path.insert(0, str(SCRIPTS)); sys.path.insert(0, str(S1DIR))
import fixedw as W  # noqa: E402
import bigpop as G  # noqa: E402
import a4free as A  # noqa: E402
import fastsearch as FS  # noqa: E402
import search as SE  # noqa: E402

LAMS10 = [1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]


def zq(a):
    return NormalDist().inv_cdf(1 - a)


def boot_ts(q, T, U, B, rng):
    """bigpop.boot's resampling with the same rng calls; returns D, s and the studentised statistics."""
    D, se = W.lead_se(q, T, U); N = len(q); ts = []
    for _ in range(B):
        r = rng.integers(0, N, N); d, s = W.lead_se(q[r], T[r], U[r])
        if np.isfinite(d) and s > 0:
            ts.append((d - D) / s)
    return float(D), float(se), np.array(ts)


def level_quantities(D, se, ts, a):
    """v1.0 arithmetic: tboot = D - Q_{1-a}(t*) s; c = max((D - tboot)/s, z_{1-a}); wald = D - z s."""
    tb = D - np.quantile(ts, 1 - a) * se; z = zq(a)
    return dict(tboot=float(tb), c=float(max((D - tb) / se, z)), wald=float(D - z * se), tq=float((D - tb) / se))


def s0(T, U, L, c, q):
    """v1.0 search (a4free.descend_vec, 50 sweeps), via the stage 1 implementation (identical in 1,139 cases)."""
    return SE.search('S0', T, U, L, c, q, (0, 0, 0))[0]


def s6(T, U, L, c, q, key):
    v, w, t = SE.search('S6', T, U, L, c, q, key)
    return v, t


# ---- split form of S6 ------------------------------------------------------------------------------------------
def s6_prepare(T, U, L, c, q, key):
    """S0, S1 and the 36 start points of S6, in the order search.search('S6') uses them."""
    ob = FS.Obj(T, U, L, c)
    f0, w0, i0 = ob.descend(q, 50); v0 = float(A.F(w0, T, U, c))
    if i0['capped']:
        f1, w1, _ = ob.descend(w0, FS.UNCAPPED)
    else:
        f1, w1 = f0, w0
    f1, w1, _ = ob.polish(w1); v1 = float(A.F(w1, T, U, c))
    starts = []
    rng = np.random.default_rng([20261210, *key, 2]); starts += [ob.perturb(w1, rng) for _ in range(4)]
    rng = np.random.default_rng([20261210, *key, 3]); starts += [ob.random_vertex(rng, (0.15, 0.35, 0.5)[s % 3]) for s in range(30)]
    starts += [G.lin_weights(T, U, L), ob.gradient_path()[0]]
    return dict(v0=v0, v1=v1, starts=starts)


def s6_start(T, U, L, c, x):
    ob = FS.Obj(T, U, L, c); f, w, _ = ob.descend_polish(x)
    assert w.min() >= 1.0 and w.max() <= L
    return float(A.F(w, T, U, c))


def s6_combine(v1, start_values):
    """search.search keeps the first strict minimum; the value is the minimum either way."""
    return float(min([v1] + list(start_values)))

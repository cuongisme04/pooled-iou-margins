"""Standalone form of each stage 1 candidate (S0 to S5), with the same seeds and the same arithmetic as run_cases.case,
for the small cases, the timing slices and later stages. search() returns the lowest F_c re-evaluated with a4free.F,
the weights that give it, and the single-process seconds of the search (re-evaluation excluded).
seed_key = (bench_id, ranking index, lambda index): the random numbers of S2, S3 and S4 come from
default_rng([20261210, *seed_key, 2 or 3]), as in run_cases.py.
"""
import sys
import time
from pathlib import Path
import os

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = Path(os.environ.get('STAGE1_SCRIPTS', HERE.parents[3] / 'reproducibility/inference/scripts'))
sys.path.insert(0, str(SCRIPTS)); sys.path.insert(0, str(HERE))
import a4free as A  # noqa: E402
import bigpop as G  # noqa: E402
import fastsearch as FS  # noqa: E402

ORDER = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6']   # S6: amendment A1 (S4 + the starts of S2 and S5)


def search(name, T, U, L, c, q, seed_key, seed_set=0):
    """seed_set = 0: the stage 1 seeds. seed_set = k > 0 (diagnostic D1): S2/S3/S4 seeds get k appended."""
    assert name in ORDER
    tail = () if seed_set == 0 else (seed_set,)
    ob = FS.Obj(T, U, L, c); el = 0.0; best = [np.inf, None]

    def keep(f, w):
        assert w.min() >= 1.0 and w.max() <= L
        v = float(A.F(w, T, U, c))
        if v < best[0]:
            best[0], best[1] = v, w.copy()

    t0 = time.perf_counter(); f0, w0, i0 = ob.descend(q, 50); el += time.perf_counter() - t0; keep(f0, w0)
    if name == 'S0':
        return best[0], best[1], el
    t0 = time.perf_counter()
    if i0['capped']:
        f1, w1, _ = ob.descend(w0, FS.UNCAPPED)
    else:
        f1, w1 = f0, w0
    f1, w1, _ = ob.polish(w1); el += time.perf_counter() - t0
    v1 = float(A.F(w1, T, U, c)); best = [v1, w1.copy()]     # S1 value (the polish never raises F)
    if name == 'S1':
        return best[0], best[1], el
    starts = []
    if name in ('S2', 'S6'):
        rng = np.random.default_rng([20261210, *seed_key, 2, *tail]); starts += [ob.perturb(w1, rng) for _ in range(4)]
    if name in ('S3', 'S4', 'S6'):
        rng = np.random.default_rng([20261210, *seed_key, 3, *tail])
        starts += [ob.random_vertex(rng, (0.15, 0.35, 0.5)[s % 3]) for s in range(12 if name == 'S3' else 30)]
    if name in ('S5', 'S6'):
        t0 = time.perf_counter(); starts += [G.lin_weights(T, U, L), ob.gradient_path()[0]]; el += time.perf_counter() - t0
    for x in starts:
        t0 = time.perf_counter(); f, w, _ = ob.descend_polish(x); el += time.perf_counter() - t0; keep(f, w)
    return best[0], best[1], el

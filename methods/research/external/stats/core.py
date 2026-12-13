"""Honour Thesis | v1.6 prospective paired reweighting experiment."""
import hashlib
import itertools
import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")
HERE = Path(__file__).resolve().parent
CITY_SHA = "d1002e76c951aa91b8a4e055f3f807f84d6cbb2bf6f00c0600d2ded8f3eb3e3b"
FACTORS = (2., 1.25, 5.)
DRAWS = (500, 100, 100)
PAIRS = tuple(itertools.combinations(range(10), 2))
FLOOR = 1.96
ZERO = 1e-12
BASE = 20261213
METHODS = ("classic", "baseline", "low", "fixed_normal", "full", "student", "floor", "z", "linear", "city")
CACHE = {}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def dependencies(need_joint=True):
    sys.path.insert(0, os.environ["STAGE2_DIR"])
    import s23lib as S
    assert (S.W.STARTS, S.W.POL) == (4, 50)
    CACHE["S"] = S
    if need_joint:
        sys.path.insert(0, str(HERE.parents[1] / "joint"))
        import joint
        CACHE["solve"] = joint.solve


def dump(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'))


def bdd(path):
    """Require manifest validation of full split before invoking this reader."""
    with np.load(path, allow_pickle=False) as data:
        ids, models = data['ids'].tolist(), data['models'].tolist()
        T, U = data['intersection'], data['union']
    assert len(models) == len(set(models)) == 10
    assert len(ids) > 500 and len(ids) <= 7000 and ids == sorted(set(ids))
    assert all(isinstance(s, str) and s for s in ids + models)
    assert T.shape == U.shape == (10, len(ids), 19)
    assert T.dtype == U.dtype == np.dtype('int64')
    assert (T >= 0).all() and (U >= T).all() and U.max() <= 2**32
    assert (U.sum(axis=1) > 0).all()
    return T, U, ids, models


def city(path):
    assert sha(path) == CITY_SHA
    with np.load(path, allow_pickle=False) as z:
        pairs = [r for r in json.loads(str(z['meta'])) if r['tag'] == 'cityframe']
        assert len(pairs) == len({tuple(sorted(r['pair'])) for r in pairs}) == len(PAIRS)
        assert len({s for r in pairs for s in r['pair']}) == 10
        for p, r in enumerate(pairs):
            arrs = [z[r['key'] + '_' + key] for key in ('T', 'U')]
            for a in arrs:
                assert a.shape == (500, 2, 19) and np.array_equal(a, a.astype(np.int64))
            T, U = [a.astype(np.int64) for a in arrs]
            assert (U.sum(0) > 0).all() and (U >= T).all() and (T >= 0).all()
            yield p, (T, U)


def orient(T, U):
    """Returns reverse flag and (positive) unweighted lead in mIoU points."""
    sums = U.sum(0)
    if sums.min() <= 0:
        return None, None
    numer = T.sum(0)
    d = sum(Fraction(int(x), int(y)) for x, y in zip(numer[0], sums[0]))
    d -= sum(Fraction(int(x), int(y)) for x, y in zip(numer[1], sums[1]))
    return bool(d < 0), float(abs(d) * 100 / sums.shape[-1])


def linearised(T, U, L):
    n, _, K = T.shape
    denominators = U.sum(0)
    R = T.sum(0) / denominators
    psi = (T - U * R) / denominators
    psi = n * 100 / K * (psi[:, 0] - psi[:, 1]).sum(1)
    D = 100 * float((R[0] - R[1]).mean())
    se = float(np.linalg.norm(psi) / n)
    assert abs(psi.sum()) < 1e-6
    prefixes = np.r_[0., np.cumsum(np.sort(psi))]
    change = (psi.sum() + (L - 1) * prefixes) / (n + (L - 1) * np.arange(n + 1))
    return D, se, D + float(np.min(change))


def strict_quantile(ts):
    if len(ts) < 976:
        return None
    a = np.partition(np.asarray(ts, float), [974, 975])
    assert len(a) <= 1000 and np.isfinite(a).all()
    return float(a[974] + 0.025 * (a[975] - a[974]))


def strict(T, U, L, rng, W):
    value, q = W.solve_box(T, U, L, rng)
    D, se = W.lead_se(q, T, U)
    assert np.isfinite(value) and abs(value - D) < 1e-6 and np.all((q >= 1) & (q <= L))
    if not np.isfinite(se) or se <= ZERO:
        return q, D, None, 0, None
    ts = []
    with np.errstate(divide='ignore', invalid='ignore'):
        for _ in range(1000):
            idx = rng.integers(0, len(T), len(T))
            v, s = W.lead_se(q[idx], T[idx], U[idx])
            if not np.isfinite(v) or not np.isfinite(s) or s <= ZERO:
                continue
            pivot = (v - D) / s
            if np.isfinite(pivot):
                ts.append(pivot)
    return q, D, se, len(ts), strict_quantile(ts)


def indices(d, n):
    return np.random.default_rng([BASE, 160, d]).integers(0, n, 500)


def tasks():
    for k, count in enumerate(DRAWS):
        for d in range(count):
            for p in range(len(PAIRS)):
                yield k, d, p


def row(task, T, U, S, solve, multipliers, budget):
    start = time.process_time()
    k, d, p = task
    L = FACTORS[k]
    reverse, D = orient(T, U)
    a, b = PAIRS[p]
    result = dict(k=k, d=d, p=p, D=D, i=b if reverse else a, j=a if reverse else b,
                  status='support' if D is None else 'tie', budget=budget)
    result.update({method: None for method in METHODS})
    if not D:
        result['seconds'] = time.process_time() - start
        return result
    if reverse:
        T, U = T[:, ::-1], U[:, ::-1]
    dx, se, lin = linearised(T, U, L)
    assert abs(dx - D) < 1e-9
    result.update(se=se, blin=lin)
    if se > ZERO:
        result.update(z=D - FLOOR * se, linear=lin - FLOOR * se, city=D - multipliers[k] * se)
    result['cheap_sec'] = time.process_time() - start
    tic = time.process_time()
    T2, U2 = T.astype(float), U.astype(float)
    rng = np.random.default_rng([BASE, 161, k, p, d])
    q, Dq, sq, n, quant = strict(T2, U2, L, rng, S.W)
    result.update(Dq=Dq, sq=sq, usable=n, q975=quant,
                  status='zero' if sq is None else 'pivots' if quant is None else 'ok',
                  pivot_sec=time.process_time() - tic)
    tic = time.process_time()
    c = max(FLOOR, quant) if quant is not None else FLOOR
    exact_c = Fraction('1.96') if c == FLOOR else Fraction(c)
    endpoints = solve(T[:, 0], U[:, 0], T[:, 1], U[:, 1], L, exact_c, budget)
    vals = {key: float(endpoints[key]) for key in ('low', 'high', 'classic', 'baseline', 'fixed_normal', 'raw')}
    assert np.isfinite(list(vals.values())).all()
    assert vals['classic'] <= vals['baseline'] <= vals['low'] <= vals['high']
    assert vals['low'] <= vals['fixed_normal'] <= vals['raw']
    result.update(fixed_normal=vals['fixed_normal'], raw=vals['raw'], cert_sec=time.process_time() - tic)
    if quant is not None:
        # Keep c=1.96 normal as a different procedure when strict abstains.
        tic = time.process_time()
        value, witness, _ = S.SE.search('S6', T2, U2, L, c, q, (162 + k, p, d))
        x, y = S.W.lead_se(witness, T2, U2)
        assert np.isfinite(value) and abs(value - (x - c * y)) < 1e-6
        full = min(float(value), Dq - c * sq)
        assert vals['low'] <= full + 1e-7, (task, vals, full)
        result.update(**vals, c=float(c), full=full, student=Dq - quant * sq,
                      floor=Dq - c * sq, full_sec=time.process_time() - tic)
    result['seconds'] = time.process_time() - start
    return result

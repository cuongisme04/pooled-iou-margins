"""Run without BDD100K, using tiny generated counts and pinned historical imports."""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C


def main():
    C.dependencies()
    S = C.CACHE["S"]
    solve = C.CACHE["solve"]
    assert C.strict_quantile([]) is None and C.strict_quantile(range(975)) is None
    assert C.strict_quantile(range(976)) == 974.025
    assert C.strict_quantile(range(1000)) == 974.025
    tasks = set(C.tasks())
    assert len(tasks) == 31500 and all(k in tasks for k in [(2, 99, 44), (0, 499, 44)])
    assert (1,100,2) not in tasks
    assert np.array_equal(C.indices(140, 7000), C.indices(140, 7000))
    rg = np.random.default_rng(154)
    T = rg.integers(4, 47, (9, 2, 3))
    U = rg.integers(50, 80, (9, 2, 3))
    flag, D = C.orient(T, U)
    if flag:
        T, U = T[:, ::-1], U[:, ::-1]
    assert C.orient(T, U) == (False, D)
    assert C.orient(T[:, ::-1], U[:, ::-1]) == (True, D)
    for L in C.FACTORS:
        lead, se, lin = C.linearised(T, U, L)
        x, y = S.W.lead_se(np.ones(9), T, U)
        np.testing.assert_allclose([lead, se, D], [x, y, x])
        psi = S.W.box.grad(T, U, np.ones(9))*9
        expected = D + min(w @ psi / sum(w) for w in itertools.product([1., L], repeat=9))
        assert abs(lin - expected) < 1e-10
    def evaluate(t, u):
        return C.row((0, 0, 0), t, u, S, solve, [5, 5, 5], 2)
    r = evaluate(T[:, ::-1], U[:, ::-1])
    assert r['status'] == 'ok' and r['i'] == 1 and r['j'] == 0
    assert r['low'] <= r['full'] + 1e-8 and r['low'] <= r['high']
    assert r['linear'] < r['z'] and r['city'] < r['z']
    assert all(r[key] is not None for key in C.METHODS)
    print(C.dump(r))
    r = evaluate(np.repeat(T[:1], 9, axis=0), np.repeat(U[:1], 9, axis=0))
    assert r['status'] == 'zero' and r['low'] is None and r['fixed_normal'] is not None
    assert evaluate(T[:, [0,0]], U[:, [0,0]])['status'] == 'tie'
    assert evaluate(T*0, U*0)['status'] == 'support'
    # Rare class limited to one unit makes most of the 1,000 resamples unusable.
    U[:-1, :, -1] = T[:-1, :, -1] = 0
    r = evaluate(T, U)
    assert r['status'] == 'pivots' and r['low'] is None and r['fixed_normal'] is not None
    assert r['city'] is not None and 0 < r['usable'] < 976
    print("Small synthetic pipeline checks passed")


if __name__ == '__main__':
    main()

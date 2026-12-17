"""Two translation proposals per request and exact, independent checks.

selftest uses small synthetic data. Only audit needs the restricted, pinned sources.
The primary comparison retains its earlier score witnesses throughout.
"""
from fractions import Fraction as F
from pathlib import Path as P
from time import perf_counter as clock
import hashlib
import json
import os
import sys

assert __debug__
H, S = 25 << 40, 10**18
MARGINS = (F(0), F(1, 4), F(1, 2), F(1), F(2))
TARGET = [('cityframe', 8, 3, F(0)), ('muses', 2, 7, F(1, 2)),
          ('muses', 9, 4, F(0)), ('muses', 10, 6, F(1)),
          ('muses', 10, 9, F(1)), ('fog', 3, 2, F(1))]


def dot(a, b):
    assert len(a) == len(b)
    return sum(i*j for i, j in zip(a, b))


def repair(x, groups):
    """Nearest grid values, followed by exact group mass correction."""
    raw = [F.from_float(float(max(0., min(1., v)))) * H for v in x]
    y = list(map(round, raw))
    target = round(sum(raw) / len(y))
    for g in groups:
        delta = len(g)*target - sum(y[i] for i in g)
        sign = 1 if delta >= 0 else -1
        left = abs(delta)
        for i in sorted(g, key=lambda i: sign*(y[i]-raw[i])):
            # The process also works for an arbitrarily inaccurate solver proposal.
            amount = min(left, H-y[i] if sign > 0 else y[i])
            y[i] += sign*amount
            left -= amount
            if not left:
                break
        assert left == 0 and sum(y[i] for i in g) == len(g)*target
    assert 0 <= min(y) <= max(y) <= H
    return y


def propose(c, W, E, v, groups):
    """The numerical optimizer is only a proposer, including in case of nonconvergence."""
    import numpy as np
    from scipy.optimize import minimize
    start = clock()
    n = len(c)
    w = np.array(W, dtype=float) / float(S)
    g = np.array(c, dtype=float) / float(S)
    e = np.array(E, dtype=float) / float(S)
    off = 1.-np.array(v, dtype=float)
    scale = 1./max(max(abs(g)), max(e), 1.e-24)

    def objective(x):
        z = x+off
        wz = w @ z
        return (scale*(g@z - wz@wz + e@(x*(x-1.))),
                scale*(g-2.*(w.T @ wz) + e*(2.*x-1.)))

    constraints = []
    if groups:
        A = np.zeros((len(groups)-1, n))
        A[:, groups[0]] = -1./len(groups[0])
        for i, group in enumerate(groups[1:]):
            A[i, group] = 1./len(group)
        constraints = [{'type': 'eq', 'fun': lambda x: A@x, 'jac': lambda x: A}]
    fit = minimize(objective, np.full(n, 0.5), method='SLSQP', jac=True,
                   bounds=[(0., 1.)]*n, constraints=constraints,
                   options={'ftol': 1.e-13, 'maxiter': 512, 'disp': False})
    assert np.all(np.isfinite(fit.x))
    r = repair(fit.x, groups)
    return r, dict(status=int(fit.status), iterations=int(fit.nit), seconds=clock()-start)


def plane(c, W, E, v, r, constant, norm, oracle):
    """Compute H and both supporting-plane minima. r/H is w-1."""
    y = [i+(1-a)*H for i, a in zip(r, v)]
    wy = [dot(row, y) for row in W]
    value = S*H*dot(c, y) - dot(wy, wy) + S*sum(e*i*(i-H) for e, i in zip(E, r))
    grad = [g*S*H - 2*dot(wy, col) + S*e*(2*i-H)
            for g, col, e, i in zip(c, zip(*W), E, r)]
    assert len(grad) == len(c) and type(value) is int
    m0 = sum(min(0, i) for i in grad)
    mc = oracle(grad)
    assert m0 <= mc
    unit = norm / (H*S)**2
    at = constant + unit*value
    b = at - unit*dot(grad, r)
    free = b + unit*H*m0
    fixed = b + unit*H*mc
    assert free <= fixed and 0 <= min(r) <= max(r) <= H and free <= at
    return free, fixed, at, y


def selftest():
    G = [[0], [1, 2]]
    assert repair([.5, 0., 1.], G) == [H//2, 0, H]
    for x in ([.043, .003, .999], [1., 0., 0.], [0., 1., 1.]):
        y = repair(x, G)
        assert 2*y[0] == y[1]+y[2]
    def oracle(g):
        return min(0, F(g[0], 2)+g[1], F(g[0], 2)+g[2], sum(g))
    a, b, c, _ = plane([0, 2*S, -2*S], [[0]*3], [S]*3, [1]*3,
                       [H//2, 0, H], F(0), F(1), oracle)
    assert a == b == c == -F(9, 4)
    # An external tangent is valid but its function value need not be a ceiling.
    a, b, c, _ = plane([2*S, -2*S, -2*S], [[0]*3], [S]*3, [1]*3,
                       [0, H, H], F(0), F(1), oracle)
    assert a == c < b
    print('Exact plane and apportionment tests passed')


def run(a, panel, leader, trailer, margin):
    start = clock()
    p = a.PANELS.index(panel)
    pool = ([a.OBS[a.tag(a.rows[j])] for j in a.runfold(panel)]
            if p < 2 else a.EVAL['rows'])
    i, = [i for i, b in enumerate(pool) if (b['leader'], b['trailer']) == (leader, trailer)]
    t, u, labels, row, v, tau, E, y0 = a.inputs(p, i)
    assert row == a.REF[panel, leader, trailer]
    G = a.split(labels.tolist())
    assert list(map(len, G)) == a.SIZES[p]
    n, _, k = t.shape
    C = a.components(t.tolist(), u.tolist())
    assert a.score(C, [1]*n) == F(row['D']) > margin
    lo, chord, *_ = a.profile(t, u, C, G, v, tau, E, y0)
    assert lo == F(row['full']['raw_L']) and chord == F(row['fixed']['raw_L'])
    assert H == a.H0 and S == a.S
    f, c, terms, _, eps = a.Q.terms(t, u, [i*H for i in v], F(2), True, False)
    W = [a.Q.square(x, b, cap, s) for (x, b, cap), s in zip(terms, tau)]
    assert a.Q.certified_diagonal(W, E)
    eps += sum(F(n*(2*sum(map(abs, r))+n), S*S) for r in W)
    norm = F(100, k)
    assert norm*f == a.score(C, v)
    def oracle(g):
        cost = a.solve(g, G)[2]
        assert cost == a.replay(g, G)
        return cost
    proposals = {}
    for name in ['free', 'fixed']:
        r, info = propose(c, W, E, v, G if name == 'fixed' else [])
        weights = [H+i for i in r]
        if name == 'fixed':
            a.feasible(weights, G, F(2))
        assert H <= min(weights) <= max(weights) <= 2*H
        free, fixed, at, y = plane(c, W, E, v, r, norm*(f-eps), norm, oracle)
        l, anc, tests = a.replay19.certify(C, F(2), v, list(map(F, tau)), E, y, F(1), G, [F(2)])
        assert l == free and anc == norm*f and tests[F(2)] == (free, fixed)
        gap = at - (fixed if name == 'fixed' else free)
        assert gap >= 0
        proposals[name] = dict(**info, free=free, fixed=fixed, ceiling=at, gap=gap)
        if name == 'fixed':
            proposals[name]['score'] = a.score(C, weights)
    ctrl, test = proposals['free'], proposals['fixed']
    floor = F(row['fixed']['L'])
    U = F(row['fixed']['U'])
    assert floor == max(chord, F(row['full']['L'])) <= margin < U
    assert max(lo, ctrl['free'], test['free']) <= ctrl['ceiling']
    best = max(chord, ctrl['fixed'], test['fixed'])
    assert best <= test['ceiling'] and ctrl['free'] <= best
    combined = max(floor, best)
    assert combined <= min(U, test['score'])
    result = dict(panel=panel, leader=leader, trailer=trailer, margin=margin,
                  stored_chord=chord, stored=floor, witness=U, **proposals,
                  best=best, bracket=test['ceiling']-best, combined=combined,
                  new_win=combined > margin, no_chord=test['ceiling'] <= margin,
                  diagnostic_refutes=test['score'] <= margin, seconds=clock()-start)
    print(panel, leader, trailer, 'verified', flush=True)
    return result


def audit():
    raise RuntimeError('Only the original authorised loader can access these counts.')


if __name__ == '__main__':
    selftest()
    if sys.argv[1:] == ['audit']:
        audit()
    else:
        assert sys.argv[1:] == ['selftest']

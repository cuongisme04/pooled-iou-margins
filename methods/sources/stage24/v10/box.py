"""Phase 2 (5 Dec 2026): box-reweighting robustness of a pooled-IoU lead (candidate new target).

Target. For Lambda >= 1, B_Lambda(P) = min over unit weights q_g in [1, Lambda] of the lead
  D(q) = (100/K) sum_k [ sum_g q_g t_g0k / sum_g q_g u_g0k  -  sum_g q_g t_g1k / sum_g q_g u_g1k ].
IoU is a ratio of sums, so D is invariant to scaling q: the box says "no unit may count more than Lambda
times any other", a bounded density-ratio shift of the unit mix (Rosenbaum / marginal-sensitivity style).
Every q_g >= 1, so each class keeps at least 1/Lambda of its relative mass: no class can be thinned away.

Optimiser. best_flip(): best-improvement local search over vertices {1, Lambda}^G from q = 1, each step
flipping the single unit whose flip lowers D most, until no flip lowers D. polish(): projected-gradient
refinement inside the box from that vertex (checks whether interior points do better).

Inference (Zhao, Small & Bhattacharya 2019, Lemma 4.3 / Thm 4.4 logic): the box is per-unit and fixed, so
the population-worst weights are feasible in every resample; the 5% quantile of resample minima is an
asymptotically conservative 95% lower bound, provided the per-q lead has a valid bootstrap (q >= 1 keeps
denominators away from zero) and the resample minimum is computed exactly (here: local search; checked).
"""
import numpy as np


def lead(Tx, Ux):
    return 100 * np.mean(Tx[..., 0, :] / Ux[..., 0, :] - Tx[..., 1, :] / Ux[..., 1, :], axis=-1)


def best_flip(T, U, Lam, q0=None, max_steps=100000):
    """Local search over q in {1, Lam}^G. Returns (min value, q)."""
    G = len(T); q = np.ones(G) if q0 is None else q0.copy()
    Tr = np.tensordot(q, T, 1); Ur = np.tensordot(q, U, 1); cur = float(lead(Tr, Ur)); d = Lam - 1.0
    for _ in range(max_steps):
        sign = np.where(q > 1, -d, d)                       # flipping g changes its weight by sign_g
        Tn = Tr[None] + sign[:, None, None] * T; Un = Ur[None] + sign[:, None, None] * U
        with np.errstate(divide='ignore', invalid='ignore'):
            v = lead(Tn, Un)
        v = np.where(np.isfinite(v), v, np.inf); j = int(np.argmin(v))
        if v[j] >= cur - 1e-12:
            break
        q[j] += sign[j]; Tr, Ur, cur = Tn[j], Un[j], float(v[j])
    return cur, q


def grad(T, U, q):
    Tr = np.tensordot(q, T, 1); Ur = np.tensordot(q, U, 1); K = T.shape[2]
    # d/dq_g of Tr/Ur = (t_g Ur - Tr u_g) / Ur^2
    g0 = (T[:, 0] * Ur[0] - Tr[0] * U[:, 0]) / Ur[0] ** 2; g1 = (T[:, 1] * Ur[1] - Tr[1] * U[:, 1]) / Ur[1] ** 2
    return 100 / K * (g0 - g1).sum(1)


def polish(T, U, Lam, q, iters=300):
    """Projected gradient descent with backtracking inside [1, Lam]^G."""
    val = lambda x: float(lead(np.tensordot(x, T, 1), np.tensordot(x, U, 1)))
    cur = val(q); step = 1.0
    for _ in range(iters):
        g = grad(T, U, q); s = step
        while s > 1e-6:
            x = np.clip(q - s * g / (np.abs(g).max() + 1e-300) * (Lam - 1), 1, Lam); v = val(x)
            if v < cur - 1e-12:
                q, cur = x, v; step = min(2 * s, 1.0); break
            s /= 2
        else:
            break
    return cur, q

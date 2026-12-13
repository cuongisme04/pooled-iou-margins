"""Stage 1 of the v1.1 revision (10 Dec 2026, Sydney): searches for the minimum of the final objective

    F_c(V) = D(V) - c s(V)   over the box [1, Lambda]^n,

where D is the pooled-IoU lead at unit weights V and s its delta-method standard error (fixedw.lead_se). The
candidate searches S0 to S4 are those of rule R2 in ANALYSIS_PLAN.md; S5 is defined in NOTE_2026-12-10_definitions.md.
This module imports the v1.0 code and does not change it.

Notation. With n units, K classes and models m = 0, 1: A_mk = sum_i w_i T_imk, C_mk = sum_i w_i U_imk, R = A / C,
kap = 100 / K, sgn = +1 for model 0 and -1 for model 1. Then
    D = kap sum_mk sgn_m R_mk,
    h_i = sum_mk (T_imk alpha_mk - U_imk beta_mk),  alpha = kap sgn / C,  beta = alpha R   (h_i = dD/dw_i),
    s^2 = sum_i w_i^2 h_i^2                                   (equals lead_se's sqrt(sum psi^2) / n, psi_i = n w_i h_i).
Fast single-unit moves. With Z_i = [T_i, U_i] (4K) and x = [alpha, -beta], s^2 = x' G x, G = sum_i w_i^2 Z_i Z_i'.
Moving unit j from w_j to v changes A and C by (v - w_j) T_j and (v - w_j) U_j, so x changes to x', G to
G + (v^2 - w_j^2) Z_j Z_j', and s'^2 = x'' G x' + (v^2 - w_j^2) (Z_j . x')^2. All 2n moves of a sweep cost one
(m x 4K) by (4K x 4K) product instead of the (n x 2K) by (2K x m) products of a4free.descend_vec.
Exact gradient (checked against finite differences in checks.py):
    dD/dw_j = h_j,
    d(s^2)/dw_j = 2 w_j h_j^2 + 2 (T_j . gam + U_j . dlt),  P = sum_i w_i^2 h_i T_i,  Q = sum_i w_i^2 h_i U_i,
    gam = -kap sgn Q / C^2,  dlt = kap sgn (2 Q A / C^3 - P / C^2),
    dF/dw_j = h_j - c d(s^2)/dw_j / (2 s).
"""
import time

import numpy as np

TOL = 1e-12            # improvement threshold of a4free.descend_vec
POLISH_ITERS = 300     # projected-gradient iterations (cap)
REFRESH = 100          # recompute A, C and G from scratch every REFRESH accepted moves
UNCAPPED = 10 ** 7     # "no sweep limit" (a safety cap far above anything reached; reported if hit)


class Obj:
    def __init__(self, T, U, L, c):
        T = np.asarray(T, float); U = np.asarray(U, float)
        n, two, K = T.shape
        assert two == 2
        self.n, self.K, self.L, self.c = n, K, float(L), float(c)
        self.Tf = np.ascontiguousarray(T.reshape(n, 2 * K)); self.Uf = np.ascontiguousarray(U.reshape(n, 2 * K))
        self.Z = np.ascontiguousarray(np.hstack([self.Tf, self.Uf]))
        self.sgn = np.repeat(np.array([1.0, -1.0]), K)
        self.kap = 100 / K

    # ---- exact evaluation -------------------------------------------------------------------------------------
    def parts(self, w):
        A = w @ self.Tf; C = w @ self.Uf; R = A / C
        D = self.kap * float((self.sgn * R).sum())
        al = self.kap * self.sgn / C; be = al * R
        h = self.Tf @ al - self.Uf @ be
        s = float(np.sqrt(np.sum((w * h) ** 2)))
        return D, s, A, C, h

    def F(self, w):
        D, s, *_ = self.parts(w)
        return D - self.c * s

    def F_grad(self, w):
        D, s, A, C, h = self.parts(w)
        wh2 = w * w * h
        P = wh2 @ self.Tf; Q = wh2 @ self.Uf
        gam = -self.kap * self.sgn * Q / C ** 2
        dlt = self.kap * self.sgn * (2 * Q * A / C ** 3 - P / C ** 2)
        ds2 = 2 * w * h * h + 2 * (self.Tf @ gam + self.Uf @ dlt)
        return D - self.c * s, h - self.c * ds2 / (2 * s)

    def gram(self, w):
        Zw = self.Z * w[:, None]
        return Zw.T @ Zw

    # ---- best-improvement single-unit descent (the move set and order of a4free.descend_vec) ---------------------
    def descend(self, w, max_sweeps):
        """Best single-unit move to 1 or Lambda per sweep, until none lowers F by more than TOL or max_sweeps moves
        have been made. Same move set, candidate order, tie rule and stopping rule as a4free.descend_vec."""
        n, L = self.n, self.L
        w = np.asarray(w, float).copy()
        A = w @ self.Tf; C = w @ self.Uf; G = self.gram(w); f = self.F(w)
        cand_all = np.concatenate([np.ones(n), np.full(n, L)]); idx_all = np.concatenate([np.arange(n), np.arange(n)])
        sweeps = moves = 0; capped = False
        while True:
            if sweeps >= max_sweeps:
                capped = True
                break
            sweeps += 1
            d = cand_all - w[idx_all]; keep = np.abs(d) > 1e-12
            cv, idx, d = cand_all[keep], idx_all[keep], d[keep]
            A2 = A[None] + d[:, None] * self.Tf[idx]; C2 = C[None] + d[:, None] * self.Uf[idx]; R2 = A2 / C2
            D2 = self.kap * (self.sgn[None] * R2).sum(1)
            al = self.kap * self.sgn[None] / C2
            X = np.hstack([al, -al * R2])
            quad = np.einsum('ij,ij->i', X @ G, X)
            zx = np.einsum('ij,ij->i', self.Z[idx], X)
            s2 = quad + (cv * cv - w[idx] ** 2) * zx * zx
            g = D2 - self.c * np.sqrt(np.maximum(s2, 0.0))
            j = int(np.argmin(g))
            if g[j] >= f - TOL:
                break
            i, v, dj = int(idx[j]), float(cv[j]), float(d[j])
            A += dj * self.Tf[i]; C += dj * self.Uf[i]
            G += (v * v - w[i] ** 2) * np.outer(self.Z[i], self.Z[i])
            w[i] = v; f = float(g[j]); moves += 1
            if moves % REFRESH == 0:
                A = w @ self.Tf; C = w @ self.Uf; G = self.gram(w)
        return f, w, dict(sweeps=sweeps, moves=moves, capped=capped)

    # ---- projected-gradient polish inside the box ---------------------------------------------------------------
    def polish(self, w, iters=POLISH_ITERS):
        """Projected gradient with the exact gradient, Armijo backtracking (sigma = 1e-4) along the projection arc,
        step doubled after each success; the step is scaled so that the largest move of a free coordinate is
        step * (Lambda - 1). Stops at a stationary point (no free coordinate), when the step falls below 1e-10, or
        after `iters` iterations. Returns an exactly evaluated value."""
        L = self.L; span = L - 1.0
        w = np.clip(np.asarray(w, float), 1.0, L).copy()
        f, g = self.F_grad(w); step = 1.0; it = 0
        for it in range(1, iters + 1):
            free = ((w > 1.0) & (w < L)) | ((w <= 1.0) & (g < 0)) | ((w >= L) & (g > 0))
            if not free.any():
                break
            gm = np.abs(g[free]).max()
            if not gm > 0:
                break
            dirn = -g / gm * span
            ok = False
            while step > 1e-10:
                x = np.clip(w + step * dirn, 1.0, L); fx = self.F(x)
                if fx < f and fx <= f + 1e-4 * float(g @ (x - w)):
                    ok = True
                    break
                step /= 2
            if not ok:
                break
            w, f = x, fx; f, g = self.F_grad(w); step = min(2 * step, 1.0)
        return f, w, dict(iters=it)

    def descend_polish(self, w):
        t0 = time.perf_counter()
        f, w, i1 = self.descend(w, UNCAPPED)
        f2, w2, i2 = self.polish(w)
        return f2, w2, dict(sweeps=i1['sweeps'], capped=i1['capped'], polish_iters=i2['iters'],
                            polish_gain=f - f2, seconds=time.perf_counter() - t0)

    # ---- starts --------------------------------------------------------------------------------------------------
    def random_vertex(self, rng, p):
        return np.where(rng.random(self.n) < p, self.L, 1.0)

    def perturb(self, w, rng):
        """Move a random tenth of the units to the other end of the box (an interior unit goes to the farther end)."""
        k = max(1, int(round(self.n / 10))); sel = rng.choice(self.n, size=k, replace=False); x = w.copy()
        x[sel] = np.where(w[sel] >= (1.0 + self.L) / 2, 1.0, self.L)
        return x

    def gradient_path(self):
        """Order units by dF/dw at w = 1 (ascending); return the vertex with Lambda on the first k units, with k
        (0..n) chosen to minimise F exactly."""
        w = np.ones(self.n); _, g = self.F_grad(w); o = np.argsort(g, kind='stable')
        best, bk = self.F(w), 0
        for k in range(1, self.n + 1):
            w[o[k - 1]] = self.L; v = self.F(w)
            if v < best:
                best, bk = v, k
        x = np.ones(self.n); x[o[:bk]] = self.L
        return x, bk


def interior_fraction(w, L):
    return float(np.mean((w > 1.0 + 1e-9) & (w < L - 1e-9)))

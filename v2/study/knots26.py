"""Honour Thesis. Exact fixed-share minimum of a translated separable quadratic.

At a fixed translation and cap two, write x = w - 1.  Each unit contributes
a_i*x_i + b_i*x_i*(1-x_i), with b_i >= 0, in common integer units.  Every
group has the same mean t of x.  A minimum is attained at a vertex.  Two
fractional entries within a group allow opposite perturbations.  If every
group has one fractional entry, t can be perturbed both ways.  So at least
one group must be integral and it suffices to check the union of j/n_g.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import os
import sys

if not __debug__:
    raise RuntimeError("Exact audit requires assertions.")


def minimum(a, b, groups):
    """Return exact minimum, integer numerators at an argmin, divisor, knot count."""
    assert len(a) == len(b) > 0 and all(type(v) is int for v in a)
    assert all(type(v) is int and v >= 0 for v in b)
    assert groups and all(len(g) > 0 for g in groups)
    assert sorted(i for g in groups for i in g) == list(range(len(a)))
    orders = [sorted(g, key=a.__getitem__) for g in groups]
    knots = {F(j, len(g)) for g in groups for j in range(len(g)+1)}
    best = None
    for t in sorted(knots):
        d = t.denominator
        cost = 0
        x = [0]*len(a)
        for g in orders:
            j, r = divmod(len(g)*t.numerator, d)
            whole = g[:j]
            if r:
                # With i fractional, exclude i from the j cheapest full units.
                # Exact extra cost over that prefix, in units of 1/d^2.
                def extra(i):
                    replace = max(0, a[g[j]]-a[i])
                    return d*d*replace + d*r*a[i] + r*(d-r)*b[i]
                i = min(g, key=extra)
                cost += extra(i)
                x[i] = r
                full = [h for h in g[:j+1] if h != i][:j]
            else:
                full = whole
            for h in full:
                x[h] = d
            cost += d*d*sum(a[h] for h in whole)
            assert sum(x[h] for h in g) == len(g)*t.numerator
        assert cost == sum(u*z*d+v*z*(d-z) for u, v, z in zip(a, b, x))
        value = F(cost, d*d)
        if best is None or value < best[0]:
            best = value, x, d, len(knots)
    return best


def direct(c, W, E, v, y, x, d, H, S):
    """Evaluate q(z)-(z-y)'M(z-y) minus its anchor term in original units.

    W, E, c use scale S. Translation y uses scale H. z = 1+x/d-v.
    This check uses the original dense expression, independent of chords.
    """
    D = d*H
    disp = [D*(1-i)+H*j for i, j in zip(v, x)]
    diff = [j-d*i for j, i in zip(disp, y)]
    def dot(p, q):
        assert len(p) == len(q)
        return sum(i*j for i, j in zip(p, q))
    raw = (D*S*dot(c, disp) - sum(dot(row, disp)**2 for row in W)
           - S*dot(E, [i*i for i in diff]) + sum(dot(row, diff)**2 for row in W))
    return F(raw, (D*S)**2)

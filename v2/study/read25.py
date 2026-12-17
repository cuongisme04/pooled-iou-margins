"""Independent arithmetic and tree checks for a twofold ratio certificate.

Only integer counts, the rational node log and the reported results are needed.
The replay checks coverage and bounds. Elapsed time and the numerical choice
among admissible split coordinates cannot be reconstructed from this log.
"""
from fractions import Fraction
from math import gcd, lcm

import numpy as np


_GRID = 1 << 120


def _terms(t, u):
    t, u = np.asarray(t), np.asarray(u)
    if (t.ndim != 3 or t.shape != u.shape or t.shape[1] != 2 or
            not all(t.shape) or t.dtype.kind not in 'iu' or u.dtype.kind not in 'iu'):
        raise ValueError('Expected paired integer count matrices')
    if np.any(t < 0) or np.any(u < 0):
        raise ValueError('Negative count')
    if t.dtype.kind != u.dtype.kind:
        # A signed/unsigned comparison can otherwise promote 64-bit integers to floats.
        t, u = t.astype(np.uint64, copy=False), u.astype(np.uint64, copy=False)
    if np.any(t > u):
        raise ValueError('Intersection exceeds union')

    terms, ranges = [], []
    for arm, sign in ((0, -1), (1, 1)):
        for k in range(t.shape[2]):
            active = np.flatnonzero(u[:, arm, k])
            if not active.size:
                raise ValueError('Zero class denominator')
            rows = list(zip(active.tolist(), t[active, arm, k].tolist(),
                            u[active, arm, k].tolist()))
            total = sum(d for _, _, d in rows)
            top = sum(p for _, p, _ in rows)
            # At a ratio extremum the doubled coordinates form a prefix
            # or suffix of the ordered individual ratios. Scan both at once.
            low_p, low_d = top, total
            high_p, high_d = 2 * top, 2 * total
            a = b = Fraction(top, total)
            for _, p, d in sorted(rows, key=lambda row: Fraction(row[1], row[2])):
                low_p += p
                low_d += d
                high_p -= p
                high_d -= d
                if low_p * a.denominator < low_d * a.numerator:
                    a = Fraction(low_p, low_d)
                if high_p * b.denominator > high_d * b.numerator:
                    b = Fraction(high_p, high_d)
            terms.append((rows, sign, total))
            ranges.append((-b, -a) if sign < 0 else (a, b))
    return len(t), terms, ranges


def _parse(text):
    if type(text) is not str:
        raise ValueError('Expected a logged rational string')
    try:
        value = Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('Invalid logged rational') from exc
    if str(value) != text:
        raise ValueError('Noncanonical rational')
    return value


def _bound(n, terms, ranges, box, multipliers):
    """Round every intercept and every signed slope contribution upwards."""
    if not isinstance(multipliers, (list, tuple)) or len(multipliers) != len(terms):
        raise ValueError('Wrong number of dual triples')
    slopes = [0] * n
    base = 0
    for (rows, sign, total), (low, high), (a, b), triple in zip(
            terms, ranges, box, multipliers):
        if not isinstance(triple, (list, tuple)) or len(triple) != 3:
            raise ValueError('Expected three multipliers per term')
        alpha, left, right = map(_parse, triple)
        if not (0 <= alpha <= 1 and left >= 0 and right >= 0):
            raise ValueError('Invalid plane blend or branch multiplier')
        if (a == low and left) or (b == high and right):
            raise ValueError('Multiplier for an absent branch constraint')

        # Clear the two endpoint denominators and three multiplier denominators
        # separately. Each unit contributes a weighted sum of two residuals
        # (signed intersection minus endpoint times union), divided by 2*total.
        q = lcm(a.denominator, b.denominator)
        lo = a.numerator * (q // a.denominator)
        hi = b.numerator * (q // b.denominator)
        r = lcm(alpha.denominator, left.denominator, right.denominator)
        mix = alpha.numerator * (r // alpha.denominator)
        first = 2 * (mix + left.numerator * (r // left.denominator))
        second = r - mix - 2 * right.numerator * (r // right.denominator)
        den = q * r
        base += ((mix * lo + (r - mix) * hi) * _GRID + den - 1) // den
        if low == high:
            continue  # Every nonzero coordinate has this one ratio.
        den *= 2 * total
        common = gcd(den, _GRID)
        den //= common
        factor = _GRID // common
        top = sign * (first + second) * q * factor
        bottom = -(first * lo + second * hi) * factor
        bias = den - 1
        for i, p, d in rows:
            slopes[i] += (top * p + bottom * d + bias) // den
    # Maximise the sum of all planes over shared unit weights, then reverse sign.
    upper = base + sum(2 * c if c > 0 else c for c in slopes)
    return Fraction(-100 * upper, _GRID * (len(terms) // 2))


def replay(t, u, log, splits, root, best):
    """Return True on a valid replay or raise ValueError on an inconsistency.

    A failed root has an empty log. A late root is checked but receives no
    budgeted result. Up to two children of the last uncredited split can be
    present. They are verified without replacing their parent in the frontier.
    """
    n, terms, ranges = _terms(t, u)
    if type(splits) is not int or splits < 0 or not isinstance(log, (list, tuple)):
        raise ValueError('Invalid split count or node log')
    if root is None:
        if log or splits or best is not None:
            raise ValueError('Inconsistent failed root')
        return True
    if type(root) is not Fraction or (best is not None and type(best) is not Fraction):
        raise ValueError('Expected exact root and best values')
    extra = len(log) - (1 + 2 * splits)
    if extra not in (0, 1, 2) or (best is None and len(log) != 1):
        raise ValueError('Inconsistent number of nodes')

    def read(index, key, box):
        row = log[index]
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError('Malformed node record')
        ident, split, raw, multipliers = row
        if type(ident) is not int or ident != key:
            raise ValueError('Wrong node identity or creation order')
        if split is None:
            if any(a != b for a, b in box):
                raise ValueError('Missing split coordinate')
        elif (type(split) is not int or not 0 <= split < len(box)
              or box[split][0] >= box[split][1]):
            raise ValueError('Invalid split coordinate')
        value = _bound(n, terms, ranges, box, multipliers)
        if _parse(raw) != value:
            raise ValueError(f'Incorrect certificate at node {key}')
        return value, split, box

    leaves = {1: read(0, 1, ranges)}
    if leaves[1][0] != root:
        raise ValueError('Incorrect root')
    for step in range(splits + bool(extra)):
        key = min(leaves, key=lambda k: (leaves[k][0], k))
        inherited, j, box = leaves[key]
        if j is None:
            raise ValueError('Attempt to split a constant leaf')
        lo, hi = box[j]
        mid = (lo + hi) / 2
        children = {}
        for side in range(2 if step < splits else extra):
            child = 2 * key + side
            region = box.copy()
            region[j] = (lo, mid) if side == 0 else (mid, hi)
            value, split, _ = read(1 + 2 * step + side, child, region)
            children[child] = (max(value, inherited), split, region)
        if step < splits:
            del leaves[key]
            leaves.update(children)
    if best is not None and min(row[0] for row in leaves.values()) != best:
        raise ValueError('Incorrect inherited frontier bound')
    return True

"""Exact check of the fixed-composition example in the article.

Run python3 -IB check_example.py. No arrays, optimiser or packages are needed.
The ordered images have signs +1 and -1. None denotes an infinite threshold.
"""
from fractions import Fraction as Q

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def matrix(x, y, z):
    assert x % 2 == 0
    other = (40 - x) // 2
    m = ((x, other, other), (y, z, 40-y-z), (y, 40-y-z, z))
    assert all(sum(row) == 40 and min(row) > 0 for row in m)
    return m


def counts(images):
    """Recover each class's count vectors directly from the confusion cells."""
    columns = []
    for k in range(3):
        t = tuple(m[k][k] for m in images)
        u = tuple(sum(m[k]) + sum(row[k] for row in m) - m[k][k]
                  for m in images)
        columns.append((t, u))
    return columns


def summary(images):
    pooled = tuple(sum(m[j][k] for m in images)
                   for j in range(3) for k in range(3))
    out = []
    for t, u in counts(images):
        r = Q(sum(t), sum(u))
        gradient = tuple((ti - r*ui) / sum(u) for ti, ui in zip(t, u))
        out.append((r, gradient))
    return pooled, out


def exact_score(images, ratio):
    # Set w_+ = 1 and w_- = ratio.
    return Q(100, 3) * sum((t[0] + ratio*t[1]) / (u[0] + ratio*u[1])
                            for t, u in counts(images))


def threshold(terms):
    # For a positive original total, the worst numerator on the weight
    # box sets each negative term's weight to the maximum.
    assert sum(terms) > 0
    minus = -sum(t for t in terms if t < 0)
    return 1 + sum(terms) / minus if minus else None


def check(h):
    models = [tuple(matrix(20+a*s, 10+b*s, 20+c*s) for s in (1, -1))
              for a, b, c in [(14, 9, -4), (2, -9, 2)]]
    rival = (matrix(h, 20-h//2, 20),) * 2
    assert summary(models[0]) == summary(models[1])
    b = Q(h, 80-h)
    third = Q(1, 3)
    flat = (0, 0)
    assert summary(rival)[1] == [(b, flat), (third, flat), (third, flat)]
    gradients = (Q(1, 15), Q(-1, 15))
    assert summary(models[0])[1] == [
        (third, gradients), (third, flat), (third, flat)]
    original = exact_score(models[0], Q(1)) - exact_score(rival, Q(1))
    p = [original + Q(200, 3)*gi for gi in gradients]
    exact = []
    for sign, model in zip((1, -1), models):
        (t, u), *rest = counts(model)
        assert u == (60+18*sign, 60-18*sign)
        assert all(3*ti == ui for tt, uu in rest for ti, ui in zip(tt, uu))
        # The first ratio decreases strictly as w_-/w_+ increases.
        assert t[0]*u[1] > t[1]*u[0]
        for tau in (Q(0), original/2, 9*original/10):
            # Cross-multiply the actual ratio against the required score.
            target = b + 3*tau/100
            terms = [ti - target*ui for ti, ui in zip(t, u)]
            root = threshold(terms)
            delta = 3*(original-tau)/100
            for observed, slope in [(root, sign), (threshold([x-tau for x in p]), 0)]:
                rho = 60*delta / (8+18*slope*delta)
                assert observed == ((1+rho)/(1-rho) if rho < 1 else None)
            if root is None:
                assert min(terms) >= 0
            else:
                assert exact_score(model, root) - exact_score(rival, root) == tau
            if not tau:
                exact.append(root)
        if h == 18:
            gap = exact_score(model, Q(2)) - exact_score(rival, Q(2))
            assert gap == (Q(-1600, 7533) if sign == 1 else Q(800, 9207))
    result = (original, threshold(p), *exact)
    assert result == {18: (Q(400, 279), Q(41, 21), Q(11, 6), Q(19, 9)),
                      14: (Q(400, 99), Q(21), Q(6), None)}[h]
    print(h, *("infinity" if x is None else str(x) for x in result))


if __name__ == "__main__":
    print("h D Linear exact(+) exact(-)")
    check(18)
    check(14)

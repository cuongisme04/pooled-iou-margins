"""Honour Thesis. Missing-type lower endpoints, conditional on the event in rare.py.

Enumerate all 101 central samples up to permutation. Check the inequality
with rational arithmetic and run the outward-rounded solver at c = 83.
This is a stress check of the enclosure, not a bootstrap simulation.
"""
from fractions import Fraction as F
from itertools import product
import json
from math import sqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint import run

N = 500
C = 83
TARGET = F(225, 1000)


def analytic():
    """Check the uniform constants used in the analytic proof."""
    eps = F(1, 10**6)
    assert F(12000, 15030**2) < 54 * eps
    assert F(3, 5 * 15030) < 40 * eps
    y, h = 27 * eps, 20 * eps
    assert y + y * h < 28 * eps
    g = 54 * eps + y * 40 * eps + 28 * eps + h * (54 * eps + y * (1 + 40 * eps))
    assert g < 83 * eps
    slack = F('0.26613') - 100 * 28 * eps - F('0.20')
    assert slack > 0 and N * slack**2 > (C * 200 * 83 * eps)**2


def exact(k):
    """Lemma 1 alone, retaining the two types' multiplicities in the norm."""
    p = F(k, N)
    b = 4969 + p
    d = 20000 - b
    lead = 100 * (F(1, 3) - b / d)
    # Range of the weighted mean of b_i - b. The endpoints double
    # one type and leave the other at unit weight.
    delta = (-p * (1 - p) / (2 - p), p * (1 - p) / (1 + p))
    y = [20000 * t / (d * (d - t)) for t in delta]
    h = [t / (d - t) for t in delta]
    change = [-(20000 / d**2 + z / d) * t for z, t in product(y, delta)]
    r = (min(change), max(change))
    # All quantities below are scaled by N. The two classes coincide.
    # The largest absolute derivative uses the lower denominator 1.
    def magnitude(offset):
        v = 20000 * offset / d**2
        q = offset / d
        return max(abs(-v - a * q - t - u * (v - a * (1 - q)))
                   for a, t, u in product(y, r, h))

    raw = lead + 100 * r[0]
    penalty2 = (C * 200)**2 * ((1 - p) * magnitude(-p)**2
                               + p * magnitude(1 - p)**2) / N
    # Certify before conversion to floats. Floating point is only for display.
    assert raw > TARGET and (raw - TARGET)**2 > penalty2
    return float(raw) - sqrt(penalty2)


def solve(k):
    def row(b):
        return ((5000,) * 2, (15000,) * 2, (b,) * 2, (20000 - b,) * 2)

    rows = [row(4969)] * (N - k) + [row(4970)] * k
    result, path = run(rows, 2, C, 8, trace=True)
    assert result['high'] >= result['low'] >= result['baseline'] >= result['classic'] > TARGET
    assert all(u[0] <= v[0] for u, v in zip(path, path[1:]))
    assert path[0][0] >= result['baseline']
    assert path[-1][0] >= result['low']
    return {name: result[name] for name in ('classic', 'baseline', 'low')}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    analytic()
    cases = {k: dict(lemma=exact(k), **solve(k)) for k in range(200, 301)}
    minima = {}
    for field in cases[200]:
        count = min(cases, key=lambda k: cases[k][field])
        minima[field] = dict(count_4970=count, points=cases[count][field])
    for field, displayed in [('classic', '0.2251'), ('baseline', '0.2319'), ('low', '0.2333')]:
        assert format(minima[field]['points'], '.4f') == displayed
    print(json.dumps(dict(cases=len(cases), coefficient=C, minima=minima), indent=2))

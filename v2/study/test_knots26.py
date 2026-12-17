"""Lightweight exact checks. No cluster, count files or optimiser required."""
from fractions import Fraction as F
from itertools import product
from math import lcm
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from knots26 import direct, minimum


def grid(groups):
    # Unlike the minimiser, enumerate all feasible points on a common grid.
    # Its denominator contains every group size, hence all vertex denominators.
    d = lcm(*(len(g) for g in groups))
    for x in product(range(d+1), repeat=sum(map(len, groups))):
        if all(len(g)*sum(x) == len(x)*sum(x[i] for i in g) for g in groups):
            yield [F(z, d) for z in x]


class Checks(unittest.TestCase):
    def test_strict(self):
        groups = [[0], [1, 2]]
        edge = [0, 1, -1]
        chord = minimum(edge, [0]*3, groups)[0]-F(5, 4)
        value, x, d, n = minimum(edge, [1]*3, groups)
        self.assertEqual((chord, value-F(5, 4), n), (-F(9, 4), -2, 3))
        self.assertEqual(direct([0, 2, -2], [[0]*3], [1]*3, [1]*3,
                                [1, 0, 2], x, d, 2, 1), -2)

    def test_full_grid(self):
        rng = Random(126)
        for groups in ([[0, 2], [1, 3, 4]], [[2], [0, 3], [1]], [[0, 1], [2, 3]],
                       [[0]], [[2, 0, 1]]):
            m = sum(map(len, groups))
            points = list(grid(groups))
            for _ in range(12):
                edge = [rng.randrange(-5, 6) for _ in range(m)]
                curve = [rng.randrange(8) for _ in range(m)]
                expected = min(sum(z*(a+b*(1-z)) for a, b, z in zip(edge, curve, p))
                               for p in points)
                poly, x, d, _ = minimum(edge, curve, groups)
                self.assertEqual(poly, expected)
                self.assertIn([F(i, d) for i in x], points)
                self.assertLessEqual(minimum(edge, [0]*m, groups)[0], poly)

    def test_dense(self):
        # Nonzero W, nontrivial scales and mixed anchors, including translation
        # outside the feasible slice. Check via direct rational evaluation.
        c, E = [1, -2, 3], [5, 6, 3]
        W = [[1, 2, 1], [0, 1, -1]]
        H, S = 13, 5
        v, y = [1, 2, 1], [6, -5, -7]
        def dot(a, b):
            return sum(i*j for i, j in zip(a, b))
        wy = [dot(row, y) for row in W]
        edge = [S*H*c[i]-2*dot(wy, col)-S*E[i]*(2*((1-v[i])*H-y[i])+H)
                for i, col in enumerate(zip(*W))]
        intercept = direct(c, W, E, v, y, [0]*3, 1, H, S)
        for x in product(range(5), repeat=3):
            d = 4
            a = [F(i, d) for i in x]
            actual = direct(c, W, E, v, y, x, d, H, S)
            expected = intercept + dot(edge, a)/(S*S*H) + dot(E, [i*(1-i) for i in a])/S
            self.assertEqual(actual, expected)

    def test_reject(self):
        for curve, groups in [([0, -1], [[0, 1]]), ([2, 3], [[0], [0, 1]]),
                              ([2, 3], [[0], []]), ([1, 2.5], [[0, 1]])]:
            with self.assertRaises(AssertionError):
                minimum([0, 1], curve, groups)


if __name__ == '__main__':
    unittest.main()

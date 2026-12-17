"""Small exact fixtures for the independent tree replay. No LP solver required."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from math import ceil
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read25 import replay


def record(t, u, ident, split, box, triples):
    """Dense reference using literal fractions and all shared weight vertices."""
    vertices = list(product((1, 2), repeat=len(t)))
    totals = [0] * len(vertices)
    grid = 2 ** 120
    for j, ((a, b), (mix, left, right)) in enumerate(zip(box, triples)):
        arm, k = divmod(j, t.shape[2])
        y = [(-1 if arm == 0 else 1) * int(p) for p in t[:, arm, k]]
        d = u[:, arm, k].tolist()
        slopes = []
        for p, q in zip(y, d):
            first = (p - a * q) / sum(d)
            second = (p - b * q) / sum(d)
            slope = mix * first + (1 - mix) * second / 2 + left * first - right * second
            slopes.append(ceil(grid * slope))
        for i, w in enumerate(vertices):
            totals[i] += ceil(grid * (mix * a + (1 - mix) * b))
            totals[i] += sum(c * x for c, x in zip(slopes, w))
    bound = F(-100 * max(totals), grid * t.shape[2])
    return [ident, split, str(bound), [list(map(str, row)) for row in triples]]


class TreeReplay(unittest.TestCase):
    def setUp(self):
        self.t = np.array([[[1], [0]], [[0], [0]]])
        self.u = np.ones_like(self.t)
        self.lo, self.hi = F(-2, 3), F(-1, 3)
        self.log = [self.row(1, self.lo, self.hi, mix=1),
                    self.row(2, self.lo, F(-1, 2)),
                    self.row(3, F(-1, 2), self.hi)]
        self.root = F(self.log[0][2])
        self.best = F(self.log[2][2])
        self.assertLess(self.root, self.best)
        self.assertLess(self.best, F(self.log[1][2]))

    def row(self, key, a, b, mix=0, left=0, right=0):
        return record(self.t, self.u, key, 0, [(a, b), (F(0), F(0))],
                      [(mix, left, right), (0, 0, 0)])

    def test_deadlines(self):
        self.assertTrue(replay(self.t, self.u, [], 0, None, None))
        self.assertTrue(replay(self.t, self.u, self.log[:1], 0, self.root, None))
        for length in (1, 2, 3):
            partial = self.log[:length]
            self.assertTrue(replay(self.t, self.u, partial, 0, self.root, self.root))
            self.assertRaises(ValueError, replay, self.t, self.u, partial, 0, self.root, self.best)
        self.assertTrue(replay(self.t, self.u, self.log, 1, self.root, self.best))
        for length, splits, root, best in (
                (0, 0, self.root, None), (1, 0, None, None), (2, 1, self.root, self.best),
                (2, 0, self.root, None), (3, 1, self.root, None), (3, 1, self.root, self.root)):
            self.assertRaises(ValueError, replay, self.t, self.u, self.log[:length],
                              splits, root, best)

    def test_inherited_and_tied(self):
        # Both children receive a weaker bound. The parent value survives on both.
        mid = F(-1, 2)
        log = [self.log[0], self.row(2, self.lo, mid, right=4),
               self.row(3, mid, self.hi, left=4)]
        self.assertTrue(all(F(r[2]) < self.root for r in log[1:]))
        self.assertTrue(replay(self.t, self.u, log, 1, self.root, self.root))
        self.assertRaises(ValueError, replay, self.t, self.u, log, 1, self.root,
                          min(F(r[2]) for r in log[1:]))
        # A tied frontier must visit node 2 before node 3.
        expected = self.row(4, self.lo, (self.lo + mid) / 2)
        other = self.row(6, mid, (self.hi + mid) / 2)
        self.assertTrue(replay(self.t, self.u, log + [expected], 1, self.root, self.root))
        self.assertRaises(ValueError, replay, self.t, self.u, log + [other],
                          1, self.root, self.root)

    def test_deep_path(self):
        # Each successive right child has the weakest bound.
        log = self.log[:1]
        key, a = 1, self.lo
        for _ in range(96):
            mid = (a + self.hi) / 2
            log.extend([self.row(2 * key, a, mid), self.row(2 * key + 1, mid, self.hi)])
            a, key = mid, 2 * key + 1
        self.assertGreater(key, 2 ** 64)
        self.assertTrue(replay(self.t, self.u, log, 96, self.root, self.best))
        self.assertRaises(ValueError, replay, self.t, self.u, log, 94, self.root, self.best)
        log[-1][0] -= 1
        self.assertRaises(ValueError, replay, self.t, self.u, log, 96, self.root, self.best)

    def test_tampering(self):
        for index, field, bad in (
                (0, 0, True), (0, 1, 1), (1, 1, -1), (2, 1, None), (1, 0, 3),
                (2, 2, str(self.best + F(1, 2 ** 120))), (2, 2, 0.0), (1, 3, [])):
            log = deepcopy(self.log)
            log[index][field] = bad
            self.assertRaises(ValueError, replay, self.t, self.u, log, 1, self.root, self.best)
        for index, field, bad in ((0, 0, '2'), (1, 1, '1'), (2, 2, '-1'),
                                  (1, 0, '1/0'), (1, 0, 0.0), (1, 0, '1/2')):
            log = deepcopy(self.log)
            log[index][3][0][field] = bad
            self.assertRaises(ValueError, replay, self.t, self.u, log, 0, self.root, self.root)
        self.assertRaises(ValueError, replay, self.t, self.u, self.log, 1,
                          self.root + 1, self.best)

    def test_sparse_signed_ratios(self):
        t = np.array([[[1, 0], [0, 1]], [[0, 0], [1, 0]], [[2, 1], [0, 0]]])
        u = np.array([[[3, 0], [0, 3]], [[2, 1], [2, 0]], [[2, 2], [1, 5]]])
        box = []
        for arm, k in product(range(2), repeat=2):
            ratios = [F(int(t[:, arm, k] @ w), int(u[:, arm, k] @ w)) * (2 * arm - 1)
                      for w in product((1, 2), repeat=len(t))]
            box.append((min(ratios), max(ratios)))
        duals = [(F(1, 3), 0, 0), (F(3, 4), 0, 0), (0, 0, 0), (F(1, 5), 0, 0)]
        log = [record(t, u, 1, 2, box, duals)]
        root = F(log[0][2])
        for side in (0, 1):
            a, b = box[2]
            sub = box.copy()
            sub[2] = ((a + b) / 2, b) if side else (a, (a + b) / 2)
            child = duals.copy()
            child[2] = (F(1, 7), F(side, 11), F(1 - side, 13))
            log.append(record(t, u, 2 + side, 1, sub, child))
        best = max(root, min(F(r[2]) for r in log[1:]))
        self.assertTrue(replay(t, u, log, 1, root, best))
        t[0, 0, 0] += 1
        self.assertRaises(ValueError, replay, t, u, log, 1, root, best)

    def test_constant_and_invalid_inputs(self):
        zero = F(0)
        log = [[1, None, '0', [['1', '0', '0'], ['0', '0', '0']]]]
        self.assertTrue(replay(self.u, self.u, log, 0, zero, zero))
        log[0][1] = 0
        self.assertRaises(ValueError, replay, self.u, self.u, log, 0, zero, zero)
        for t, u in ((self.t.astype(float), self.u), (self.t, self.u[:1]),
                     (-self.t, self.u), (self.t * 0, self.u * 0),
                     (np.full_like(self.t, 2 ** 63, dtype=np.uint64),
                      np.full_like(self.u, 2 ** 63 - 1, dtype=np.int64))):
            self.assertRaises(ValueError, replay, t, u, [], 0, None, None)


if __name__ == '__main__':
    unittest.main()

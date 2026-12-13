"""Honour Thesis. Tiny stdlib-only checks, synthetic counts only."""
from itertools import product
from math import isclose, sqrt
from pathlib import Path
import os
import subprocess
import tempfile


def individual(rows, a, L, c):
    # Expand each total to actual unit weights. No use of the R formula.
    q, data = [], []
    for (n, *counts), x in zip(rows, a):
        assert n <= x <= n*L
        extra = x - n
        for _ in range(n):
            r = min(extra, L-1)
            extra -= r
            q.append(1 + r)
            data.append(counts)
        assert abs(extra) < 1e-10
    K = len(data[0][0])
    d, influence = 0, [0.]*len(q)
    for T, U, sign in [(0, 1, 1), (2, 3, -1)]:
        for k in range(K):
            num = sum(w*row[T][k] for w, row in zip(q, data))
            den = sum(w*row[U][k] for w, row in zip(q, data))
            d += sign * num / den
            for i, (w, row) in enumerate(zip(q, data)):
                influence[i] += sign*w*(row[T][k] - (num/den)*row[U][k])/den
    return (100/K) * (d - c * sqrt(sum(x*x for x in influence)))


def check(exe, rows, L, c, exact=None):
    K, tol = len(rows[0][1]), 0.001
    body = ''.join(' '.join(map(str, [n]+sum(counts, [])))+'\n'
                   for n, *counts in rows)
    grid = [[n*(1+(L-1)*i/8) for i in range(9)] for n, *_ in rows]
    grid_min = min(individual(rows, a, L, c) for a in product(*grid))
    previous = None
    for cap in (0, 15, 20000):
        payload = f'{len(rows)} {K} {L} {c} {tol} {cap}\n'+body
        fields = subprocess.check_output([exe], input=payload, text=True).split()
        low, high, nodes, *a = map(float, fields)
        assert len(a) == len(rows) and 0 <= nodes <= cap and low <= high
        assert isclose(individual(rows, a, L, c), high, abs_tol=1e-9)
        assert low <= grid_min + 1e-9
        if exact is not None:
            assert low <= exact + 1e-9 and exact <= high + 1e-9
        if previous is not None:
            assert low >= previous[0] - 1e-9 and high <= previous[1] + 1e-9
        previous = low, high
    assert high-low <= tol
    print(f'M={len(rows)} K={K} L={L} c={c} [{low:.8f}, {high:.8f}] expanded={int(nodes)}')


def main():
    with tempfile.TemporaryDirectory() as root:
        exe = Path(root)/'bracket'
        source = Path(__file__).resolve().with_name('bracket.cpp')
        subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3',
                        str(source), '-o', str(exe)], check=True)
        check(exe, [(7, [2], [3], [1], [9])], 5, 2, 100*5/9)
        cases = [(1, [1], [1], [0], [1]), (1, [0], [1], [1], [1])]
        check(exe, cases, 2, 0, -100/3)
        # x=a0/(a0+a1), D=100(2x-1), SE=200 sqrt(2) x(1-x).
        x = (1-1/(2*sqrt(2)))/2
        check(exe, cases, 5, 2, 100*(2*x-1)-400*sqrt(2)*x*(1-x))
        check(exe, [(3, *cases[0][1:]), (6, *cases[1][1:])], 5, 2.5)
        check(exe, [(3, [1, 0], [2, 0], [1, 1], [2, 2]),
                    (5, [3, 5], [3, 6], [0, 1], [1, 6]),
                    (2, [1, 3], [4, 4], [5, 1], [5, 3])], 2, 1.5)
        check(exe, [(2, [1], [2], [1], [2]), (3, [4], [5], [4], [5])], 5, 1.2, 0)
        unsupported = subprocess.run([exe], input='1 1 2 1 0.001 3\n2 0 0 1 1\n',
                                     text=True, capture_output=True)
        assert unsupported.returncode and 'unsupported class' in unsupported.stderr


if __name__ == '__main__':
    main()

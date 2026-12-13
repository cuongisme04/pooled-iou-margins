"""Tiny deterministic fixtures for references, paired contrasts and gate logic."""
from itertools import product
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C
import external as E
import summarise as S


def main():
    all_calls = set()
    for i in range(9):
        tasks = E.block(i)
        assert len(tasks) == (45 if i == 0 else (3932 if i <= 7 else 3931))
        assert not all_calls.intersection(tasks)
        all_calls.update(tasks)
        if i:
            assert set(t[2] for t in tasks) == set(range(45))
    assert all_calls == set(C.tasks()) and len(all_calls) == 31500
    assert E.block(0) == [(0,0,p) for p in range(45)]
    lo = np.array([[1.,-1.,-1.,-2.], [0.,-1.,2.,1.]])
    hi = np.array([[1.,-1.,1.,-2.], [0.,-1.,3.,1.]])
    v = np.array([[1.,2.,3.,np.nan], [0.,-1.,4.,1.]])
    b = np.array([[-1.,2.,-1.,1.], [0.,-1.,5.,1.]])
    assert S.describe(v,lo,hi)['returned'] == 7
    assert S.describe(v,lo,hi)['definite_miss'] == 3
    assert S.describe(v,lo,hi)['conditional_coverage'] == [1-3/7]*2
    assert S.decisions(v,lo,hi,0) == dict(positive=5, correct=[3,4],wrong=[1,2],unresolved_positive=1)
    w = np.array([[1,1],[2,0],[0,2]])
    x = S.contrast(v,b,lo,hi,0,w)
    assert x['correct_difference'] == [1/8,2/8] and x['error_difference'] == [-1/8,0.]
    assert x['extra_possible_error_rate'] == 1/8
    assert S.upper_guard(0,500) < .006 and S.upper_guard(0,500) > .0059
    assert S.upper_guard(.1,500) > .1 and S.upper_guard(1,500) == 1
    # Enumerate every admissible assignment for ambiguous references with opposing differences.
    a = np.array([[1,0,0,1], [1,1,1,0]])
    b = 1-a
    lo = np.full((2,4),-1.)
    hi = -lo
    y = S.contrast(a,b,lo,hi,0,w)
    ds = [(np.asarray(flags).reshape(2,4)*(a-b)).mean() for flags in product((0,1),repeat=8)]
    assert y['correct_difference'] == y['error_difference'] == [min(ds),max(ds)]
    # Tiny panel tests, no full simulation.
    C.PAIRS, C.DRAWS = ((0,1),(0,2),(1,2)), (7,4,4)
    refs = {(0,i,j):(1.,1.) for i,j in C.PAIRS}
    rows = {}
    for d in range(7):
        for p,(i,j) in enumerate(C.PAIRS):
            vals = {k:float(k in ('low','fixed_normal')) for k in C.METHODS}
            rows[0,d,p] = dict(**vals, status='ok', i=i, j=j, high=2., d=d, p=p, usable=1000, sq=.1)
    s, t = S.evaluate(rows,refs,0,'joint',reps=15)
    json.dumps([s,t],allow_nan=False)
    assert s['margins']['0']['sample_supported'] == 21
    assert s['margins']['1']['sample_open'] == 21
    assert s['margins']['2']['sample_ruled_out'] == 21
    assert s['margins']['0']['contrasts']['baseline']['gain_gate']
    assert not s['primary_pass']  # seven draws do not establish the 1% error gate
    print('PASS disjoint sharding, guarded error, ambiguous references, paired contrasts, abstention and thresholds')


if __name__ == '__main__':
    main()

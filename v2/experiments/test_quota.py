"""Small exact controls. Run with python3 -IB test_quota.py."""
from fractions import Fraction as F
from itertools import product,permutations
from random import Random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quota import split, feasible, solve, replay, vertex

def exhaustive(a,groups):
    # Every vertex has a group of 0/1 endpoints. At fixed t, fill all
    # other groups with endpoints and at most one interior entry each.
    vals=[]
    for t in {F(i,len(g)) for g in groups for i in range(len(g)+1)}:
        choices=[]
        for g in groups:
            b=len(g)*t
            v=[min(1,max(0,b-i)) for i in range(len(g))]
            choices.append({sum(x*a[i] for x,i in zip(v,p)) for p in permutations(g)})
        vals.append(min(map(sum,product(*choices))))
    return min(vals)
rng=Random(419)
n=0
for labs in [[1],[1,1,2],[5,6,6,5,6],[0,1,1,2,2,2],[1]*3+[2]*4]:
    groups=split(labs)
    for a in [[0]*len(labs),[-1]*len(labs),[1]*len(labs)]+[[rng.randrange(-25,26) for _ in labs] for j in range(30)]:
        z,d,p=solve(a,groups)
        assert p==exhaustive(a,groups)==replay(a,groups)
        for A in [F(1),F(5,4),F(3,2),F(7,4),F(2)]:
            w=vertex(a,groups,A)
            feasible(w,groups,A)
            if A>1:
                x=[d*A.denominator+q*(A.numerator-A.denominator) for q in z]
                assert all(w[i]*x[0]==w[0]*x[i] for i in range(len(x)))
            assert p>=sum(min(0,v) for v in a)
            n+=1
for w in [[2,1,1],[3,1,2],[1,1,0]]:
    try: feasible(w,split([1,1,2]),F(2))
    except AssertionError:continue
    raise AssertionError('bad witness accepted')
print(n,'exact objective/cap tests passed, 3 invalid weights rejected')

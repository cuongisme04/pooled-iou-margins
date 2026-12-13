"""Small grid and equality controls, no empirical inputs."""
import sys,random
from pathlib import Path
from itertools import product
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compare as m
import joint as J
rng=random.Random(1701)
for k in range(24):
    def model():
        u=[rng.randint(1,150) for j in range(2)]
        return [[rng.randint(0,x) for x in u],u]
    rows=[model()+model() for _ in range(3)]
    if k==0:rows=[([3],[5],[3],[5])]*3
    c=(F(196,100),F(0),F(183,50))[k%3]
    q=m.replay(rows,c)
    a,path=J.run(rows,2,c,8,trace=True)
    assert a['baseline']==q['base'] and a['low']==q['end'][1] and a['high']==q['end'][4]
    assert J.out(path[0][0],-1)==q['root'][1] and J.out(path[0][-1],1)==q['root'][4]
    assert q['splits']==len(path)-1
    b,line=m.mixture(J.prepare(rows),F(2))
    for w in product(range(4,9),repeat=3):
        d,s=J.witness(rows,w)
        assert b+F(sum(t*v for t,v in zip(line,w)),4*J.S)<=d
        assert F(q['end'][3])<=F(100,len(rows[0][0]))*(d-c*s)
print('24/24 frozen solver comparisons and 3000 mixture and adjusted witness checks pass')

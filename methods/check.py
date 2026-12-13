"""Run inside the extracted method packet. No real images or input data needed."""
from pathlib import Path
import os,subprocess,sys,hashlib,json,itertools
from fractions import Fraction as F
assert __debug__
root=Path(__file__).resolve().parent
stats=root/'research/external/stats'
stage=root/'sources/stage24'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lines=(root/'included.sha256').read_text().splitlines()
included={(root/n.split()[1]).resolve() for n in lines}
for line in lines:
    h,n=line.split()
    assert sha(root/n)==h,n
assert sha(stats/'freeze.json')=='d27f304c2185b443f568bf49291091aba0a544608f7789ffaadb8d9fa856f9b8'
lock=json.loads((stats/'freeze.json').read_bytes())
for path,h in lock['files'].items():
    p=stats/path
    if p.resolve() in included:
        assert sha(p)==h,path
for line in (stats/'stage.sha256').read_text().splitlines():
    h,n=line.split()
    assert sha(stage/n)==h,n
assert sha(root/'research/external/protocol.md')==lock['files']['../../../bdd/protocol.md']
assert sha(stats/'city_fit.json')==lock['city_fit_sha256']
os.environ.update(STAGE1_SCRIPTS=str(stage/'v10'),STAGE1_DIR=str(stage),STAGE2_DIR=str(stage),
                  P2_POLISH='50',P3_STARTS='4',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
for test in ['test_core.py','test_summary.py']:
    subprocess.run([sys.executable,'-IB',stats/test],check=True)
sys.path[:0]=[str(stats),str(stats.parent/'reference')]
import numpy as np
import core as C
import run
import reference as R
import summarise as S
C.dependencies()
rng=np.random.default_rng(126)
# Twenty-four units, two models, three classes. Each model classifies
# exactly the same 80 true pixels of each class in each unit.
counts=np.empty((24,2,3,3),dtype=np.int64)
for index in range(len(counts)):
    for h,v in enumerate([.81,.66]):
        for k in range(3):
            mass=v+rng.uniform(-.1,.1)
            probs=np.full(3,(1.-mass)/2);probs[k]=mass
            counts[index,h,k]=rng.multinomial(80,probs)
assert (counts.sum(3)==80).all()
t=counts.diagonal(axis1=2,axis2=3).copy()
u=counts.sum(2)+counts.sum(3)-t
a,b=run.loadfit(stats/'city_fit.json'),lock['budget']
assert a==lock['multipliers'] and b==8
r=C.row((0,0,0),t,u,C.CACHE['S'],C.CACHE['solve'],a,b)
assert r['status']=='ok' and r['i']==0
assert r['classic']<=r['baseline']<=r['low']<=r['fixed_normal']<=r['raw']
assert r['low']<=r['high'] and r['low']<=r['full']+1.e-7
p=R.prepare([(x[0],y[0],x[1],y[1]) for x,y in zip(t,u)])
lo,w=R.mixture(p,F(2))
hi=R.exact(t,u,w)
assert lo<=hi and r['raw']<=float(hi)+1.e-9
# On the first five units check the raw dual bound against a grid of
# feasible weights, for all three reweighting factors.
p=R.prepare([(x[0],y[0],x[1],y[1]) for x,y in zip(t[:5],u[:5])])
for L in map(F,C.FACTORS):
    q,w=R.mixture(p,L)
    assert q<=R.exact(t[:5],u[:5],w)
    for v in itertools.product([1,(1+L)/2,L],repeat=5):
        assert q<=R.exact(t[:5],u[:5],[int(8*x) for x in v])
print('Synthetic example at factor two, in points')
for key in ['D','classic','baseline','low','high','full','fixed_normal','city','linear','z']:
    print(f'{key:14s} {r[key]:.6f}')
print('First five units passed 729 feasible witness checks. Zero-event guard at 500 draws',S.upper_guard(0,500))
print('PASS. Synthetic method checks only. NumPy',np.__version__)

# Section S17.1. Two observed types, no calibration from the two rows.
sys.path.insert(0,str(root/'research/matched'))
import compare
rows=[((30,30),(90,90),(b,b),(120-b,120-b)) for b in (17,36)]
info=R.prepare(rows)
raw,vertex=R.mixture(info,F(2))
assert vertex==[1,2] and format(float(raw),'.6f')=='0.480752'
assert 100*(F(1,3)-F(17+2*36,103+2*84))==F(400,813)
example=compare.replay(rows,F('1.96'))
answer=[example['base'],example['root'][1],example['end'][1],example['end'][4]]
assert [format(x,'.6f') for x in answer]==['-41.152923','-36.764378','-23.986770','-16.718647']
print('S17.1 two-type raw plane, vertex, adjusted bounds',float(raw),vertex,answer)

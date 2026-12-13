"""Two one-pixel foreground inputs with a nonvertex adjusted minimum."""
from pathlib import Path
from math import sqrt
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joint import run
if not __debug__:raise RuntimeError('keep assertions enabled')
rows=[([1,0],[1,0],[0,0],[1,1]),([0,0],[1,1],[0,0],[1,1])]
factor,c=2,3
def adjusted(ratio):
    return 50/(1+ratio)-150*sqrt(2)*ratio/(1+ratio)**2
t=(3*sqrt(2)+1)/(3*sqrt(2)-1)
minimum=25-475*sqrt(2)/12
assert .5<t<2 and abs(adjusted(t)-minimum)<1e-10
assert minimum<min(adjusted(r) for r in [.5,1,2])
previous=(-float('inf'),float('inf'))
for depth in [0,2,8,32]:
    value=run(rows,factor,c,depth)
    low,high=value['low'],value['high']
    assert previous[0]<=low<=minimum<=high<=previous[1]
    assert value['classic']<=value['baseline']<=low
    previous=low,high
    print(f'{depth:2} splits  lower {low:9.5f}  exact {minimum:9.5f}  upper {high:9.5f}')

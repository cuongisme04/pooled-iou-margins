"""Compile the group solver and enclose the analytical two-image minima."""
import ctypes as ct
from pathlib import Path
from fractions import Fraction as F
from tempfile import TemporaryDirectory
import subprocess,sys,os
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from check_example import matrix,counts,exact_score
if not __debug__:
    raise RuntimeError("Use Python with assertions enabled")
src=root if (root/'boxes.cpp').is_file() else root.parent/'computation'
cpp=src/('boxes.cpp' if src==root else 'boxes2.cpp')
H=1<<24
S=10**13
I=ct.c_longlong
array=ct.POINTER(I)

def run(solve):
    solve.argtypes=[ct.c_int,ct.c_int,array,array,I,I,I,array,array]
    solve.restype=I
    rival=(matrix(18,11,20),)*2
    for (a,b,c),expected in zip([(14,9,-4),(2,-9,2)],(F(-1600,7533),F(800,9207))):
        lead=tuple(matrix(20+a*j,10+b*j,20+c*j) for j in (1,-1))
        assert exact_score(lead,F(2))-exact_score(rival,F(2))==expected
        pieces=counts(lead)+counts(rival)
        t,u=[(I*12)(*(v for cell in pieces for v in cell[i])) for i in (0,1)]
        weights=(I*2)(H,H)
        info=(I*2)()
        low=F(100*solve(2,3,t,u,2*H,10000,3*S//1000000,weights,info),3*S)
        assert H<=min(weights)<=max(weights)<=2*H
        z=F(weights[1],weights[0])
        high=exact_score(lead,z)-exact_score(rival,z)
        assert low<=expected<=high<=F(info[1]*100,3*S)
        assert high-low<=F(1,10000)
        print('group witness',list(weights),'bounds',float(low),float(high),'truth',str(expected))

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'group.so'
        for mode in ([],['-DPAIRED']):
            dest=path.with_stem('paired') if mode else path
            subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O2','-ftrapv','-fPIC','-shared',*mode,str(cpp),'-o',str(dest)],check=True)
            run(ct.CDLL(str(dest)).solve)

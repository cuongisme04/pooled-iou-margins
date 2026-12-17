"""Replay a saved certificate from authorised counts without calling the optimiser."""
import hashlib,json,sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify import components,score
from proof15 import decode
from centre import verify_centre

def main(source,output):
    if not __debug__:raise RuntimeError('Enable assertions')
    with np.load(source,allow_pickle=False)as raw:
        c=components(raw['T'].tolist(),raw['U'].tolist())
    report=json.loads((output/'report.json').read_bytes())
    assert score(c,[1]*len(c[0][0][0]))==F(report['D'])>0
    for k in ('base','edge'):
        if k not in report:continue
        r=report[k];path=output/(k+'.npz')
        if 'failure'in r:raise ValueError('No diagonal proof to check')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha']
        with np.load(path,allow_pickle=False)as z:at=F(str(z['radius']))
        L=F(r['factor'])
        assert L==2 if k=='base' else 1<L<=2
        lo,mark,hi=decode(c,path,L,at)
        assert F(r['upper'])==hi and F(r['lower'])==lo
        b=verify_centre(c,path,L,{'radius':str(at)})
        assert b==r['centred']
        if k=='edge':assert hi<=0
        print(k,'factor',float(L),'lower',float(lo),'upper',float(hi),'centred safe factor',float(F(b['radius'])))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))

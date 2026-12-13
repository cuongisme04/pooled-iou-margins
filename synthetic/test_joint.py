from pathlib import Path
import sys,random,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joint import run, F, envelope, S, witness
def independent(rows,w):
    k=len(rows[0][0]);n=len(rows)
    grad=[F(0)]*n
    score=F(0)
    for j in range(k):
        for h,sign in ((0,1),(2,-1)):
            t,u=[sum(x*r[b][j] for r,x in zip(rows,w)) for b in [h,h+1]]
            score+=sign*F(100*t,k*u)
            for i,r in enumerate(rows):
                grad[i]+=sign*F(100*w[i]*(r[h][j]*u-r[h+1][j]*t),k*u*u)
    return score,sum(x*x for x in grad)

def check(rows,L,c):
    result,path=run(rows,L,c,8,trace=True)
    assert result['low']>=result['baseline']>=result['classic']
    for a,b in zip(path,path[1:]):
        assert all(x<=y for x,y in zip(a[:3],b[:3])) and a[3]>=b[3]
    for w in itertools.product([4*L.denominator,3*L.denominator+L.numerator,2*(L.denominator+L.numerator),4*L.numerator],repeat=len(rows)):
        y,s=independent(rows,w)
        d,e=witness(rows,w)
        scale=F(100,len(rows[0][0]))
        assert d*scale==y and (e*scale)**2<=s
        for b,z in zip(path[-1],(c,F('1.96'),0)):
            assert y>=b and (y-b)**2>=z*z*s,(y,b,z,L,rows)
    return result
if __name__=='__main__':
    rng=random.Random(160)
    def pair(i):
        u=[rng.randint(int(i==0),120) for j in range(2)]
        return [[rng.randrange(x+1) for x in u],u]
    for i in range(18):
        check([pair(j)+pair(j) for j in range(3)],(F(5,4),F(2),F(5))[i%3],F(i,4))
    for L in [F(1),F(2),F(5)]:
        equal=[([1],[2],[1],[2])]*2
        v=check(equal,L,F(11,5))
        assert v['low']==v['high']==0
        check([([5000],[15000],[4969],[15031]),([5000],[15000],[10000],[10000])],L,F('1.96'))
    for data in [[([0],[0],[1],[1])],[([2],[1],[1],[1])]]:
        try:run(data,2,1,0)
        except ValueError:pass
        else:raise AssertionError
    assert envelope((F(0),[S]),[S],[1],[2],1,F(1))>F(-1)
    print('24 rational cases, invalid support and count tests, strict separation passed')

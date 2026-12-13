"""Fixed-budget power examples. Counts are constructed, with two balanced types."""
import sys
from fractions import Fraction as F
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joint import run

two = [([60,0],[120,60],[29,29],[91,91]),([0,60],[60,120],[29,29],[91,91])]
four = [([11]*4,[29]*4,[20,20,0,0],[20,20,40,40]),
        ([11]*4,[29]*4,[0,0,20,20],[40,40,20,20])]
def f(t):
    return ((1-t)/(2-t)+t/(1+t))/2
def g(t):
    return (t/(2-t)+(1-t)/(1+t))/2
def main():
    for types,formula,optimum in [(two,lambda t:100*(f(t)-F(29,91)),100*(F(13,40)-F(29,91))),
                                  (four,lambda t:100*(F(11,29)-g(t)),100*(F(11,29)-F(7,20)))]:
        assert formula(F(1,3))==formula(F(2,3))==optimum>0
        for n in (16,128,512):
            q,p=run(types*(n//2),2,0,8,trace=True)
            assert len(p)==9 and p[0][0]<=p[-1][0]<0<optimum<=p[-1][3]
            assert all(x[1]<=x[0]==x[2] for x in p)
            print(len(types[0][0]),n,'B, root, eight, upper, normal lower',
                  *(round(float(x),6) for x in (optimum,p[0][0],p[-1][0],p[-1][3],p[-1][1])))
if __name__=='__main__':
    main()

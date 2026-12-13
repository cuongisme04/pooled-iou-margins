"""Honour Thesis. Exact count arithmetic for the missing-type construction, no data files."""
from fractions import Fraction as Q
import json
from math import comb, sqrt

assert __debug__
def g(u):
    return 100*u/(20000-u)
def grad(u):
    return Q(2000000,(20000-u)**2)
def lead(p):
    return g((1-p)*5000)-g((1-p)*Q(9939,2)+p*10000)
def lower_tail(p,k,n=500):
    a,b=p.numerator,p.denominator
    return Q(sum(comb(n,i)*a**i*(b-a)**(n-i) for i in range(k+1)),b**n)

p=Q(1,500)
miss=(1-p)**500
ordinary=g(Q(5000))-g(Q(4970))
assert lead(p)>0>lead(2*p/(1+p)) and ordinary>Q('0.26613')
central=1-2*lower_tail(Q(1,2),199)
bad=2*lower_tail(Q(2,5),149)
spread2=grad(4970)**2/1000
boot2=grad(4969)**2*Q(3*14,17**2*1000)
pivot2=(g(Q(4970))-g(Q(4969)))**2/boot2
assert pivot2<83**2 and spread2<Q('0.000280')**2
assert ordinary-83*Q('0.000280')>Q('0.2428')
assert central>Q('.999994') and bad<Q('.00000272')
rank=1+999*Q(975,1000)
assert 975<rank<976
# A union over index sets of 25 independent draws.
boot_fail=comb(1000,25)*bad**25
fp=miss*central*(1-boot_fail)
assert fp>Q('0.3674') and Q('.05')/miss<Q('.1361')
result=dict(n=500,ordinary_min_pp=float(ordinary),lead_pp=float(lead(p)),
    witness_pp=float(lead(2*p/(1+p))),absence=float(miss),power_ceiling=float(Q('.05')/miss),
    centre=float(central),bad_boot_upper=float(bad),rank=float(rank),bad_25_upper=float(boot_fail),
    max_se=sqrt(spread2),min_boot_se=sqrt(boot2),max_pivot=sqrt(pivot2),
    min_limit=float(ordinary)-83*sqrt(spread2),false_positive_lower=float(fp))
print(json.dumps(result,indent=2))

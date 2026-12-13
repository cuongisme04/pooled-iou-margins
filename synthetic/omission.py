"""Honour Thesis F2. Exact checks for two balanced arrays, with stored search outputs."""
from fractions import Fraction as Q
from itertools import product
import json
from math import ceil, factorial, floor, sqrt
from statistics import NormalDist

if not __debug__:
    raise RuntimeError("Run without -O to enable checks")

# Archived observed-leader outputs. Other leads are computed from type counts.
# Entries are copies per type, nested loosened removals, D, and bootstrap lower limit.
ROWS = [(15, [12, 1, 0], -8.277155002629149, -20.945479289140195),
        (150, [79, 3, 0], -1.5106492622595806, -5.54853318786625)]
WEIGHTS = [(1, 1, 1), (40, 10, 30), (960, 990, 970)]
P, EPS = Q(1, 5), Q(1, 10**12)
ZL, ZH = Q('2.935199468865'), Q('2.935199468868')


def integral(z, m):
    # Integrate the Taylor polynomial of exp(-t^2/2) on [0,z].
    return sum((-1)**k * z**(2*k+1) / ((2*k+1) * 2**k * factorial(k)) for k in range(m+1))


pi_lo = Q('3.14159265358979323')
assert integral(ZH, 35) > 0
assert integral(ZL, 34)**2 < 2 * pi_lo * Q(299, 600)**2
assert integral(ZH, 35)**2 > 2 * (pi_lo + Q(1, 10**17)) * Q(299, 600)**2
z = NormalDist().inv_cdf(1 - .005 / 3)
assert ZL < z < ZH


def score(r, removed):
    a, b, c = (r - u for u in removed)
    n, l, t, u = 1000*(a+b+c), 40*a+10*b+30*c, 20*a+10*b, 21*c
    return 50*(t-u)*(Q(1, l) + Q(n-l, (n-t)*(n-u)))


def fractional(r, caps):
    # All caps are loss shares, including both class constraints.
    budget, fg, bg = caps
    l = 80*r*(1-fg)
    n = l + 2920*r*(1-bg)
    assert 2*l < n and n >= 3000*r*(1-budget)
    assert (n == 3000*r*(1-budget)) == (budget == P)
    a = (l - n/100 - 20*r)/30
    b = n/1000 - r - a
    removed = (r-a, r-b, 0)
    assert 0 <= a <= r and 0 <= b <= r and score(r, removed) < 0
    return score(r, removed), removed


def shares(r, removed, weights):
    total = r*sum(weights)
    p = Q(sum(w*m for w, m in zip(weights, removed)), total)
    var = sum(w*w*(m*(1-p)**2 + (r-m)*p*p) for w, m in zip(weights, removed)) / total**2
    truth = 3*sum(w*w*(s-P)**2 for w, s in zip(weights, (Q(1, 3), Q(4, 15), 0))) / sum(weights)**2
    cap = Q(round((.2 + z*sqrt(var))*10**12), 10**12)
    assert 0 < cap-EPS-P and (cap-EPS-P)**2 < ZL*ZL*var <= ZH*ZH*var < (cap+EPS-P)**2
    return cap, sqrt(3*r*var), sqrt(truth)


def whole(r, limits):
    # Compare the rational scores by cross products in the inner loop.
    cost, fg, bg = limits
    assert cost <= r
    count = 0
    best = None
    for i in range(cost+1):
        for j in range(cost-i+1):
            for k in range(cost-i-j+1):
                loss = 40*i + 10*j + 30*k
                if loss > fg or 1000*(i+j+k)-loss > bg:
                    continue
                count += 1
                n, l = 1000*(3*r-i-j-k), 80*r-loss
                t, u = 30*r-20*i-10*j, 21*(r-k)
                h = (n-t)*(n-u)
                num, den = 50*(t-u)*(h + l*(n-l)), l*h
                if best is None or num*best.denominator < den*best.numerator:
                    best, arg = Q(num, den), (i, j, k)
    assert score(r, arg) == best
    return best, arg, count


def greedy(r, limits):
    # All units cost one. Each extra start takes a copy of the same best first type.
    rule = (0, 0, 0)

    def moves(drop):
        for add in range(3):
            q = tuple(rule[h] + (h == add) - (h == drop) for h in range(3))
            if add != drop and min(q) >= 0 and max(q) <= r and all(
                    sum(a*b for a, b in zip(q, w)) <= u for w, u in zip(WEIGHTS, limits)):
                yield score(r, q), q

    while True:
        options = sorted([*moves(None), (score(r, rule), rule)])
        if sum(rule) == 0:
            assert r >= 10 and options[0][1] == (1, 0, 0)
        assert len(options) == 1 or options[1][0] > options[0][0]
        if options[0][1] == rule:
            break
        rule = options[0][1]
    assert all(d > score(r, rule) for h in range(3) for d, q in moves(h))
    return list(rule)


def bracket(a, b):
    assert a <= b
    return [floor(a*10**9)/10**9, ceil(b*10**9)/10**9]


def check(row):
    r, removed, lead, lb = row
    nominal = [2*r//5, 0, 0]
    est = score(r, nominal)
    target, witness = fractional(r, (P, P, P))
    assert witness == (r//3, 4*r//15, 0) and target == Q(-24208075, 90566944) < 0 < est
    caps, plugin, truth = zip(*(shares(r, nominal, w) for w in WEIGHTS))
    lo, hi = [tuple(x+d for x in caps) for d in (-EPS, EPS)]
    for corner in product(*zip(lo, hi)):
        fractional(r, corner)
    lower, upper = fractional(r, hi)[0], fractional(r, lo)[0]
    totals = [r*sum(w) for w in WEIGHTS]
    limits = [floor(t*x) for t, x in zip(totals, lo)]
    assert limits == [floor(t*x + Q(1, 10**9)) for t, x in zip(totals, hi)]
    assert greedy(r, [t*P for t in totals]) == nominal and greedy(r, limits) == removed
    best, arg, count = whole(r, limits)
    nested = score(r, removed)
    assert all(sum(m*v for m, v in zip(removed, w)) <= u for w, u in zip(WEIGHTS, limits))
    assert abs(nested-lead) < 1e-11 and lb < lower <= upper < best < nested < target
    return dict(n=3*r, nominal_removed=nominal, nominal_solver_pp=float(est),
                nominal_optimal_removed=list(map(int, witness)), nominal_optimum_pp=float(target),
                scaled_plugin_spreads=plugin, population_spreads=truth,
                budget_and_floors=[float(caps[0]), float(1-caps[1]), float(1-caps[2])],
                fractional_pp=bracket(lower, upper), feasible_whole_triples=count,
                whole_removed=arg, whole_pp=float(best), whole_exact_pp=str(best),
                nested_removed=removed, nested_pp=float(nested), archived_lower_pp=lb,
                nested_minus_whole_pp=float(nested-best),
                whole_minus_fractional_pp=bracket(best-upper, best-lower),
                nested_minus_fractional_pp=bracket(nested-upper, nested-lower))


if __name__ == '__main__':
    print(json.dumps([check(row) for row in ROWS], indent=2))

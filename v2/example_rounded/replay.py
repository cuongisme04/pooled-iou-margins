"""Independent rational replay of the two rounded proofs on the printed counts."""
from fractions import Fraction as Q
from itertools import product
from math import ceil, floor, isqrt
from pathlib import Path
import json
import sys

S, H, R = 10**18, 25 * 2**40, 10**36
STEP = Q(1, 2**20)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact(value):
    require(type(value) is str, "expected a fraction string")
    x = Q(value)
    require(str(x) == value, "noncanonical fraction")
    return x


def vector(xs, size, parse=None):
    require(type(xs) is list and len(xs) == size, "wrong array shape")
    if parse:
        return [parse(x) for x in xs]
    require(all(type(x) is int for x in xs), "expected integers")
    return xs


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def difference(a, b):
    return [x-y for x, y in zip(a, b, strict=True)]


def check_matrix(rows, diagonal):
    # Direct rational Schur complements, independent of the fitter's
    # fraction-free elimination. Round the reciprocal of each full column.
    inv = [ceil(Q(R, x)) for x in diagonal]
    a = [[Q((R*S if i == j else 0) - dot(inv, [x*y for x, y in zip(u, v)]))
          for j, v in enumerate(rows)] for i, u in enumerate(rows)]
    while a:
        require(a[0][0] > 0, "nonpositive Schur pivot")
        a = [[x - row[0]*y/a[0][0] for x, y in zip(row[1:], a[0][1:])]
             for row in a[1:]]


def score(classes, q):
    return Q(100, len(classes)) * sum(
        (-1)**j * Q(dot(t, q), dot(u, q))
        for pair in classes for j, (t, u) in enumerate(pair))


def replay(classes, p):
    require(set(p) == {"factor", "anchor", "scale", "diagonal", "tangent",
                       "lower", "upper", "coeff", "safe"}, "proof fields")
    A, safe = exact(p["factor"]), exact(p["safe"])
    require(1 < safe <= A-STEP and A <= 2 and A % STEP == safe % STEP == 0,
            "factor grid")
    n, k = len(classes[0][0][0]), len(classes)
    q = vector(p["anchor"], n)
    require(set(q) == {A.denominator, A.numerator}, "infeasible vertex")
    v = [Q(i, A.denominator) for i in q]
    upper = score(classes, q)
    require(upper == exact(p["upper"]) < 0, "feasible score")
    scales = vector(p["scale"], 2*k, exact)
    E = vector(p["diagonal"], n)
    require(min(scales + E) > 0, "nonpositive scale or diagonal")
    y = [Q(i, H) for i in vector(p["tangent"], n)]
    require(all(1 <= u+r <= A for u, r in zip(v, y)), "translation outside box")

    gradient, rows = [Q(0)]*n, []
    for pair in classes:
        x, beta = [], []
        for t, u in pair:
            den = dot(u, v)
            ratio = dot(t, v)/den
            x.append([(a-ratio*b)/den for a, b in zip(t, u)])
            beta.append([b/den for b in u])
        a = difference(*x)
        gradient = [g+Q(floor(S*b), S) for g, b in zip(gradient, a)]
        for h, l, G in [(a, beta[1], 1/sum(beta[1])),
                        (x[0], difference(*beta), 1/(sum(beta[0])*sum(beta[1])))]:
            scale = scales[len(rows)]
            root = 1 + isqrt(floor(S*S*G/(4*scale)))
            rows.append([floor(root*(scale*b+c)) for b, c in zip(h, l)])

    check_matrix(rows, E)
    error = Q(k*n, S)*(A-1) + Q(n, S*S)*(A-1)**2 * sum(
        2*sum(map(abs, row)) + n for row in rows)
    Z = [[Q(x, S) for x in row] for row in rows]
    Zy = [dot(row, y) for row in Z]
    slope = [g-2*dot(col, Zy) for col, g in zip(zip(*Z), gradient)]
    d = [Q(x, S) for x in E]
    points = Q(100, k)

    def polynomial(w):
        z = difference(w, v)
        return upper + points*(dot(Zy, Zy) - error + dot(slope, z)
                               - dot(d, [r*r for r in difference(z, y)]))

    m = (A+1)/2
    c0 = polynomial([m]*n)
    c1 = points*m*sum(abs(b-2*e*(m-u-r)) for b, e, u, r in zip(slope, d, v, y))
    c2 = points*m*m*sum(d)
    require(vector(p["coeff"], 3, exact) == [c0, c1, c2], "centred coefficients")

    def lower(cap):
        rho = (cap-1)/(cap+1)
        value = c0-c1*rho-c2*rho*rho
        # Enumerate only corners of the separable concave lower polynomial.
        corners = product((m*(1-rho), m*(1+rho)), repeat=n)
        require(value == min(map(polynomial, corners)), "corner minimum")
        return value

    require(lower(A) == exact(p["lower"]) <= upper, "outer lower bound")
    mark = lower(safe)
    require(mark > 0 >= lower(safe+STEP), "last strictly safe grid point")
    return safe, A, mark, upper


def verify(data):
    require(set(data) == {"T", "U", "original", "base", "edge"}, "fixture fields")
    T, U = [vector(data[key], 3, lambda group: vector(group, 2, lambda x: vector(x, 2)))
            for key in ("T", "U")]
    for g, h in zip(T, U):
        for t, u in zip(g, h):
            require(0 <= min(t) <= max(t) <= 8 and u == [16-t[1], 16-t[0]],
                    "inconsistent binary counts")
    classes = [[([g[j][k] for g in T], [h[j][k] for h in U])
                for j in range(2)] for k in range(2)]
    require(score(classes, [1]*3) == exact(data["original"]) > 0, "original lead")
    base, edge = (replay(classes, data[key]) for key in ("base", "edge"))
    require(base[1] == 2 and edge[0]+STEP == edge[1] < 2, "two-stage bracket")
    return base, edge


def unique(items):
    require(len(dict(items)) == len(items), "duplicate JSON key")
    return dict(items)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: replay.py [fixture.json | -]")
    src = sys.argv[1] if len(sys.argv) == 2 else Path(__file__).with_name("fixture.json")
    try:
        raw = sys.stdin.read() if src == "-" else Path(src).read_bytes()
        results = verify(json.loads(raw, object_pairs_hook=unique))
    except (ValueError, ArithmeticError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"REJECTED: {exc}")
    for name, (lo, hi, mark, witness) in zip(("base", "edge"), results):
        print(f"VERIFIED {name}   {lo} < first loss < {hi}")
        print(f"  lower at {lo} = {mark}")
        print(f"  witness at {hi} = {witness}")

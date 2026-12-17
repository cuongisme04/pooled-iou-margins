"""Exact, standard-library verification of the synthetic twofold comparison.

No optimiser, NumPy, proposal code or synthetic generator is imported.
"""
import json
import sys
from fractions import Fraction as F
from itertools import combinations
from math import ceil, floor, isqrt, sqrt
from pathlib import Path

N, K, PIXELS = 128, 19, 512 * 256
S, H, R = 10**18, 25 * 2**40, 10**36
GRID = 2**56
MARGINS = (F(0), F(1, 4), F(1, 2), F(1), F(2))
SCHEMA = "synthetic-twofold-1"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fields(obj, *names):
    require(type(obj) is dict and set(obj) == set(names), "missing or extra field")


def ints(xs, length):
    require(type(xs) is list and len(xs) == length and all(type(x) is int for x in xs),
            "expected a fixed-length integer vector")
    return xs


def exact(text):
    require(type(text) is str, "expected a fraction string")
    x = F(text)
    require(str(x) == text, "noncanonical fraction")
    return x


def dot(a, b):
    return sum(i*j for i, j in zip(a, b, strict=True))


def sub(a, b):
    return [x-y for x, y in zip(a, b, strict=True)]


def inputs(units, anchor):
    """Recreate all class intersections and unions, checking each image in order."""
    require(type(units) is list and len(units) == N, "unit count")
    require(set(ints(anchor, N)) == {1, 2}, "twofold anchor")
    classes = [[([], []), ([], [])] for _ in range(K)]
    errors = [[], []]
    areas = [0]*K
    for i, unit in enumerate(units):
        fields(unit, "id", "confusion", "T", "U", "weight")
        require(unit["id"] == f"u{i:03d}", "unit order")
        require(type(unit["weight"]) is int and unit["weight"] == anchor[i], "weight mapping")
        for key in ("confusion", "T", "U"):
            require(type(unit[key]) is list and len(unit[key]) == 2, "model dimension")
        for m, matrix in enumerate(unit["confusion"]):
            require(type(matrix) is list and len(matrix) == K, "confusion shape")
            actual = [sum(ints(row, K)) for row in matrix]
            require(min(map(min, matrix)) >= 0 and sum(actual) == PIXELS, "invalid pixel counts")
            if m == 0:
                truth = actual
                areas = [a+b for a, b in zip(areas, truth)]
            else:
                require(actual == truth, "ground truth differs between models")
            t = [matrix[j][j] for j in range(K)]
            u = [a + sum(col) - b for a, col, b in zip(actual, zip(*matrix), t)]
            require(t == ints(unit["T"][m], K) and u == ints(unit["U"][m], K), "count mismatch")
            errors[m].append(PIXELS - sum(t))
            for j in range(K):
                classes[j][m][0].append(t[j])
                classes[j][m][1].append(u[j])
    require(min(areas) > 0 and all(sum(u) > 0 for pair in classes for _, u in pair), "empty class")
    x, y = [[N*v - sum(row) for v in row] for row in errors]
    require(dot(x, y) > 0, "expected positive image error correlation")
    return classes, dict(ground_truth_pixels=areas, squared_error_correlation=str(
        F(dot(x, y)**2, dot(x, x)*dot(y, y))))


def scores(classes, w):
    return [F(100, K)*sum(F(dot(t, w), dot(u, w)) for t, u in col) for col in zip(*classes)]


def principal_minors(rows, diagonal):
    """Exact Schur test. Each reciprocal applies to a whole column outer product."""
    inv = [ceil(F(R, d)) for d in diagonal]
    weighted = [[a*b for a, b in zip(row, inv)] for row in rows]
    mat = [[(S*R if i == j else 0) - dot(u, v) for j, v in enumerate(rows)]
           for i, u in enumerate(weighted)]
    minors = []
    # Fraction-free elimination of the full symmetric matrix (Sylvester's test).
    previous = 1
    for i, row in enumerate(mat):
        pivot = row[i]
        require(pivot > 0, "nonpositive Schur pivot")
        minors.append(str(pivot))
        for trailing in mat[i+1:]:
            for j in range(i+1, len(rows)):
                q, rem = divmod(pivot*trailing[j] - trailing[i]*row[j], previous)
                require(rem == 0, "inexact Schur elimination")
                trailing[j] = q
        previous = pivot
    return minors


def quadratic(classes, w, upper, param, paired):
    """Derive each signed row directly from ratios, then reconstruct the polynomial."""
    fields(param, "scale", "diagonal", "translation")
    require(type(param["scale"]) is list and len(param["scale"]) == 2*K, "scale count")
    scales = list(map(exact, param["scale"]))
    e = ints(param["diagonal"], N)
    require(min(scales) > 0 and min(e) > 0, "nonpositive scale or diagonal")
    y = [F(x, H) for x in ints(param["translation"], N)]
    require(all(1 <= a+b <= 2 for a, b in zip(w, y)), "translation outside box")
    g, rows = [0]*N, []
    for pair in classes:
        x, beta = [], []
        for t, u in pair:
            den = dot(u, w)
            ratio = F(dot(t, w), den)
            x.append([(a - ratio*b)/den for a, b in zip(t, u)])
            beta.append([F(b, den) for b in u])
        diff = sub(*x)
        g = [old + floor(S*p) for old, p in zip(g, diff)]
        if paired:
            products = [(diff, beta[1], 1/sum(beta[1])),
                        (x[0], sub(*beta), 1/(sum(beta[0])*sum(beta[1])))]
        else:
            products = [(x[0], beta[0], 1/sum(beta[0])),
                        ([-v for v in x[1]], beta[1], 1/sum(beta[1]))]
        for a, b, cap in products:
            scale = scales[len(rows)]
            root = 1 + isqrt(floor(S*S*cap/(4*scale)))
            require((root-1)**2 <= S*S*cap/(4*scale) < root**2, "square root")
            rows.append([floor(root*(scale*p+q)) for p, q in zip(a, b)])

    minors = principal_minors(rows, e)
    linear_error = F(K*N, S)
    square_error = F(N, S*S)*sum(2*sum(map(abs, r)) + N for r in rows)
    z = [[F(x, S) for x in r] for r in rows]
    zy = [dot(r, y) for r in z]
    slope = [F(a, S)-2*dot(col, zy) for a, col in zip(g, zip(*z))]
    d = [F(v, S) for v in e]
    start = dot(zy, zy)-linear_error-square_error
    points = F(100, K)

    def term(i, endpoint):
        delta = endpoint-w[i]
        return slope[i]*delta-d[i]*(delta-y[i])**2

    def minimum(lo, hi):
        # The polynomial separates. Each concave summand is smallest at an endpoint.
        return upper + points*(start + sum(min(term(i, lo), term(i, hi)) for i in range(N)))

    mid = F(3, 2)
    c0 = minimum(mid, mid)
    c1 = points*mid*sum(abs(a-2*b*(mid-v-r)) for a, b, v, r in zip(slope, d, w, y))
    c2 = points*mid**2*sum(d)
    lower = minimum(1, 2)
    require(lower <= upper and c1 >= 0 and c2 > 0, "invalid lower profile")
    for factor in (F(1), F(5, 4), F(3, 2), F(7, 4), F(2)):
        rho = (factor-1)/(factor+1)
        require(minimum(mid*(1-rho), mid*(1+rho)) == c0-c1*rho-c2*rho*rho,
                "centred polynomial mismatch")
    def fixed(cap):
        return minimum(1, cap)

    def centred(cap):
        rho = (cap-1)/(cap+1)
        return c0-c1*rho-c2*rho*rho

    def last_safe(evaluate):
        # The lower profile is nonincreasing. Factor 1 is also the fallback
        # when the certificate cannot show positivity even there.
        step = F(1, 2**20)
        if lower > 0:
            factor = F(2)
        else:
            a, b = 2**20, 2**21
            while b > a+1:
                c = (a+b)//2
                if evaluate(c*step) > 0:
                    a = c
                else:
                    b = c
            factor = a*step
            require(evaluate(factor+step) <= 0, "safe profile interval")
        mark = evaluate(factor)
        require(factor == 1 or mark > 0, "unsafe grid point")
        return {"factor": str(factor), "mark": str(mark)}

    return dict(rounded_gradient=g, rounded_rows=rows, principal_minors=minors,
                fixed=last_safe(fixed), centred=last_safe(centred),
                linear_error=str(linear_error), square_error=str(square_error),
                coeff=list(map(str, (c0, c1, c2))), lower=str(lower))


def extremes(a, b):
    """Single-ratio endpoints by sorted prefixes. Check both residuals at zero."""
    A, B = sum(a), sum(b)
    require(B > 0 and min(a+b) >= 0, "bad nonnegative ratio")
    lo = hi = F(A, B)
    p, q = A, B
    # Put positive numerators with zero denominator last. Skip zero columns.
    order = sorted((y == 0, F(x, y) if y else F(0), x, y)
                   for x, y in zip(a, b) if x or y)
    for _, _, x, y in order:
        p += x
        q += y
        lo, hi = min(lo, F(p, q)), max(hi, F(3*A-p, 3*B-q))
    for select, ratio in ((min, lo), (max, hi)):
        residual = [x*ratio.denominator-y*ratio.numerator for x, y in zip(a, b)]
        require(sum(select(r, 2*r) for r in residual) == 0, "range residual")
    return lo, hi


def polygon(classes, w, gap):
    """Independently verify the polygon radius at the shared search vertex."""
    require(gap >= 0, "negative radius")
    total = sum(w)
    d = [3-2*x for x in w]
    a = [0]*N
    for (t, u), (s, z) in classes:
        T, U, B, Z = [dot(v, w) for v in (t, u, s, z)]
        x = [q*F(U, total) for q in extremes([1]*N, u)]
        y = [q*F(Z, total) for q in extremes([1]*N, z)]
        wedge = [q*F(U, Z) for q in extremes(z, u)]
        lines = ([(1, 0, h) for h in x] + [(0, 1, h) for h in y] +
                 [(1, -h, 0) for h in wedge])
        vertices = set()
        for (i, j, k), (l, m, n) in combinations(lines, 2):
            det = i*m-j*l
            if det:
                p, q = F(k*m-j*n, det), F(i*n-k*l, det)
                if x[0] <= p <= x[1] and y[0] <= q <= y[1] and wedge[0]*q <= p <= wedge[1]*q:
                    vertices.add((p, q))
        require(vertices, "empty range polygon")
        for i in range(N):
            left = F(t[i]*U-u[i]*T, U**2)
            right = F(s[i]*Z-z[i]*B, Z**2)
            a[i] += floor(GRID*min((p*left-q*right)*d[i] for p, q in vertices))
    scaled = gap*F(GRID*K, 100)
    require(sum(max(0, -r-scaled*b/total) for r, b in zip(a, d)) == scaled,
            "polygon radius residual")
    return a


def decision(original, feasible, lower, margin):
    if original <= margin:
        return "initial"
    if feasible <= margin:
        return "loss"
    return "protected" if lower > margin else "open"


def reconstruct(record):
    """Return an exact, JSON-serialisable transcript from counts and trial parameters."""
    require(record["schema"] == SCHEMA, "schema")
    w = record["anchor"]
    classes, info = inputs(record["units"], w)
    initial = scores(classes, [1]*N)
    feasible = scores(classes, w)
    D, upper = initial[0]-initial[1], feasible[0]-feasible[1]
    require(D > 0 and upper < D, "orientation or trivial witness")
    gap = exact(record["range_gap"])
    a = polygon(classes, w, gap)
    fits = record["fits"]
    fields(fits, "P", "I")
    P = quadratic(classes, w, upper, fits["P"], True)
    I = quadratic(classes, w, upper, fits["I"], False)
    bounds = {"R": upper-gap, "I": exact(I["lower"]), "P": exact(P["lower"])}
    decisions = {str(tau): {k: decision(D, upper, b, tau) for k, b in bounds.items()}
                 for tau in MARGINS}
    return dict(**info, initial_scores=list(map(str, initial)), witness_scores=list(map(str, feasible)),
                original=str(D), feasible=str(upper), n_doubled=w.count(2), polygon_coefficients=a,
                R=str(bounds["R"]), I=I, P=P, decisions=decisions)


def unique(kv):
    require(len(dict(kv)) == len(kv), "duplicate JSON key")
    return dict(kv)


def read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def verify(record):
    fields(record, "schema", "anchor", "units", "range_gap", "fits", "checked")
    r = reconstruct(record)
    # JSON type identity matters, including bool versus integer.
    require(json.dumps(r, sort_keys=True) == json.dumps(record["checked"], sort_keys=True),
            "incorrect stored verification output")
    return r


def show(r):
    # Only display calculations use floating point. Bounds are rounded outwards.
    def outward(s, op):
        p = op(exact(s)*10**8)
        return ("-" if p < 0 else "") + f"{abs(p)//10**8}.{abs(p)%10**8:08d}"

    print(f"VERIFIED synthetic, n={N}, K={K}, cap=2, doubled={r['n_doubled']}")
    print(f"Error correlation across units = {sqrt(exact(r['squared_error_correlation'])):.6f}")
    print("Original gap (nearest) =", f"{float(exact(r['original'])):.8f}")
    print("Feasible gap (up) =", outward(r["feasible"], ceil))
    print("R (down) =", outward(r["R"], floor))
    for key in ("I", "P"):
        print(key, "(down) =", outward(r[key]["lower"], floor),
              f"({len(r[key]['principal_minors'])} positive leading minors)")
    for margin, outcomes in r["decisions"].items():
        print("margin", margin, " ".join(f"{k}={v}" for k, v in outcomes.items()))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: check.py [certificate.json]")
    try:
        src = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name("certificate.json")
        show(verify(read(src)))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        sys.exit(f"REJECTED: {error}")

"""Independent Cityscapes 4/3 check. See CITY22.md.

Only the authorised count replay needs NumPy. Never serialise the private
cells, witnesses or proof tree. Run with python3 -IB, assertions enabled.
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json
import struct
import sys

if not __debug__:
    raise RuntimeError("Assertions are required")

HERE = Path(__file__).resolve().parent
BASE_SHA256 = "1ad2c5dc407014c6d0cf1a5ff3289eaa6eaf7d97c9d1b32d93d64b3b7163179e"
RECOVERY = {
    "city_replay.py": "3c8da72a041fd4b3fcb42e8a74130bd3f9f1ffa2cf47c3e2151816b184643e50",
    "quota.py": "0c357ecf49fa053eb7afe50231e958677e20adae7d8c31fcebf6812bf8bce1b6",
}
# Twofold direct group L and the digest of the exact reduced U fraction
# in attribution.json, panel cityframe, leader 4, trailer 3.
TARGET = F(13531600273, 25000000000)
CORNER_SHA256 = "2a5a4d5d86eb2be719812f877918d6d2037bcc2a57ee00c3128866ee571ecfe6"
RESULT_SHA256 = '3daec5e0a834abb6b40c66db9b4fe888bcc1d832fb07f869230b76ef0fc72a4b'
SCALE = 10**14
MAX_DEPTH, MAX_NODES = 20, 50000


def read(path):
    def unique(items):
        obj = dict(items)
        assert len(obj) == len(items), "Duplicate key"
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def commit(data):
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


def body(data):
    result = dict(data)
    if "job" in result:
        job = result.pop("job")
        assert type(job) is int and job > 0
    return result


def reference(directory):
    data = body(read(directory / "city_audit.json"))
    assert commit(data) == BASE_SHA256
    return data


def digest(*arrays):
    """Prior ordered array convention, implemented with standard-library pack."""
    h = sha256()
    for shape, entries in arrays:
        h.update(str(shape).encode("ascii"))
        for x in entries:
            h.update(struct.pack("<q", x))
    return h.hexdigest()


def pool(rows, weights):
    """Sum integer (intersection, union) rows with one weight per row."""
    assert rows and len(rows) == len(weights)
    return tuple((sum(w*t for w, (t, u) in zip(weights, col)),
                  sum(w*u for w, (t, u) in zip(weights, col))) for col in zip(*rows))


def regroup(t, u, city, weights, sizes):
    """Private in-memory city x weight cells. Flatten model first, then class."""
    assert len(t) == len(u) == len(city) == len(weights) == sum(sizes)
    assert len(sizes) == 3 and min(sizes) > 0
    assert all(type(w) is int and w > 0 for w in weights)
    assert max(weights) <= 2*min(weights)
    k = len(t[0][0])
    assert k > 0
    cells = {}
    for a, b, g, w in zip(t, u, city, weights):
        assert type(g) is int and 0 <= g < 3
        assert len(a) == len(b) == 2 and all(len(x) == k for x in (*a, *b))
        row = tuple(zip(a[0] + a[1], b[0] + b[1]))
        assert all(type(x) is type(y) is int and 0 <= x <= y <= 2048*1024 for x, y in row)
        cells.setdefault((g, w), []).append(row)
    totals, levels, grouped = [], [], []
    for g, n in enumerate(sizes):
        parts = [(w, rows) for (j, w), rows in cells.items() if j == g]
        assert sum(len(rows) for w, rows in parts) == n
        mass = sum(w*len(rows) for w, rows in parts)
        assert mass*len(weights) == n*sum(weights)
        subtotals = [pool(rows, [1]*len(rows)) for w, rows in parts]
        grouped.append(pool(subtotals, [1]*len(parts)))
        totals.extend(subtotals)
        levels.extend(w for w, rows in parts)
    base, shifted = pool(grouped, [1]*3), pool(totals, levels)
    assert all(y > 0 for x, y in base)
    return base, shifted, grouped


def gap(row):
    k = len(row)//2
    return F(100, k)*sum(F(x, y) - F(a, b) for (x, y), (a, b) in zip(row[:k], row[k:]))


def corners(groups, face, depth, i, j):
    """Scale a dyadic square by its common denominator for integer pooling."""
    d = 1 << depth
    assert 0 <= face < 3 and 0 <= i < d and 0 <= j < d
    points = []
    for a, b in product((0, 1), repeat=2):
        v = [d+i+a, d+j+b]
        v.insert(face, d)
        points.append(pool(groups, v))
    return points


def enclose(points):
    """Bound the continuous minimum, retaining the common corner coefficients.

    For a convex combination of the four corners, each ratio equals its
    interpolated corner ratios plus a sum over distinct corner pairs.
    Bound the signed pair corrections before combining the two models.
    """
    k = len(points[0])//2
    signs = [1]*k + [-1]*k
    low = [sum(SCALE*s*t//u for s, (t, u) in zip(signs, p)) for p in points]
    high = [-sum(-SCALE*s*t//u for s, (t, u) in zip(signs, p)) for p in points]
    ranges = [(min(b for a, b in col), max(b for a, b in col)) for col in zip(*points)]
    bound = min(low)
    for i, j in combinations(range(4), 2):
        correction = 0
        for s, (a, b), (x, y), (small, large) in zip(signs, points[i], points[j], ranges):
            # s (b-y) (a/b-x/y) / U(w). Python // floors even if negative.
            num = s*(b-y)*(a*y-x*b)
            correction += SCALE*num//(b*y*(small if num < 0 else large))
        bound = min(bound, (low[i] + low[j] + correction)//2)
    return F(100*bound, k*SCALE), F(100*min(high), k*SCALE)


def certify(groups, target):
    """Cover all three choices of minimum city, failing on any open box."""
    assert len(groups) == 3 and len(groups[0]) % 2 == 0
    assert all(len(r) == len(groups[0]) and all(0 <= t <= u for t, u in r) for r in groups)
    assert all(u > 0 for t, u in pool(groups, [1]*3))
    proof = sha256()
    nodes = leaves = deepest = 0
    lower = upper = F(101)
    corner = F(101)
    for face in range(3):
        stack, area = [(0, 0, 0)], 0
        while stack:
            depth, i, j = stack.pop()
            nodes += 1
            assert nodes <= MAX_NODES, "Subdivision limit, no certificate"
            deepest = max(deepest, depth)
            points = corners(groups, face, depth, i, j)
            if depth == 0:
                corner = min(corner, *map(gap, points))
            lo, hi = enclose(points)
            assert lo <= hi and hi >= target, "Invalid enclosure or refuted target"
            upper = min(upper, hi)
            proof.update(f"{depth} {lo} {hi}\n".encode("ascii"))
            if lo >= target:
                lower = min(lower, lo)
                leaves += 1
                area += 4**(MAX_DEPTH-depth)
            else:
                assert depth < MAX_DEPTH, "Depth limit, no certificate"
                stack.extend((depth+1, 2*i+a, 2*j+b) for a, b in product((0, 1), repeat=2))
        assert area == 4**MAX_DEPTH
    assert 4*leaves == 3*nodes + 3 and target <= lower <= upper and lower <= corner
    return dict(group_lower=str(lower), group_upper=str(upper), faces=3, nodes=nodes,
                leaves=leaves, max_depth=deepest, proof_sha256=proof.hexdigest(),
                corner_sha256=sha256(str(corner).encode("ascii")).hexdigest())


def fixed_fields(record):
    prior = record["witness"]
    return dict(base_sha256=BASE_SHA256, group_target=str(TARGET), **{
        name: prior[name] for name in ("pair_sha256", "group_sha256", "weight_sha256",
                                       "archive_sha256", "original_gap", "weighted_gap")})


def verify(data, record):
    """Check the scalar receipt and its commitments, without claiming a count replay."""
    row = body(data)
    result = row.pop("result_sha256")
    assert result == commit(row) and (RESULT_SHA256 is None or result == RESULT_SHA256)
    fixed = fixed_fields(record)
    assert set(row) == set(fixed) | {"group_lower", "group_upper", "faces", "nodes",
                                    "leaves", "max_depth", "proof_sha256", "corner_sha256"}
    assert all(row[key] == value for key, value in fixed.items())
    assert row["corner_sha256"] == CORNER_SHA256
    assert len(row["proof_sha256"]) == 64 and len(bytes.fromhex(row["proof_sha256"])) == 32
    assert all(type(row[k]) is int for k in ("nodes", "leaves", "faces", "max_depth"))
    assert row["faces"] == 3 and 3 <= row["nodes"] <= MAX_NODES
    assert 4*row["leaves"] == 3*row["nodes"] + 3 and 0 <= row["max_depth"] <= MAX_DEPTH
    assert F(row["original_gap"]) > F("0.5414") >= F(row["group_upper"]) >= F(row["group_lower"])
    assert TARGET > F("0.5412") > 0 > F(row["weighted_gap"]) and F(row["group_lower"]) >= TARGET
    return result


def check_counts(t, u, city, directory, record, saved=None):
    """Recover only the candidate with earlier code. Rebuild both checks here."""
    for file, expected in RECOVERY.items():
        assert sha256((directory / file).read_bytes()).hexdigest() == expected
    sys.path.insert(0, str(directory))
    import city_replay
    assert t.shape == u.shape == (500, 2, 19) and city.shape == (500,)
    assert all(x.dtype.kind in "iu" for x in (t, u, city))
    vectors, checks = city_replay.recover(t, u, city)
    assert checks == record["witness"] and (saved is None or saved == vectors)
    w = vectors["2"]
    assert digest((t.shape, t.flat), (u.shape, u.flat)) == checks["pair_sha256"]
    assert digest((city.shape, city.flat)) == checks["group_sha256"]
    assert digest(((500,), w)) == checks["weight_sha256"]
    base, shifted, groups = regroup(t.tolist(), u.tolist(), city.tolist(), w, (267, 59, 174))
    # Check the same pairing and the original pools in every class, before division.
    for j, model in enumerate((4, 3)):
        prior = record["models"][model-1]
        span = slice(j*19, (j+1)*19)
        for key, pooled in (("original", base), ("weighted", shifted)):
            assert list(map(list, pooled[span])) == prior[key+"_totals"]
        grouped = [p for group in groups for p in group[span]]
        a, b = zip(*grouped)
        assert digest(((3, 19), a), ((3, 19), b)) == prior["grouped_sha256"]
    assert str(gap(base)) == checks["original_gap"] and str(gap(shifted)) == checks["weighted_gap"]
    row = dict(**fixed_fields(record), **certify(groups, TARGET))
    row["result_sha256"] = commit(row)
    verify(row, record)
    return row


def selftest():
    def reject(fn, *args):
        try:
            fn(*args)
        except AssertionError:
            return
        raise AssertionError("Accepted a corrupt fixture")

    # Three copies of the two-observation example from the supplement.
    t = [[[80], [50]], [[20], [46]]]*3
    u = [[[100], [100]], [[80], [92]]]*3
    city, w, sizes = [0, 0, 1, 1, 2, 2], [1, 2]*3, (2, 2, 2)
    a, b, g = regroup(t, u, city, w, sizes)
    assert gap(a) == F(50, 9) and gap(b) == F(-50, 13)
    assert a == ((300, 540), (288, 576)) and b == ((360, 780), (426, 852))
    assert certify(g, F(5))["nodes"] == 3
    reject(regroup, t, u, city, [1, 3]*3, sizes)
    reject(regroup, t, u, city, [1, 1, 2, 2, 1, 2], sizes)
    reject(regroup, t, u, city, [0, 1]*3, sizes)
    reject(regroup, t, u, [0]*6, w, sizes)
    reject(regroup, [[[101], [50]]] + t[1:], u, city, w, sizes)
    reject(regroup, t, u, city, w[:-1], sizes)
    reject(certify, [((0, 0), (1, 1))]*3, F(0))

    # x = first weight / sum of other two. The gap in points is
    # 100*(1/2 + 1/(2*x+2) - 2/(x+13/5)), minimised at x=3/5.
    # Every root corner misses the minimum of 18.75. A vertex-only
    # check would wrongly certify 18.76. Move this case to every face.
    interior = [((5, 10), (0, 10)), ((10, 10), (20, 26)), ((10, 10), (20, 26))]
    assert gap(pool(interior, [6, 5, 5])) == F("18.75")
    for _ in range(3):
        for face in range(3):
            points = corners(interior, face, 0, 0, 0)
            lo, hi = enclose(points)
            assert F("18.76") < min(map(gap, points)) <= hi
            for x, y in product(range(8, 17), repeat=2):
                weights = [x, y]
                weights.insert(face, 8)
                assert lo <= gap(pool(interior, weights))
        result = certify(interior, F("18.74"))
        assert result["nodes"] > 3 and F(result["group_lower"]) <= F("18.75") <= F(result["group_upper"])
        reject(certify, interior, F("18.76"))
        interior = interior[1:] + interior[:1]


def main(args):
    if args == ["selftest"]:
        selftest()
        print("Synthetic pooling, corruption and continuous enclosure checks passed.")
    elif args[:1] == ["verify"] and len(args) in (1, 2, 3):
        path = Path(args[1]) if len(args) >= 2 else HERE / "city_audit22.json"
        result = verify(read(path), reference(Path(args[2]) if len(args) == 3 else HERE))
        print("Scalar consistency only. Result SHA-256", result)
    elif args[:1] == ["replay"] and len(args) in (2, 3):
        import numpy as np
        record = reference(HERE)
        path = Path(args[2]) if len(args) == 3 else HERE / "city_audit22.json"
        receipt = read(path)
        verify(receipt, record)
        with np.load(args[1], allow_pickle=False) as f:
            assert sorted(f.files) == ["T", "U", "city"]
            t, u, city = (f[k] for k in ("T", "U", "city"))
        assert t.ndim == 3 and u.shape == t.shape and t.shape[1] in (2, 10)
        if t.shape[1] == 10:
            t, u = t[:, [3, 2]], u[:, [3, 2]]
        assert check_counts(t, u, city, HERE, record) == body(receipt)
        print("Verified the fixed-share reversal and continuous city-only bound from counts.")
    else:
        raise SystemExit("Use selftest, verify [RECEIPT [BASE_DIR]] or replay COUNTS.npz [RECEIPT]")


if __name__ == "__main__":
    main(sys.argv[1:])

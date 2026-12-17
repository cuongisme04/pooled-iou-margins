"""Honour Thesis. Reconstruct the Cityscapes 4/3 witness from authorised counts.

Run with Python -IB. No individual counts, labels or weights are written.
The proposal and carry rule follow v1.19 fixed19.search and fixed19.run.
"""
import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quota import feasible, split, vertex

if not __debug__:
    raise RuntimeError("Run this checker without optimisation")

PAIR = (4, 3)
SIZES = [267, 59, 174]
CAPS = [F(i, 4) for i in range(5, 9)]
# Published numerical column order is leader first, independent of source labels.
PAIR_HASHES = [
    "b219155bd9c46ac288dc889dc858160738a03b95a1ef79eb7f5d65cd7875cab0",
    "0665cfe3bd8eb061f730920e45d5c9184158c5fba2b66c1edf090965fa4ef7c1",
]
GROUP_HASHES = [
    "c89410fdcc1d6eb484fd4c1ea98dced57a7da3b832dd44b5810746b7f6776464",
    "2609124796efa51bbdb4624621bc783ee0c0388d8a13778860ac9b94d1442014",
]
ARCHIVE = "08097d4c58cc24a881f5e4a9e5b3c03d900c18b92cf0b483b29b32386d2ffbc1"


def digest(*arrays):
    """SHA-256 of (Python shape text, signed little-endian int64 C bytes) per array."""
    h = hashlib.sha256()
    for x in arrays:
        x = np.asarray(x)
        h.update(str(x.shape).encode("ascii"))
        h.update(x.astype("<i8").tobytes(order="C"))
    return h.hexdigest()


def groups_for(labels):
    y = np.asarray(labels)
    assert y.shape == (500,) and y.dtype.kind in "iu"
    assert np.unique(y).tolist() == [0, 1, 2]
    groups = split(y.tolist())
    assert list(map(len, groups)) == SIZES
    return groups


def collapse(x, groups):
    return np.stack([x[g].sum(axis=0) for g in groups])


def validate(t, u, nmodels):
    assert t.shape == u.shape == (500, nmodels, 19)
    assert t.dtype.kind in "iu" and u.dtype.kind in "iu"
    assert t.min() >= 0 and (u >= t).all() and u.max() <= 2048 * 1024
    assert (u.astype(np.int64).sum(axis=0) > 0).all()
    return tuple(np.ascontiguousarray(a, dtype=np.int64) for a in (t, u))


def totals(t, u, weights):
    """Exact pooled (intersection, union) for one model, each row a class."""
    assert len(weights) == len(t) == len(u) and min(weights) >= 1
    assert all(type(x) is int for x in weights)
    assert int(u.max()) * sum(weights) < 2**63
    w = np.asarray(weights, dtype=np.int64)
    return np.stack((w @ t, w @ u), axis=1).tolist()


def score(pooled):
    return F(100, len(pooled)) * sum(F(a, b) for a, b in pooled)


def gap(t, u, w):
    return score(totals(t[:, 0], u[:, 0], w)) - score(totals(t[:, 1], u[:, 1], w))


def search(t, u, groups, cap):
    n, _, k = t.shape
    x, y = (a.reshape(n, -1).astype(float) for a in (t, u))
    s = np.r_[np.ones(k), -np.ones(k)] * 100 / k
    seen = set()
    best = chosen = None
    w = [1] * n
    for step in range(13):
        if tuple(w) in seen:
            break
        seen.add(tuple(w))
        feasible(w, groups, cap)
        value = gap(t, u, w)
        if best is None or value < best:
            best, chosen = value, w
        if step < 12:
            a = np.array(w, dtype=float)
            d = a @ y
            q = (a @ x) / d
            w = vertex(x @ (s / d) - y @ (q * s / d), groups, cap)
    return best, chosen, len(seen)


def recover(t, u, labels):
    """Recover all four stored witnesses, returning them only to the caller in memory."""
    t, u = validate(t, u, 2)
    groups = groups_for(labels)
    assert [digest(t[:, i], u[:, i]) for i in (0, 1)] == PAIR_HASHES
    tg, ug = (collapse(x, groups) for x in (t, u))
    assert [digest(tg[:, i], ug[:, i]) for i in (0, 1)] == GROUP_HASHES
    selected = [1] * len(t)
    upper = original = gap(t, u, selected)
    history, vectors = [], {}
    for cap in CAPS:
        direct, trial, count = search(t, u, groups, cap)
        if direct < upper:
            upper, selected = direct, trial
        feasible(selected, groups, cap)
        assert gap(t, u, selected) == upper
        vectors[str(cap)] = selected
        history.append(dict(cap=str(cap), evaluations=count, direct=str(direct), upper=str(upper)))
    raw = (json.dumps(vectors, allow_nan=False, indent=1) + "\n").encode("ascii")
    assert hashlib.sha256(raw).hexdigest() == ARCHIVE, "v1.19 witness archive did not match"
    assert original > 0 > upper
    checks = dict(original_gap=str(original), weighted_gap=str(upper), search=history,
                  archive_sha256=ARCHIVE, weight_sha256=digest(selected),
                  group_sha256=digest(labels), pair_sha256=digest(t, u),
                  sizes=SIZES, group_sums=[sum(selected[j] for j in g) for g in groups],
                  weight_sum=sum(selected), minimum=min(selected), maximum=max(selected))
    return vectors, checks


def model_record(model, t, u, w, groups):
    """Only panel-wide class totals. Withhold both tables for any sparse nonzero cell."""
    before = totals(t, u, [1] * len(t))
    after = totals(t, u, w)
    supports = np.count_nonzero(np.stack([t, u]), axis=1)
    adequate = bool(((supports == 0) | (supports >= 5)).all())
    return dict(model=model, count_sha256=digest(t, u),
                grouped_sha256=digest(collapse(t, groups), collapse(u, groups)),
                original=str(score(before)), weighted=str(score(after)),
                original_totals=before if adequate else None, weighted_totals=after if adequate else None)


def replay(path, reference):
    """Compare an ordered B3/B2 pair or a full model panel to the saved audit."""
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == {"T", "U", "city"}
        t, u, labels = (f[k] for k in ("T", "U", "city"))
    assert t.ndim == 3 and t.shape[1] in (2, 10)
    models = PAIR if t.shape[1] == 2 else tuple(range(1, 11))
    t, u = validate(t, u, len(models))
    cols = [models.index(i) for i in PAIR]
    vectors, checks = recover(t[:, cols], u[:, cols], labels)
    record = json.loads(Path(reference).read_bytes())
    assert checks == record["witness"]
    groups = groups_for(labels)
    for col, model in enumerate(models):
        observed = model_record(model, t[:, col], u[:, col], vectors["2"], groups)
        assert observed == record["models"][model - 1]
    print("Verified archived Cityscapes 4/3 witness and pooled scores for", len(models), "models")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 -IB city_replay.py AUTHORISED_COUNTS.npz city_audit.json")
    replay(*sys.argv[1:])

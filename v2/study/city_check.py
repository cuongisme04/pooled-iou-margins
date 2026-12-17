"""Honour Thesis. Independent exact recount of the Cityscapes aggregate release.

Standard library only. INPUTS, MODELS and SEARCH derive from the previous
source hashes, v1.16 orientation and v1.19 quota scalar rows. RECORD pins the
new aggregate evidence after removing the scheduler field, if present.
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import struct
import sys

if not __debug__:
    raise RuntimeError("Enable assertions to check this record")

INPUTS = "4695b02e2b63327e353a33d2a4aae1da59aaf045b515bc4d0b34c435fc753043"
MODELS = "0ba0a43aa8524e1fe12e42421e3c5a01da1d1c959b612a8a2c3cdc40a0f2fe80"
SEARCH = "48fb5777f30e72f260ff2e3a004b141afc50dcae2179c808039735f315a05d34"
ARCHIVE = "08097d4c58cc24a881f5e4a9e5b3c03d900c18b92cf0b483b29b32386d2ffbc1"
RECORD = "1ad2c5dc407014c6d0cf1a5ff3289eaa6eaf7d97c9d1b32d93d64b3b7163179e"
NAMES = ["SegFormer B" + str(i) for i in range(6)] + [
    "Mask2Former Swin-T", "Mask2Former Swin-S", "Mask2Former Swin-L", "OneFormer Swin-L"]


def commitment(x):
    text = json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


def unique(pairs):
    v = dict(pairs)
    assert len(pairs) == len(v), "duplicate JSON key"
    return v


def fraction(text):
    assert type(text) is str
    value = F(text)
    assert str(value) == text
    return value


def positive(x):
    return type(x) is int and x > 0


def recount(data):
    data = dict(data)
    if "job" in data:
        assert positive(data.pop("job"))
    assert set(data) == {"sha256", "witness", "models", "original_order", "weighted_order", "flips", "ties"}
    assert commitment(data["sha256"]) == INPUTS
    w = data["witness"]
    assert set(w) == {"original_gap", "weighted_gap", "search", "archive_sha256", "weight_sha256",
                      "group_sha256", "pair_sha256", "sizes", "group_sums", "weight_sum", "minimum", "maximum"}
    assert w["archive_sha256"] == ARCHIVE and commitment(w["search"]) == SEARCH
    for field in ("pair_sha256", "weight_sha256"):
        assert re.fullmatch("[0-9a-f]{64}", w[field])
    ns = [267, 59, 174]
    assert w["sizes"] == ns and len(w["group_sums"]) == len(ns)
    # Lexicographically sorted frame keys put all three cities in consecutive blocks.
    groups = sha256(b"(500,)")
    for i, n in enumerate(ns):
        groups.update(struct.pack("<q", i) * n)
    assert w["group_sha256"] == groups.hexdigest()
    lo, hi, total = w["minimum"], w["maximum"], w["weight_sum"]
    assert all(positive(x) for x in [lo, hi, total, *w["group_sums"]])
    assert lo < hi <= 2 * lo and 500 * lo < total < 500 * hi
    assert sum(w["group_sums"]) == total
    for n, mass in zip(ns, w["group_sums"]):
        assert F(mass, n) == F(total, 500)
    assert len(data["models"]) == 10
    original, weighted, identities = {}, {}, []
    for i, row in enumerate(data["models"], 1):
        assert set(row) == {"model", "count_sha256", "grouped_sha256", "original", "weighted",
                            "original_totals", "weighted_totals"}
        assert row["model"] == i
        identities.append([i, row["count_sha256"], row["grouped_sha256"], row["original"]])
        original[i] = fraction(row["original"])
        weighted[i] = fraction(row["weighted"])
        assert all(0 <= v <= 100 for v in (original[i], weighted[i]))
        base, shifted = row["original_totals"], row["weighted_totals"]
        assert isinstance(base, list) and isinstance(shifted, list)
        assert len(base) == len(shifted) == 19
        for (a, b), (x, y) in zip(base, shifted):
            assert all(type(v) is int for v in (a, b, x, y))
            assert 0 <= a <= b <= 500 * 2048 * 1024 and b > 0
            assert 0 <= x <= y <= total * 2048 * 1024 and y > 0
            assert lo * a <= x <= hi * a and lo * b <= y <= hi * b
            assert lo * (b - a) <= y - x <= hi * (b - a)
        for pairs, expected in [(base, original[i]), (shifted, weighted[i])]:
            # Add the integer class fractions without NumPy or the search implementation.
            num, den = 0, 1
            for a, b in pairs:
                num, den = b * num + den * a, den * b
            assert F(100 * num, 19 * den) == expected
    assert commitment(identities) == MODELS
    assert original[4] - original[3] == fraction(w["original_gap"]) > 0
    running = fraction(w["original_gap"])
    for step in w["search"]:
        running = min(running, fraction(step["direct"]))
        assert running == fraction(step["upper"])
    assert weighted[4] - weighted[3] == fraction(w["weighted_gap"]) == running < 0
    assert len(set(original.values())) == 10
    initial = sorted(original, key=original.get, reverse=True)
    final = sorted(weighted, key=weighted.get, reverse=True)
    assert data["original_order"] == initial and data["weighted_order"] == final
    flips, ties = [], []
    for a, b in combinations(initial, 2):
        if weighted[a] < weighted[b]:
            flips.append([a, b])
        elif weighted[a] == weighted[b]:
            ties.append([a, b])
    assert [4, 3] in flips and data["flips"] == sorted(flips) and data["ties"] == sorted(ties)
    assert commitment(data) == RECORD
    return original, weighted


def main(path):
    data = json.loads(Path(path).read_bytes(), object_pairs_hook=unique)
    original, weighted = recount(data)
    w = data["witness"]
    print("Checked 20 scores, 45 pairs and four archived search records.")
    print("Group masses", w["group_sums"], "at mean", F(w["weight_sum"], 500))
    print("Number | Model | Original | Weighted")
    for i in data["weighted_order"]:
        print(f"{i:2} | {NAMES[i-1]} | {float(original[i]):.9f} | {float(weighted[i]):.9f}")
    print("Original order", data["original_order"], "weighted order", data["weighted_order"])
    print("Flips", data["flips"], "ties", data["ties"])
    print("4/3 gap", float(original[4] - original[3]), "to", float(weighted[4] - weighted[3]))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python3 -IB city_check.py [city_audit.json]")
    main(sys.argv[1] if len(sys.argv) == 2 else Path(__file__).with_name("city_audit.json"))

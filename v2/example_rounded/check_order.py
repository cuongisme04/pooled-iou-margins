"""Compare authorised BDD100K 10/9 inputs and optional witnesses to saved hashes."""
import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

STEMS = "ce2426b6103567ef0c24568bf6b6a888420c3d0f5f2d13def9c3d4c3f2b786b5"
COUNTS = ("1001507f6863b1e3bf56eeed314e2287281dd85a4213883653bd3b07aecc5118",
          "5b1a820a051d9347a41a52cc232b142bd41e0ccf50168fa11c04d5719ccb5dbc")
WEIGHTS = {
    "base": "4dace37d1e6341a0226c0b8679ae1821b93504c66daeb74d4f935c47aa4afc70",
    "edge": "23bbb1e43d0c7b537f73e60494fb13212a9b458899be9bb796d344170a56d59e",
    "5/4": "51a4138ddb58b34e3c59b1e9b268c3a0b5565dc5ed61fd9cc9f384db1e27b3d7",
}


def match(actual, expected, name):
    if actual != expected:
        raise ValueError(f"{name} mismatch")
    print("MATCH", name)


def fingerprint(t, u):
    h = sha256()
    for x in (t, u):
        h.update(str(x.shape).encode("ascii"))
        h.update(x.astype("<i8").tobytes(order="C"))
    return h.hexdigest()


def check_weights(q, name):
    if q.shape != (6994,) or q.dtype.kind not in "iu":
        raise ValueError("expected 6994 integer weights")
    match(sha256(q.astype("<i8").tobytes()).hexdigest(), WEIGHTS[name], name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stems", type=Path)
    ap.add_argument("pair", type=Path)
    ap.add_argument("proof", type=Path, nargs="?")
    args = ap.parse_args()
    match(sha256(args.stems.read_bytes()).hexdigest(), STEMS, "eligible stems")
    with np.load(args.pair, allow_pickle=False) as a:
        t, u = a["T"], a["U"]
    for x in (t, u):
        if x.shape != (6994, 2, 19) or x.dtype.kind not in "iu":
            raise ValueError("expected integer counts of shape (6994, 2, 19)")
        if x.min() < 0 or x.max() > 720*1280:
            raise ValueError("counts outside image size")
    for j, digest in enumerate(COUNTS):
        match(fingerprint(t[:, j], u[:, j]), digest, f"model {10-j} counts")
    if args.proof:
        for name in ("base", "edge"):
            with np.load(args.proof / (name+".npz"), allow_pickle=False) as p:
                check_weights(p["anchor"], name)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pools import Minimise, lead
        t, u = t.astype(np.int64), u.astype(np.int64)
        q = Minimise(t, u).trial(Fraction(5, 4))
        check_weights(q, "5/4")
        value = lead(t, u, q)
        if abs(value - Fraction("-0.12817")) >= Fraction("0.000005"):
            raise ValueError("5/4 witness score mismatch")
        print(f"5/4 feasible lead {float(value):.5f} points")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"REJECTED: {exc}")

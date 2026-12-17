"""Replay the saved paired fit through the original integer and profile readers."""
from fractions import Fraction as F
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import check
import centre
import proof15
import verify


def original_reader(record):
    if not __debug__:
        raise RuntimeError("The archived code requires Python assertions")
    units, w = record["units"], record["anchor"]
    C = verify.components([r["T"] for r in units], [r["U"] for r in units])
    p, r = record["fits"]["P"], record["checked"]
    fixed = r["P"]["fixed"]
    args = (C, F(2), w, list(map(F, p["scale"])), p["diagonal"],
            p["translation"], F(fixed["factor"]))
    lo, mark, hi = proof15.certify(*args)
    b = centre.centred(*args)
    assert verify.score(C, [1]*len(w)) == F(r["original"])
    assert lo == F(r["P"]["lower"]) and hi == F(r["feasible"])
    assert mark == F(fixed["mark"])
    assert b["coeff"] == r["P"]["coeff"]
    assert b["radius"] == r["P"]["centred"]["factor"]
    return lo, hi


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: archived.py [certificate.json]")
    src = sys.argv[1] if len(sys.argv) == 2 else HERE / "certificate.json"
    data = check.read(src)
    check.verify(data)
    original_reader(data)
    print("VERIFIED archived proof15.certify and centre.centred agree exactly")

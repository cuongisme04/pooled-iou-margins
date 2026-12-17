"""Generate the complete synthetic example with the archive's original proposal."""
import json
import sys
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "experiments")]
import archived
import audit
import bound18
import check
import proof15
import quadratic as Q
import synthetic
from verify import components


def fit(scale, diagonal, translation):
    return dict(scale=[str(F(float(x))) for x in scale],
                diagonal=list(map(int, diagonal)), translation=list(map(int, translation)))


def paired(t, u):
    # audit.analyse runs the search, profile15.profile, proof15.decode and
    # centre.verify_centre on the same fully synthetic input. Discard timings.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "fit"
        report = audit.analyse(t, u, path)
        if "failure" in report["base"]:
            raise ArithmeticError("paired diagonal proposal failed")
        with np.load(path / "base.npz", allow_pickle=False) as a:
            params = fit(a["scale"], a["diagonal"], a["tangent"])
            w = a["anchor"].tolist()
            fixed = dict(factor=str(a["radius"]), mark=str(a["mark"]))
    return w, params, report, fixed


def separate(t, u, w):
    # Same gradient, 180 steps, 40 final translation updates and inflation rule.
    # Expand each model separately. The second model has the negative sign.
    n, _, k = t.shape
    H, S = Q.H, Q.S
    v = [x*H for x in w]
    f, g, _, _, eps = Q.terms(t, u, v, F(2), True, False)
    rows = []
    for j in range(k):
        for m in (0, 1):
            (x, den), (b, r) = Q.components(t[:, m, j], u[:, m, j], v)
            rows.append((([a if m == 0 else -a for a in x], den), (b, r), F(r, sum(b))))
    a = np.asarray(w, dtype=float)
    tau, diag, y = Q.select(np.asarray(g, dtype=float)/S, rows, 1-a, 2-a, 180)
    mat = [Q.square(x, b, cap, s) for (x, b, cap), s in zip(rows, tau)]
    eps += sum(F(n*(2*sum(map(abs, row))+n), S*S) for row in mat)
    e = [max(1, int(np.ceil(float(z)*S))) for z in diag]
    if not Q.certified_diagonal(mat, e):
        e = [z+z//10+1 for z in e]
        if not Q.certified_diagonal(mat, e):
            raise ArithmeticError("separate diagonal proposal failed")
    proof15.schur(mat, e)
    shift = [round(float(z)*H) for z in y]
    r = [Q.dot(row, shift) for row in mat]
    value = Q.dot(r, r)
    for i, col in enumerate(zip(*mat)):
        linear = g[i]*S*H - 2*Q.dot(col, r)
        value += min(linear*z - S*e[i]*(z-shift[i])**2 for z in (H-v[i], 2*H-v[i]))
    lower = F(100, k)*(f - eps + F(value, (S*H)**2))
    return fit(tau, e, shift), lower


def generate():
    if not __debug__:
        raise RuntimeError("The archived code requires Python assertions")
    assert (Q.H, Q.S, Q.R) == (check.H, check.S, check.R)
    assert (synthetic.N, synthetic.K, synthetic.PIXELS) == (check.N, check.K, check.PIXELS)
    counts = np.array([synthetic.image(i) for i in range(synthetic.N)], dtype=np.int64)
    t = counts.diagonal(axis1=-2, axis2=-1).copy()
    u = counts.sum(-1) + counts.sum(-2) - t
    w, p, report, fixed = paired(t, u)
    separate_fit, separate_lower = separate(t, u, w)
    C = components(t.tolist(), u.tolist())
    radii, steps = bound18.t2(C, w, [1]*len(w), tight=False)
    assert steps == 1 and radii[0] >= radii[1] == radii[2] >= 0
    units = [dict(id=f"u{i:03d}", weight=v, confusion=counts[i].tolist(),
                  T=t[i].tolist(), U=u[i].tolist()) for i, v in enumerate(w)]
    data = dict(schema=check.SCHEMA, anchor=w, units=units,
                range_gap=str(radii[1]), fits=dict(P=p, I=separate_fit))
    r = data["checked"] = check.reconstruct(data)
    assert r["original"] == report["D"] and r["feasible"] == report["base"]["upper"]
    assert r["P"]["lower"] == report["base"]["lower"] and r["P"]["fixed"] == fixed
    assert r["P"]["coeff"] == report["base"]["centred"]["coeff"]
    assert r["I"]["lower"] == str(separate_lower)
    archived.original_reader(data)
    return data


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: generate.py NEW_FILE.json")
    dst = Path(sys.argv[1])
    if dst.exists():
        sys.exit("Refusing to overwrite an existing certificate. Choose a fresh filename.")
    record = generate()
    with dst.open("x", encoding="ascii") as out:
        json.dump(record, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    check.show(check.verify(check.read(dst)))

"""Run the bundled production fitter on the six S2.7 observations. Print JSON."""
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def project(directory, report, key):
    """Keep exact proof inputs and outputs, omitting floating diagnostics."""
    record = report[key]
    with np.load(directory / (key + ".npz"), allow_pickle=False) as z:
        if str(z["lower"]) != record["lower"]:
            raise ValueError("inconsistent lower bound")
        return dict(factor=record["factor"], anchor=z["anchor"].tolist(),
                    scale=[str(Fraction(float(x))) for x in z["scale"]],
                    diagonal=list(map(int, z["diagonal"])),
                    tangent=list(map(int, z["tangent"])),
                    lower=record["lower"], upper=record["upper"],
                    coeff=record["centred"]["coeff"], safe=record["centred"]["radius"])


def main():
    root = Path(__file__).resolve().parents[1]
    source = json.loads((root / "example/certificate.json").read_bytes())
    observations = np.array(source["groups"], dtype=np.int64)
    if observations.shape != (3, 2, 2, 2, 2) or not (observations.sum(-1) == 4).all():
        raise ValueError("unexpected synthetic confusion matrices")
    groups = observations.sum(1)
    t = groups.diagonal(axis1=-2, axis2=-1)
    u = groups.sum(-1) + groups.sum(-2) - t
    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "proof"
        counts = Path(tmp) / "counts.npz"
        np.savez(counts, T=t, U=u)
        subprocess.run([sys.executable, "-IB", root / "audit.py", counts, directory],
                       check=True, stdout=subprocess.DEVNULL)
        report = json.loads((directory / "report.json").read_bytes())
        fixture = dict(T=t.tolist(), U=u.tolist(), original=report["D"],
                       base=project(directory, report, "base"),
                       edge=project(directory, report, "edge"))
        print(json.dumps(fixture, indent=2))


if __name__ == "__main__":
    main()

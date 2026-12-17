"""Check the synthetic certificate directly from its paired confusion matrices."""

import argparse
import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(x):
    require(type(x) is int, "integer required")
    return x


def fraction(x):
    require(type(x) in (int, str), "integer or exact fraction required")
    q = Q(x)
    require(str(q) == str(x), "use reduced fractions")
    return q


def vector(xs, length, parse=fraction):
    require(type(xs) is list and len(xs) == length, "incorrect vector length")
    return [parse(x) for x in xs]


def counts(groups):
    # Two paired observations per group. Rows index truth, columns prediction.
    require(len(groups) == 3, "expected three groups")
    for group in groups:
        require(len(group) == 2, "expected two observations per group")
        for pair in group:
            require(len(pair) == 2, "expected two models")
            for matrix in pair:
                require(len(matrix) == 2, "expected two true classes")
                for row in matrix:
                    require(min(vector(row, 2, integer)) >= 0, "negative count")
            require(list(map(sum, pair[0])) == list(map(sum, pair[1])),
                    "different truth counts")
    for k in range(2):
        models = []
        for j in range(2):
            t = [sum(pair[j][k][k] for pair in group) for group in groups]
            u = [sum(sum(pair[j][k]) + pair[j][1-k][k] for pair in group)
                 for group in groups]
            require(sum(u) > 0, "empty pooled union")
            models.append((t, u))
        yield models


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def subtract(a, b):
    return [x-y for x, y in zip(a, b)]


def positive_definite(matrix):
    # Exact Schur complements, requiring strictly positive pivots.
    while matrix:
        pivot = matrix[0][0]
        require(pivot > 0, "diagonal certificate failed")
        matrix = [[x - row[0]*y/pivot for x, y in zip(row[1:], matrix[0][1:])]
                  for row in matrix[1:]]


def verify(record):
    data = list(counts(record["groups"]))
    factor = Q(100, len(data))
    A = integer(record["outer_factor"])
    v = vector(record["anchor"], 3, integer)
    n = len(v)
    indices = range(n)
    require(A > 1 and all(x in (1, A) for x in v), "expected an outer vertex")
    scales = vector(record["scales"], 2*len(data))
    e = vector(record["diagonal"], n)
    require(min(scales + e) > 0, "nonpositive scale or diagonal")
    require(vector(record["translation"], n) == [0]*n, "expected zero translation")

    def score(w):
        return factor * sum((-1)**j * Q(dot(t, w), dot(u, w))
                            for models in data for j, (t, u) in enumerate(models))

    D, Fv = score([1]*n), score(v)
    require(D == fraction(record["original_lead"]) and D > 0, "original lead")
    gradient = [Q(0)]*n
    gram = [[Q(0)]*n for _ in indices]
    signs = []
    for k, models in enumerate(data):
        x, beta = [], []
        for t, u in models:
            den = dot(u, v)
            ratio = Q(dot(t, v), den)
            x.append([(ti - ratio*ui)/den for ti, ui in zip(t, u)])
            beta.append([Q(ui, den) for ui in u])

        # Paired identity. Each outer product forms one row's contribution
        # to W^T W without taking an irrational square root.
        a = subtract(*x)
        gradient = [gi+ai for gi, ai in zip(gradient, a)]
        rows = [(a, beta[1], 1/sum(beta[1])),
                (x[0], subtract(*beta), 1/(sum(beta[0])*sum(beta[1])))]
        for r, (h, l, ceiling) in enumerate(rows):
            scale = scales[2*k+r]
            row = [scale*hi+li for hi, li in zip(h, l)]
            for i in indices:
                for j in indices:
                    gram[i][j] += ceiling*row[i]*row[j]/(4*scale)

        # Grouped enclosure. Clear the two positive normalised unions in
        # the coefficient of each displacement and minimise the linear form.
        minima = []
        for i in indices:
            sign = 1 if v[i] == 1 else -1
            linear = [sign*(x[0][i]*beta[1][j] - x[1][i]*beta[0][j])
                      for j in indices]
            minima.append(sum(min(c, A*c) for c in linear))
        require(min(minima) >= 0, "grouped sign proof failed")
        signs.append(minima)

    positive_definite([[(e[i] if i == j else 0)-gram[i][j] for j in indices]
                       for i in indices])

    # Lemma 1 with y = 0, in percentage points.
    def polynomial(w):
        z = subtract(w, v)
        return Fv + factor*(dot(gradient, z) - dot(e, [zi*zi for zi in z]))

    m = Q(1+A, 2)
    c0 = polynomial([m]*n)
    c1 = factor*m*sum(abs(gradient[i]-2*e[i]*(m-v[i])) for i in indices)
    c2 = factor*m*m*sum(e)
    require([c0, c1, c2] == vector(record["profile"], 3), "profile coefficients")

    def lower(cap):
        rho = Q(cap-1, cap+1)
        value = c0-c1*rho-c2*rho*rho
        endpoints = (m*(1-rho), m*(1+rho))
        # Only the separable concave polynomial is minimised at corners.
        require(value == min(map(polynomial, product(endpoints, repeat=n))),
                "centred profile and corner minima disagree")
        return value

    safe, loss = record["safe"], record["loss"]
    L, U = fraction(safe["factor"]), fraction(loss["factor"])
    require(1 < L < U <= A, "factor order")
    low = lower(L)
    require(low == fraction(safe["lower"]) and low > 0, "safe endpoint")
    q = vector(loss["weights"], n, integer)
    require(min(q) > 0 and Q(max(q), min(q)) == U, "witness factor")
    high = score(q)
    require(high == fraction(loss["score"]) and high < 0, "witness score")

    outer = lower(A)
    require(outer == fraction(record["outer_lower"]), "outer profile")
    require(signs == [vector(row, n) for row in record["signed_minima"]],
            "grouped coefficient minima")
    require(outer <= Fv == fraction(record["grouped_minimum"]), "grouped minimum")
    return dict(Groups=n, Classes=len(data), Units=sum(map(len, record["groups"])),
                Original=D, Outer=A, Anchor=tuple(v), Czero=c0, Cone=c1, Ctwo=c2,
                Safe=L, Lower=low, Loss=U, Witness=tuple(q), Upper=high,
                OuterLower=outer, Grouped=Fv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", nargs="?", help="JSON file or - for stdin")
    parser.add_argument("--tex", action="store_true", help="emit verified LaTeX macros")
    args = parser.parse_args()
    try:
        if args.certificate == "-":
            text = sys.stdin.read()
        else:
            path = (Path(args.certificate) if args.certificate
                    else Path(__file__).with_name("certificate.json"))
            text = path.read_text(encoding="utf-8")
        values = verify(json.loads(text))
    except (ValueError, ArithmeticError, KeyError, TypeError, OSError) as error:
        sys.exit(f"REJECTED: {error}")
    if args.tex:
        for name, value in values.items():
            label = str(value).replace(" ", "")
            if name in ("Czero", "Cone", "Ctwo"):
                label = r"\frac{%s}{%s}" % (value.numerator, value.denominator)
            print(r"\newcommand{\replay%s}{%s}" % (name, label))
    else:
        print("VERIFIED")
        for name, value in values.items():
            print(f"{name} = {value}")


if __name__ == "__main__":
    main()

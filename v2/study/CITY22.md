# Cityscapes 4/3 independent check

The two claims require different evidence. One admissible weighting suffices to show that SegFormer B3 can fall behind B2 at fixed city shares. A guarantee under city-only changes must cover every choice of three positive city weights with largest-to-smallest ratio at most two. All gaps below are B3 minus B2 in mIoU points.

## Checks without frame counts

Run these commands in the directory containing the checker and the accompanying records, using Python 3.10 or later with assertions enabled.

```sh
python3 -IB city22.py selftest
python3 -IB city_check.py city_audit.json
python3 -IB city22.py verify
```

The self-test uses artificial counts. It rejects incorrect masses, excess spread, zero weights, missing frames, invalid counts and a missing pooled class. A second fixture has a minimum of 18.75 points strictly below every corner score. The checker must certify 18.74 and reject 18.76 even when the cities are permuted.

The second command recomputes all ten models' scores from the two published sets of pooled class totals. The third checks the scalar receipt `city_audit22.json` against the earlier record, the stated endpoints and the archived digests. It checks the sign change, the number of faces, the subdivision counts and the ordering of the bounds. A digest commits to the recorded calculation. These checks alone cannot verify the assignment of weights to frames, the private city totals or the inequalities on individual squares.

## Full check with authorised counts

Keep the data on a system authorised to hold them. Follow [CITY.md](CITY.md) to prepare `counts.npz` with integer arrays `T`, `U` and `city` only. Use the 500 validation frames in lexicographic frame-key order, with training IDs 0–18 and true label 255 ignored. The length-500 vector codes Frankfurt, Lindau and Münster as 0, 1 and 2. Use shape (500, 2, 19) for intersections and unions in **B3, B2** order. If all ten models are supplied in ID order, this check selects columns 4 and 3 using one-based numbering. NumPy is required for this step.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -IB city22.py replay counts.npz
```

The program calls `city_replay.py` to recover the original four candidate vectors and selects the saved twofold witness. Floating-point proposals may differ across installations. A different ordered count or witness digest stops the check. The replay assumes the archived counts and cannot validate image decoding, checkpoint bytes or the original predictions.

The independent calculation checks the ordered pair, city and witness digests. It groups frames by city and exact weight level in memory. For each group it counts frames and sums the two models' intersections and unions by class using Python integers. It checks positive weights, the twofold cap and equality of each city's mean to the overall mean by cross multiplication. Summing these cells once with unit coefficients and once with their weight levels reconstructs both sets of pooled totals. Every class must match before the program checks both gaps as exact fractions. Summing over weight levels without weighting gives the original city totals for the second calculation. The program checks their ordered digests as well. Small cells could identify individual observations, so it writes no cells, city tables, frame records or weight vectors.

## Independent bound for continuous city weights

Dividing by the minimum weight preserves every pooled ratio. Fix each city in turn at one and let the other two weights range over the entire square [1, 2]². This covers all admissible choices, including ties. The following calculation uses neither the previous subdivision implementation nor its search history.

On a square write a point as a convex combination of its four corners with coefficients `λᵢ`. For one class and model let `Uᵢ` and `Rᵢ` denote the pooled union and ratio at corner `i`. Intersections and unions are linear in the weights. Multiplying by the positive union at the point gives the exact identity

```text
R(w) − Σᵢ λᵢ Rᵢ = Σᵢ<ⱼ λᵢ λⱼ (Uᵢ − Uⱼ)(Rᵢ − Rⱼ) / U(w).
```

For each corner pair, sum the correction coefficients over classes with positive sign for B3 and negative sign for B2, scaled by 100/19. Call this sum `Cᵢⱼ(w)`. To get a lower bound `cᵢⱼ`, divide each signed numerator by the smallest corner union if it is negative and by the largest otherwise. With `Fᵢ` the full gap at a corner, the gap anywhere on the square is at least

```text
Σᵢ λᵢ² Fᵢ + Σᵢ<ⱼ 2 λᵢ λⱼ (Fᵢ + Fⱼ + cᵢⱼ)/2.
```

The coefficients outside the corner and pair values are nonnegative and sum to one. Their smallest associated value therefore bounds the whole square from below. A feasible corner gives an upper bound on its minimum. The checker represents dyadic coordinates by integers with a common denominator. It floors each signed ratio and correction at scale 10¹⁴, floors division by two for the lower bound and rounds signed corner ratios upwards for the upper bound. It converts to points by exact fractions.

The target is the earlier direct lower endpoint 13531600273/25000000000, or 0.54126401092 points. The printed interval is [0.5412, 0.5414]. If the lower bound falls short, split both free sides in half and check all four closed children. Each face must have total terminal area one. A refuted target, depth above 20, more than 50,000 squares or any unresolved region stops the check without a certificate.

The replay compares the minimum exact root-corner score with the archived feasible endpoint by its SHA-256 digest. It checks the new lower and upper bounds against the printed interval and the entire deterministic receipt against the supplied record. The proof digest covers each visited square's depth and directed endpoints in traversal order. The result digest covers canonical sorted JSON with compact separators, excluding the digest itself and any scheduler field. Neither the existence of a fixed-share reversal nor the city-only enclosure determines the minimum over all fixed-share weightings.

# Replaying a synthetic ranking certificate

Run these commands in this directory with Python 3 and its standard library.

```sh
python3 -IB verify.py
python3 -IB test_verify.py -v
python3 -IB verify.py --tex > numbers.tex
```

The first command prints the exact values after all checks pass. The tests
alter copies in memory and compare the generated LaTeX with the supplied
`numbers.tex`. The last command regenerates those macros. To check a separate
copy, pass its filename to `verify.py`.

## Inputs and proof

`certificate.json` is a complete, hand-specified example. All counts are
invented. Index `groups` by group, observation, model, true class and predicted
class, in that order. The paired matrices have the same true class totals.
The checker pools intersections and unions by group before applying weights.

* The scales follow class order, with the two products of Eq. (10) in
  their printed order. The translation is zero. The checker reconstructs
  the Gram matrix over fractions and verifies strictly positive pivots
  for the diagonal inequality of Lemma 1.
* The profile contains the constant, linear and quadratic coefficients in
  the convention `c0 - c1*rho - c2*rho^2`. The checker compares each claimed
  lower value with the minimum of the separable polynomial at the centred
  corners. It scores the loss witness directly from the counts. Dividing
  its weights by their minimum puts them in the requested box.
* At the outer factor, `signed_minima` records one lower bound per class
  and group. After clearing positive denominators, each coefficient of the
  displacement is linear in the weights. Its sign agrees with the direction
  of displacement from the anchor. This proves that the anchor attains the
  grouped minimum on the full continuous box.

The checker is independent of the search code and specialised to this small
construction. It verifies the supplied mathematical claims. It does not
authenticate benchmark inputs or reproduce a benchmark run.

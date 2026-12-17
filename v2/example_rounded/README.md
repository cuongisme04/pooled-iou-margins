# Replaying a rounded certificate

Run these commands from the extracted research package. Python 3.11 or newer suffices for the first two checks.

```sh
python3 -IB example_rounded/replay.py
python3 -IB example_rounded/test_replay.py -v
```

The six synthetic observations in `example/certificate.json` form three pairs with common weights within each pair. The grouped intersections and unions in `fixture.json` use group, model, class order. In the exact example the scales, diagonal and translation are specified by hand. Here the production fit chooses them twice, first at two and then at a smaller factor with an observed reversal.

The file retains the integer anchor, diagonal and translation numerators, the binary scales as exact fractions, the two outer lead bounds, the centred coefficients and the last strictly positive centred grid point for each fit. The standalone reader uses neither NumPy nor the fitting code. It reconstructs the two rows per class, checks the rounded matrix by rational elimination and subtracts both rounding allowances. It evaluates all eight corners of the **lower polynomial** at the outer factor, the safe grid point and its successor. It checks the feasible lead separately by pooling counts.

The original lead is 41675/5661 points. The second proof gives a positive lower bound at 1743589/1048576. The weights (524288, 524288, 871795) give a negative lead at 1743590/1048576. The tests include a failed matrix inequality and a forged profile that omits the gradient allowance from both its constant and its reported outer minimum.

## Regenerating the synthetic fit

With NumPy installed, run the bundled `audit.py` through the following wrapper. It starts from the six paired confusion matrices, forms the grouped count arrays and exports the two production proofs to standard output. The checked example used Python 3.14.6 and NumPy 2.4.4. Numerical fitting can vary with the platform. The same exact checks apply to a fresh fit.

```sh
python3 -IB example_rounded/generate.py > fresh.json
python3 -IB example_rounded/replay.py fresh.json
```

## Reconstructing one authorised comparison

This optional route requires the provider-authorised BDD100K inputs or the corresponding counts and ordered identifiers. Keep them and the generated proofs in an authorised workspace. The package supplies the saved digests and the arithmetic. It omits the benchmark records and the model checkpoints.

1. Follow the BDD100K exclusions, checkpoint revisions and prediction rules in Online Resource 1. Write the 6,994 eligible training stems in case-sensitive lexicographic order as UTF-8 in `stems.txt`, with one LF after every stem. Keep the same order for the counts.
2. Save integer arrays `T` and `U` in `pair.npz`, each of shape (6994, 2, 19). Model order is OneFormer-L then Mask2Former Swin-L, corresponding to 10/9. Use train IDs 0 through 18 in order, excluding pixels labelled 255. For each image and model take the diagonal of the confusion matrix for `T` and row sums plus column sums minus that diagonal for `U`.
3. Run the following commands in order, stopping on any mismatch. The output directory `proof` must be new.

```sh
python3 -IB example_rounded/check_order.py stems.txt pair.npz
python3 -IB audit.py pair.npz proof
python3 -IB check_proof.py pair.npz proof
python3 -IB example_rounded/check_order.py stems.txt pair.npz proof
```

The saved lead is 0.65882234 points to eight decimals. In `proof/report.json`, compare `edge.centred.radius` and `edge.factor` with 632059/524288 and 1264119/1048576. The final command compares the two ordered anchor hashes and regenerates the 5/4 witness, whose lead rounds to −0.12817 points. A different numerical search can yield a different valid proof. Report any mismatch before attributing the saved result to the regenerated inputs.

The SHA-256 constants appear at the top of `check_order.py`. For each model, hash its intersection array then its union array in one stream. Prepend the ASCII bytes of `(6994, 19)` to each array and encode entries as little-endian signed 64-bit integers in row-major order. For each witness hash only the ordered 64-bit integer numerators, without a shape prefix. The stem digest covers the complete file. Hash agreement checks the ordered numerical inputs and witnesses. It cannot assess the underlying labels or inference. The supplied synthetic tests do not perform this benchmark reconstruction.

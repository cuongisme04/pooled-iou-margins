# Verifying the principal comparisons

Run from the extracted archive root with Python 3.11 and assertions enabled. Use `shasum -a 256 -c SHA256SUMS` to check the files first. The saved records contain aggregate endpoints. Keep authorised counts, identifiers and any proof files you generate in an approved workspace. The archive includes pooled Cityscapes class totals, city masses and a complete synthetic example. It excludes benchmark images, labels, model parameters, per-image and per-recording counts, and individual witness assignments.

## What can be checked immediately

| Claim | Command | Expected result and limit |
| --- | --- | --- |
| Foggy Driving B2 over B0, opening example | `python3 -IB study/recount28.py` | In `external/pair_grid.csv`, 3/1 at two has original lead 3.083 and bootstrap lower endpoint 1.131. The group lower bound exceeds 2.179. The fixed-share witness attains about 0.602. This checks a retrospectively selected example from the records. |
| Tables 6–7 and S17 | `python3 -IB study/recount28.py` | Seven more signs among 141 and 21 more positive margins among 490. Together 28 on 21 pairs. For BDD100K 4/3 see below. The endpoint comparisons use integers in trillionths of a point. |
| Continuous ranges and the three Cityscapes fits | `python3 -IB study/check26.py` | Within 0–2 points the paired proof improves 31 ranges and competing proofs improve two. For the three fits the simultaneous control, paired and feasible endpoints round outwards to 0.14295, 0.38631 and 0.38924. The quarter-point illustration was retrospective. |
| Four caps, S9.5 | `python3 -IB study/recount28.py` | Among 1,348 requests the carried, transfer, stored centred, fixed-face retuned, centred retuned and fresh counts are 988, 1,009, 1,080, 1,084, 1,087 and 1,097. The transfer test uses Eq. (S1) and exact rational inequalities. It needs a verified bound at two. It has no measured runtime. |
| Group contrasts and fixed-share retuning, S12 and S15 | `python3 -IB verify_release.py` and `python3 -IB study/six_check.py --check` | There are 40 unrestricted reversals in 135 comparisons. Of those, 39 still have counterexamples at fixed shares. Six comparisons reverse under group weights alone. The group-only guarantees with fixed-share reversals number 22, 3 and 8 on Cityscapes, MUSES and Foggy Driving. Retuning proves one of six previously unresolved requests. |
| Five new fits, S18 | `python3 -IB study/count25.py` and `python3 -IB study/recount28.py` | Five original gains above 0.10, five refutations by search. Each pair has its own witness. See `study/summary25.json`. For Table 6 use `combined.counts.new_P`, which includes all available controls. |
| Cityscapes B3 over B2, S12.4 | `python3 -IB study/city23.py` | Rounded shares certify more than 0.52349 points under city weights. Pooled totals show 0.674737 originally and −0.265660 at the reported fixed-share weighting. Assigning those weights to frames requires authorised data. |
| Full proof on synthetic counts, S2 | `python3 -IB replay/check.py` | Reconstructs the 128-unit proof without a solver. The separate and paired lower bounds are approximately 1.14333 and 1.34404. See [proof details](replay/README.md). |

These commands check arithmetic on the supplied records or on the synthetic example. Decoding, predictions, historical wall times and the validity of the original per-image arrays require separate evidence.

## One additional guarantee on BDD100K

For B3 over B2 (4/3), read `bdd_17` in `study/cases25.json`. At a cap of two, the original lead is about 4.09574 points. The greatest competing lower bound is the separate expansion I at 0.71194. The other competing endpoints R, M, S and the time-limited tree L are all smaller. Pairing P gives 1.42503 and the attained upper endpoint H rounds up to 1.43833. Thus P alone certifies a gain strictly above one point among these methods. The first table can be checked without refitting.

To compare fresh P and I fits with NumPy, first exercise the entire fitting and checking path on synthetic counts.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB study/compare43.py --synthetic
```

Expect the paired bound to exceed 1.25 and the separate bound to fall below it. The program checks the paired proof with a second reader and the separate diagonal using the exact matrix test. Floating-point proposals can differ in the final digits across implementations. Compare the verified inequalities and report any change of decision.

### Optional reconstruction with authorised BDD100K inputs

1. Follow Section S3.2 of Online Resource 1 for archive identities, exclusions and label handling. Save the 6,994 eligible training stems in case-sensitive lexicographic order in `stems.txt`, encoded in UTF-8 with one LF after every stem. The list digest must match S3.2.
2. Use SegFormer B3 followed by B2 with the pinned revisions in S3.2. Use the documented resizing, window averaging and normalisation. Form the confusion matrix at original resolution, ignoring label 255. For train IDs 0–18 the intersections are the diagonal. The unions are row sums plus column sums minus the diagonal.
3. In stem order save integer arrays `T` and `U` only, each of shape (6994, 2, 19), in `bdd43.npz`. Choose a new directory for the output. Run the following command in the authorised environment.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB study/compare43.py stems.txt bdd43.npz proof43
```

The command checks the stem digest and exact original lead against `revision/arms.json`, then fits P and I at a shared anchor. Inspect the saved and fresh endpoints and the one-point decision. The output directory contains the paired proof and separate fit. These inputs cannot be authenticated by the unweighted lead alone. No per-image count digest for this pair is supplied here. The command does not reconstruct the other historical controls or their deadlines.

### Two different checks

* **BDD100K 10/9.** For OneFormer-L over Mask2Former Swin-L, follow the four commands in [the ordered-input guide](example_rounded/README.md). They use a different pair of count hashes. Check the bracket (632059/524288, 1264119/1048576] and a 5/4 witness of about −0.12817. Use those count hashes only for 10/9.
* **Cityscapes 4/3.** With authorised validation counts run `python3 -IB study/city22.py replay counts.npz`. Use B3 then B2, integer T and U of shape (500, 2, 19) in sorted frame-key order and the city vector described in [CITY22.md](study/CITY22.md). This checks the witness assignments and the city-only enclosure [0.54134, 0.54135]. It does not find the minimum over all fixed-share weights.

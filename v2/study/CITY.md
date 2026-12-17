# Honour Thesis · Cityscapes 4/3 replay

The same weights reverse **two of 45** comparisons. SegFormer B3 (4) moves from 0.674737 points ahead of B2 (3) to 0.265660 behind. SegFormer B5 (6) moves from 0.045376 ahead of Mask2Former Swin-S (8) to 0.018953 behind. Mask2Former Swin-L (9) remains first. This witness was chosen for 4/3. It establishes feasibility, with no claim about a global minimum or how often these weights arise.

## Check the published arithmetic

Run `python3 -IB city_check.py city_audit.json` with the Python standard library. The checker recomputes all 20 scores and compares all 45 pairs. Each model record gives pooled [intersection, union] by class before and after weighting. The score in points is 100/19 times the sum of those 19 ratios. The exact rational differences are in `witness.original_gap` and `witness.weighted_gap`. The aggregates alone cannot establish which frames received particular weights.

Weights range from 58 to 116. Frankfurt, Lindau and Münster have 267, 59 and 174 frames and weight sums 21,093, 4,661 and 13,746. Each mean is exactly 79. Dividing by 58 gives weights in [1,2] without changing the pooled scores.

## Recover the witness from authorised counts

Use Python 3.10 or later with NumPy and the included `quota.py`. On a system authorised to hold these counts, prepare an NPZ containing only integer arrays `T`, `U` and `city`. Sort the 500 distinct validation frames by their Cityscapes frame keys in lexicographic order. Use the same order for every model. Encode the three cities above as 0, 1, 2 in a vector of length 500. For `T` and `U` use shape (500, 2, 19) in **B3, B2** order or (500, 10, 19) in model number order. The source pair label listed B2 first. The numerical columns were ordered by score. The audit checked identity against all nine appearances of each model.

For a confusion array `C` indexed by frame, model, true class, predicted class, use train IDs 0–18, ignoring true label 255. Run the conversion only on the authorised system.

```python
T = C.diagonal(axis1=2, axis2=3)
U = C.sum(axis=3) + C.sum(axis=2) - T
np.savez("counts.npz", T=T, U=U, city=city)
```

Run `python3 -IB city_replay.py counts.npz city_audit.json`. At each ratio 1.25, 1.5, 1.75 and 2 the search starts at ones. It takes up to 12 gradient proposals with the fixed-share linear step and stops at repetition. Exact scores select improvements, carrying the best feasible result forward. The check requires the original four-vector file digest, including exact serialisation. Floating-point proposal differences can cause a mismatch. No individual weights are written.

The record includes ordered SHA-256 digests for the cities, weights, B3/B2 pair and each model. For each array append its Python shape string in ASCII and signed little-endian 64-bit integers in C order to the same hash, intersections before unions. The pair digest is `d1dbe63dbd5c9fa2c7ce74d6a2724d7972202c674efa3cc6f8f038c5db84bb8f`. The twofold weight digest is `3bef1f8b579b62c87149a7a3c453069cf5ecfbde31212470a4908941380d9b0e`.

## Origin of the counts and limits of regeneration

All ten original inference records store input manifest SHA-256 `70b3eaa77a74effb3455da9fa2018387655ce1f7baff412dc2fc23cdcfaba594`. This covers the ordered JSONL file, without authenticating image or label bytes. The archived runner used an NVIDIA L4, PyTorch 2.9.1+cu129, Transformers 5.5.4 and NumPy 2.2.6. The recorded repositories are `nvidia/segformer-bX-finetuned-cityscapes-1024-1024` with revisions `7fd6d07f04d2511d4efd22e0fd99c004555433b6` for B3 and `d633b2072669ca68d8f8e309de9b52bfdbf6bf72` for B2.

The runner divided RGB values by 255 in single precision and used checkpoint normalisation. Each 2048 by 1024 frame used 1024-square crops at horizontal offsets 0, 768 and 1024 in evaluation mode. It resized logits bilinearly with `align_corners=False`, averaged overlaps and took the largest logit at native resolution. The historical loader requested the model and processor by name without a revision argument. The recorded revisions cannot certify the downloaded bytes. The replay starts from verified count digests. No new inference established pixel-level agreement.

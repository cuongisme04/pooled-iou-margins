# Cityscapes 4/3 from city-level proportions

Run `python3 -IB study/city23.py` after extracting the archive. The certificate uses only aggregate summaries. The two models are ordered B3 and B2.

For one model and class divide the intersection and union of each city by the unweighted union across all three cities. Round both fractions down to multiples of 1/100000. The three rows in city_public23.json hold the integer numerators of these fractions, in Frankfurt, Lindau, Münster order. Each row lists the 19 classes for the leader followed by the 19 for the rival. The program checks the normalisation and the original pooled ratio against the archived totals.

For any three common weights in [1,2], the missing parts of the normalised numerator and denominator are both between zero and 6/100000. Write T and U for the exact normalised weighted values and r for the ratio using the rounded values. Then

    T/U − r = (ΔT − r ΔU)/U.

Here U is at least one and r is in [0,1]. The absolute error in the ratio is at most 6/100000 because both errors have the same sign. Averaging classes, taking the difference between models and converting to points incurs at most 0.012 points. The program verifies the continuous minimum of the rounded comparison is above 0.53549 using three normalised faces and seven squares. Deducting 0.012 proves a lead above 0.52349 points for the supplied enclosure. No individual city totals or per-frame scores are needed for this calculation.

The public check uses the reported pooled totals, mass of each city, and minimum and maximum weights. The three cities have 267, 59 and 174 frames and a mean weight of 79 each. The recorded range is 58 to 116. The weight histograms and all assignments are withheld. Use the [authorised replay](CITY22.md) to check frame-level feasibility, recompute the pooled scores, and verify the tighter unrounded certificate.

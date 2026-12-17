# Certifying Pooled IoU Margins under Bounded Reweighting

Trong Cuong Tran and Binh Minh Tran

This companion to manuscript v1.7 lets readers check selected numerical results from saved aggregates and exercise the algorithms on artificial inputs.

## Quick check

Run `python3 -IB verify.py` from this directory using Python 3.10 or later. This checks file hashes and recounts the public and external comparisons using the standard library. It needs no model downloads or image data.

For the additional synthetic exercises use `python3 -IB verify.py --full` with NumPy and a C++17 compiler accessible as `g++` or via `CXX`. The tested environment is Python 3.14.6 and NumPy 2.4.4. The checks compile small programs in temporary directories. The code in `methods/` retains import paths and historical study protocols. Entrypoints intended for the original computing environment are outside the test suite.

## What the numbers mean

- `records/public_pairs.csv` gives 118 public comparisons at twofold reweighting in percentage points. At zero margin, 66 search estimates, 25 refined separate lower bounds and 34 joint lower bounds are positive. A positive search estimate alone cannot certify a sign. The search and bound columns correspond to the public comparison table in Online Resource 1.
- `records/external.csv` gives 45 checkpoint pairs by three shift factors and ten rules. Count attempts once per pair and factor, not once per method. For the primary factor of two, 500 draws per pair give 22,500 attempts. The other factors use 100 draws per pair. The columns for each method give the numbers of positive declarations, confirmed correct signs, confirmed wrong signs and signs with unresolved references at zero margin. The first and second columns identify each pair in fixed order, independent of which model leads on a draw. Confirmed correct and wrong counts are lower counts. The unresolved positives are kept separate.
- `records/matched.csv` gives the retrospective comparison for margins of zero, one and two points. Potential and unknown count attempts with positive and unresolved reference directions and repeat across rules. Gap is the absolute score difference on the full pool. At zero margin the original separate bound supports 1,891 signs. Reusing the joint partition raises this to 2,311. The joint bound supports 3,836 signs, all at full-pool gaps of at least five points. The normal-only bound supports 5,387. This comparison gives no general advantage for selecting close pairs.

The external model order follows `methods/research/external/stats/freeze.json`. B0–B5 are SegFormer, M2F-T/S/L are Mask2Former and O-L is OneFormer. The primary method keys are baseline (separate), low (joint), fixed_normal (normal-only), z, linear and city. The replay uses base for the original separate calculation, S_8 and J_8 for the matched separate and joint calculations, and S5_8 and J5_8 for the additional mixture. See the original analysis code in `methods/research/external/stats/` and the retrospective code in `methods/research/matched/`.

## Access and limits

The records support arithmetic checks on saved results. The synthetic programs check algorithms on constructed counts. They cannot recreate segmentation inference, recover individual draws, recompute paired uncertainty intervals or reproduce training. The full study requires additional research inputs. No access to private records is promised here.

The repository excludes benchmark images, labels, per-image counts, predictions and model weights. Obtain source data from the providers under their terms, including [Cityscapes](https://www.cityscapes-dataset.com/), [BDD100K](https://github.com/bdd100k/bdd100k), [MUSES](https://muses.ethz.ch/) and [ADE20K](https://ade20k.csail.mit.edu/). Check the exact archive versions in the supplement. The public model identifiers and revisions are in `methods/research/external/inference/HF_MODELS10_MANIFEST.json`. The 36 earlier research checkpoints and separate decoder fits remain outside this package. Third-party rights remain with their respective holders.

## Licence and citation

The authors' original software is available under the [MIT licence](LICENSE). The authors' original documentation and aggregate records are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE.md](NOTICE.md) for scope and third-party exclusions. Cite [version 1.0.0](https://github.com/cuongisme04/pooled-iou-margins/releases/tag/v1.0.0) using the [citation file](CITATION.cff).

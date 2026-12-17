# Certifying Segmentation Performance Gains Under Benchmark Reweighting

**Trong Cuong Tran and Binh Minh Tran**

[Download v2.0.0](https://github.com/cuongisme04/pooled-iou-margins/releases/tag/v2.0.0) · [Verification guide](v2/VERIFY.md) · [Licence scope](v2/NOTICE.md)

The current study asks when a change in benchmark composition can overturn a model comparison or remove the gain needed to justify replacement. The [v2 directory](v2/) contains the analysis software, aggregate results and self-contained synthetic examples.

## Reproduce the main checks

From this repository, change into the current study's directory. Use Python 3.11 or newer.

```sh
cd v2
python3 -IB verify_release.py
python3 -IB study/recount28.py
python3 -IB replay/check.py
```

The main study has 631 eligible claims. Feasible counterexamples refute 254. Competing proofs certify 342. The paired proof adds 28, and seven remain open. The last command replays a complete synthetic proof. The [study guide](v2/README.md) explains the limits of these checks and the optional CPU tests.

## Earlier study

[Release v1.0.0](https://github.com/cuongisme04/pooled-iou-margins/releases/tag/v1.0.0) preserves *Certifying Pooled IoU Margins under Bounded Reweighting*. Its [instructions](README-v1.md), root `verify.py`, `methods/`, `records/` and `synthetic/` remain available. Use the exact tag to recover the original files and hashes. Neither release includes third-party datasets, model checkpoints or individual predictions.

# Certifying Segmentation Performance Gains Under Benchmark Reweighting

**Trong Cuong Tran and Binh Minh Tran · Software v2.0.0**

A segmentation model can stay ahead but lose the margin needed to justify replacing its rival. These programs check claims on a fixed set of predictions when observations may receive different weights. A strict claim requires a verified lower bound above the requested margin. One feasible weighting at or below it refutes the claim. Otherwise the comparison stays open.

## Start here

From the extracted directory (or the repository's v2 subdirectory), use Python 3.11 or later with assertions enabled. These checks use only the standard library.

```sh
python3 -IB verify_release.py
python3 -IB study/recount28.py
python3 -IB replay/check.py
```

The first command checks the file inventory and reruns the main comparisons. The second recounts 631 eligible claims. Search refutes 254. Competing proofs certify 342. The paired proof adds 28 across 21 pairs, leaving seven unresolved. The separate five-seed experiment found a reversal on every fit. The third command checks a complete proof on 128 synthetic units. These are different checks. An endpoint table by itself cannot establish a guarantee on the original images.

For additional CPU examples, use an environment with NumPy and SciPy and a C++17 compiler, then run `python3 -IB verify_release.py --full`. These commands need no downloads, private files, GPU or scheduler. The separate decoder implementation in `study/loss25.py` requires PyTorch and CUDA for its own checks and authorised features for fitting.

[Verification guide](VERIFY.md) · [Cityscapes proof](study/CITY23.md) · [Scope and licences](NOTICE.md) · [Citation](CITATION.cff)

## Scope

The files cover the main fixed-benchmark analysis, selected supplementary comparisons, verification code and synthetic fixtures. For the previous study see [v1.0.0](https://github.com/cuongisme04/pooled-iou-margins/releases/tag/v1.0.0). The two versions have different analyses and interfaces.

There are no benchmark images, masks, model weights, per-observation counts, private memberships, individual weight assignments or raw resampling matrices. The primary records are authors' performance measurements and bounds. The Cityscapes check uses pooled totals and rounded city-level shares. Additional partitions with singleton cells and intermediate membership records are excluded. Fresh replication of benchmark predictions or bound construction requires authorised inputs and the recorded preprocessing. These programs do not establish population or deployment performance.

Use the exact tag in citations. Report the version, command and any failed inequality when reporting a discrepancy. Never attach restricted inputs to public issues.

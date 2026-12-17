# A complete twofold certificate on synthetic segmentation counts

This example has 128 paired observations, 19 classes and 131,072 labelled pixels per observation. Every count, unit weight and proof parameter is synthetic and included in `certificate.json`. It is a worked example of the proof at a realistic dimension. It supplies no new evidence about trained models, real images or the frequency of decision changes.

## Replay the saved proof

Extract the archive and run these commands from its top directory with Python 3.11 or later and assertions enabled. Neither command needs NumPy, a solver, a network connection or any inputs beyond the downloaded files.

```sh
python3 -IB replay/check.py
python3 -IB replay/test_check.py
```

The first command takes the supplied confusion matrices and saved parameters as inputs. It reconstructs the proof with integers and fractions, compares all recorded outputs exactly and prints the decisions. Only display values use floating point or rounding. To check a different file in the same format, append its path to the first command. The second command also regenerates every synthetic confusion matrix and tests rejection of altered counts, weights, range and matrix calculations. It uses the distributed certificate.

With NumPy installed, a third command passes the paired parameters directly to the archive's original `proof15.certify` and `centre.centred` readers. Their exact lower and feasible endpoints, profile coefficients, grid factors and fixed-face value must agree with the independent calculation. This command requires no refitting.

```sh
python3 -IB replay/archived.py
```

## Read the certificate

Each `units` entry records an ordered label from `u000` to `u127`, the weight used for both models and every class, two 19 by 19 confusion matrices, and the corresponding intersections `T` and unions `U`. In each matrix rows are truth and columns are predictions. The two models share all truth totals within each observation. An intersection is a diagonal entry. A union is the corresponding row sum plus the column sum minus the intersection. All counts are nonnegative integers. The first model strictly leads under equal weighting.

The count generator in `synthetic.py` fixes the common class sizes and presence rates, with less frequent classes usually covering fewer pixels. It perturbs each image's composition and uses largest remainders to allocate an integer pixel budget. Shared difficulty affects both models, with additional signed contrasts by image and class. Errors favour nearby class indices and common classes. A fixed SHA-256 counter determines each perturbation. The simulated categories have no semantic labels. Correlation in this example refers to the Pearson correlation of the two per-image pixel error rates. Individual pixel locations and agreement on the same mistaken pixels cannot be recovered from confusion matrices.

For weights between 1 and 2, pool the weighted counts before forming each class ratio. The lead is 100 times the mean of the first model's ratios minus the corresponding mean for the second. The `anchor` vector duplicates the per-unit weights in the same order. It is a feasible assignment found by Search, so its attained lead is an **upper bound on the minimum**. The proof covers every real weight in the box. No global optimality of Search is assumed.

The `fits` object gives the two quadratic proposals. Both use the same search weights, 180 fitting steps and 40 final translation updates. P pairs the models before bounding the two remainder products. I expands them separately. Each fit stores 38 positive product scales as exact rational strings, 128 diagonal integers in units of 10⁻¹⁸ and 128 translation integers in units of 1/(25 × 2⁴⁰). The separate polygon range control R uses the same weights and unit source masses. Its `range_gap` is the proved maximum allowance for a further reduction in the feasible lead, in points.

The `checked` object includes original and weighted scores and gaps, the doubled-unit count, pooled class sizes, the squared positive error correlation, polygon coefficients and R, I and P lower bounds. Each quadratic transcript includes the signed rounded gradient and all 38 by 128 rounded matrix entries, the two rounding allowances before multiplication by 100/19, 38 positive leading principal minors, centred coefficients, and grid factors with their values. Fractions and large principal minors are decimal strings. An integer division in a signed rounding step always rounds towards negative infinity.

For the matrix check, let V denote the stored integer rows, E the integer diagonal, S = 10¹⁸ and R₀ = 10³⁶. The checker reconstructs the matrix R₀ S I − V diag(⌈R₀/Eᵢ⌉) Vᵀ. It verifies strict positivity of its leading principal minors by fraction-free elimination. It then minimises the concave polynomial one coordinate at a time and checks agreement with the centred formula at factors 1, 1.25, 1.5, 1.75 and 2. The polygon check uses sorted ratio breakpoints, line intersections, downward rounding on the 2⁻⁵⁶ grid and the exact scalar residual for the radius.

The five strict requirements are 0, 0.25, 0.5, 1 and 2 points. A requirement already missed at equal weights is `initial`. For each remaining requirement, an attained lead at or below it means `loss`. A checked lower bound strictly above it means `protected`. Otherwise the result is `open`. The twofold result uses the full precision of each certificate.

## Optional refit

Run the following from the archive's top directory using NumPy. Choose a fresh output filename. The generator will refuse to replace the distributed proof.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -IB replay/generate.py new-certificate.json
python3 -IB replay/check.py new-certificate.json
python3 -IB replay/archived.py new-certificate.json
```

The generator calls the bundled `audit.analyse` for P, including its integer acceptance test, the same `quadratic.select` and integer checks for I, and `experiments/bound18.py` for R. It checks the resulting transcript independently before reporting success. The synthetic counts and the exact replay of the distributed parameters are deterministic. A fresh floating-point search or fit may produce different valid parameters on another numerical library or platform. The archived transcript remains the reference for the reported example.

In the enclosed example the original gap is 2.08515 points. The paired
lower bound 1.34404 is closer to the witness 1.34428 (rounded up) than
the separate bound 1.14333 or range bound 1.26838. All three protect the
same four requests. The witness refutes a two-point margin. The example
tests reproducibility with invented units and supplies no benchmark evidence.

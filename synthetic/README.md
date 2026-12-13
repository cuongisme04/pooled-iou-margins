# Honour Thesis | Machine Learning v1.7 | Synthetic checks

This is a standalone example for scientific review. It uses only constructed counts, Python 3.10 or later with its standard library, and a C++17 compiler available as g++ or named in CXX. No external packages, network, benchmark images, model weights or cluster account are needed. Keep assertions enabled.

## Joint bound and optimal tangent

Run the five small checks below for the new numerical results. All operate on constructed counts.

    python3 -I -B joint_example.py
    python3 -I -B test_joint.py
    python3 -I -B scale.py
    python3 -I -B scalar_loss.py
    python3 -I -B power.py

The power example checks two and four classes on balanced arrays of 16, 128 and 512 units. In both cases the exact raw minimum is positive and the lower endpoint after eight splits is negative. The supplement gives the limiting argument for the two-class case.

[joint.py](joint.py) takes one row per unit, each containing four equal-length class vectors of nonnegative integral counts. Their order is intersection and union for model 0, then intersection and union for model 1. Positive total union is required for each ratio. The inputs to run are rows, the allowed weight factor, a nonnegative calibration and a bisection budget. Use a Fraction for an exact decimal calibration. The caller is responsible for the statistical assumptions and calibration. The returned endpoints enclose the adjusted sample minimum in score points. Compare low and high to the required margin using strict greater-than for a positive declaration. The other keys are the original separate bound, its twofold refinement when applicable, the normal-coefficient lower bound and the raw lower bound. Set trace=True for the lower endpoints and incumbent along the search. The fixed-normal endpoint in the returned dictionary also inherits the calibrated lower endpoint when applicable.

The scalar-loss test constructs actual integer confusion matrices, checks equal scalar releases and opposite worst signs for several class counts, and checks the approximation inequality on 2,160 rational choices of counts and weights. It also checks 50 three-type laws at fixed image size, with all masses above one eighth. A separate adjusted-objective example has a minimum away from all vertices. The test suite checks nested enclosures and independently evaluated rational values. The scale diagnostic checks the optimal tangent, rounding bound and the numerical inequalities behind the scalar sign construction. It uses ordinary floating point for the small optimisation examples. The empirical solver uses a finite integer search for a valid tangent. The optimal-scale characterisation was derived separately after the external study lock.

## Reproduce the central example

Extract this directory and run

    python3 -I -B example.py

The script builds the small repeated-type solver in a temporary directory. Both model comparisons have the same mean and the same scalar influence distribution. In each case there are 2,000 copies of each of two types. A fixed pair has one-sided level 0.05. At a factor of two the raw worst case doubles the weight on the second type. The code evaluates that solution, then uses 1,000 resamples at those weights with a common seed. It checks the formulas against the count vectors and recomputes the adjusted objective at the solver's returned totals using individual weights.

| Quantity, in points unless indicated | A versus B | A′ versus B |
|---|---:|---:|
| Original lead | 2800/561 | 2800/561 |
| Absolute first-order influence | 456000/34969 | 456000/34969 |
| Linearised worst lead | 67600/104907 | 67600/104907 |
| Exact worst lead | 400/813 | −185/542 |
| Paired lower endpoint, rounded | −0.481 | −4.120 |
| Refined paired lower endpoint, rounded | −0.299 | −2.338 |
| Adjusted numerical minimum, rounded | +0.165 | −0.791 |

The repeated-type search resolves the first sign even though the direct paired enclosure cannot. A positive bound in a constructed sample does not verify population coverage. The example demonstrates the calculation on a single pair of artificial distributions. The archive does not reproduce any real-data study.

The small variation in critical values across pairs comes from recomputing the studentised statistics. See [example.json](example.json) for reference output. The last digits and node count may depend on the compiler. The algebra and thresholds are checked in the program.

## Additional checks

Run the following from the same directory.

    python3 -I -B test_paired.py
    python3 -I -B test_bands.py
    python3 -I -B test_public.py
    python3 -I -B test_bracket.py
    python3 -I -B omission.py
    python3 -I -B rare.py

- [paired.py](paired.py) computes the unrestricted lower endpoint in Lemma 1. The paired test compares its lead, spread and adjusted bound against rational evaluations at corners and intermediate points. [envelope.py](envelope.py) supplies the earlier Taylor bound. The public name on the test refers to the method, and all test inputs are synthetic.
- [bands.py](bands.py) tightens the endpoint at a factor of two using eight intervals for the normalised class union. The accompanying test checks 19 exact count arrays, including cases with zero per-unit union. The numbers above are rounded to the nearest thousandth for display. Use the exact endpoints for comparisons.
- [bound.md](bound.md) gives the input format for [bracket.cpp](bracket.cpp), explains the numerical guard and distinguishes its floating-point gaps from a formal proof. The tests include a stationary interior solution, identical models and an unsupported class.
- [omission.py](omission.py) checks the balanced three-type example, the fractional and whole-unit optima and the search gaps. The two stored final bootstrap limits and removal triples are inputs to this check. It does not regenerate those bootstrap limits or run the original search.
- [rare.py](rare.py) verifies the finite-sample missing-type argument by exact binomial arithmetic.



## Honour Thesis | v1.7 endpoint stress check

Run `python3 -IB rare.py` to verify the rare-type tail bounds, then
`python3 -IB rare_check.py` to check the new corollary. The latter enumerates
101 central type counts with rational inequalities and runs the actual
outward-rounded solver on the same synthetic arrays at a fixed coefficient of
83. It does not simulate the bootstrap or estimate a benchmark error rate.

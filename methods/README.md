# Honour Thesis | Method checks for the external comparison

Extract the whole archive. In an environment with Python and NumPy (tested with Python 3.14.6 and NumPy 2.4.4), run `python3 -I -B check.py`. No checkpoint, network access, GPU or image is needed. Subdirectories are part of this code package. Keep it separate from manuscript sources.

The script verifies the archived hashes of the analysis code, historical imports, calibration and protocol. It constructs two predictions on common ground-truth class counts for 24 artificial observations. It applies the actual one-pair evaluation, including the strict studentised bootstrap, the search, both lower bounds, the normal-only comparison and the three simple rules. A second small example checks the raw lower bound against 729 feasible objectives. The test programs also check orientation, missing classes, a tie, the number of usable pivots, the partition of the 31,500 comparison indices, conservative counting and the paired decision criteria. Timing varies across machines. None of the printed decisions is an empirical study result.

## Reading the code

- `research/external/protocol.md` and `research/external/stats/freeze.json` record the prospective choices. The full lock also refers to operational and restricted files that are deliberately absent.
- `research/external/stats/core.py` contains the single-call algorithm. In the demonstration, D is the sample leader's advantage, classic and baseline are the two separate bounds, low and high enclose the adjusted minimum, full is the additional numerical search, and fixed_normal is the lower bound at 1.96. The City multiplier is frozen at its recorded value. The `city_fit.json` file contains aggregate calibration information only.
- `research/joint` gives the integer bounds. `research/external/reference/reference.py` contains the raw affine mixture and witness calculation. The script imports its numerical routines only. Cluster entry points assume the original research environment.
- `research/external/stats/summarise.py` implements conservative decision counts, uncertainty ranges and paired resampling. The nine historical modules under `sources/stage24` match the pre-study hash list. They are invoked through the frozen imports.

The checkpoint manifest and inference routines are provided for inspection. The synthetic check does not import them. The ten release identities, resizing, processors, class order and eligibility checks are visible. A real run also requires private control hashes and authorised inputs. Rebuilding the controls requires the original reference maps.

Scope is the computation from counts and the analysis rules. The check does not establish public access to licensed inputs, verify segmentation inference, refit the City calibration, reproduce the full study, or independently validate a population guarantee. 

## Honour Thesis | v1.7 matched comparison

Run `python3 -IB research/matched/test_compare.py` after extraction.
It checks the common partition and witnesses against the frozen algorithm on
24 small arrays and evaluates the extra plane and endpoint on 3,000 grid points.
The original prospective lock applies to the original methods only. The matched
comparison is retrospective. Individual call records and images are excluded.

The last test of `check.py` uses the two types in S17.1. Its raw mixture gives
0.480752 at a minimising vertex of (1,2) with actual raw lead 400/813.
Using 1.96 gives a refined separate endpoint of -41.152923, a joint root
of -36.764378, and a joint interval of about [-23.986770, -16.718647]
after eight splits. The sample has only two units and illustrates the
calculation. The original protocol, pre-inference lock and frozen calibration
are in `research/external/` and `research/external/stats/`. The lock includes
digests for files excluded from the example. Testing the available files
does not recover any redacted inputs or prove when the lock was written.

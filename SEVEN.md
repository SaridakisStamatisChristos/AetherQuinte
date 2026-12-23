# Seven-runner coverage

One ranked list per engine per race, with all original top-five forecasts unchanged.
The target is the five official finishers, not the first seven. No retraining
or use of outcomes to pick reserves. The same 1,187 retrospective races run
from January 2023 through May 5, 2026.

| Engine | Original five cover | Seven cover | Correct relative order | Exact first five |
|---|---:|---:|---:|---:|
| V2 | 9 | 89 | 1 | 0 |
| V3 | 7 | 93 | 2 | 1 |
| V4 | 9 | 89 | 1 | 0 |
| V5 | 8 | 94 | 2 | 0 |

Relative order permits skipping two runners anywhere and includes exact first-five hits.
Seven runners cover 21 unordered sets of five. Uniform random seven-runner selections
would average 9.30 complete hits across this cohort, summing 21 / C(n,5) across
the actual field sizes. The counts measure coverage, not profitability.

V2 appends the two highest remaining membership scores. V3 sums probability
over finishing orders to obtain each set's mass. V3 and V5 choose the pair
maximizing total mass of covered sets using their respective distributions,
then order the pair by marginal inclusion probability. V4 inherits the original
selector decision, including V2 on ties. V4 is labelled selector in the files.

[Summary](benchmarks/seven-report.json) and ledgers for [2023](benchmarks/seven-2023.csv),
[2024](benchmarks/seven-2024.csv), [2025](benchmarks/seven-2025.csv),
[2026](benchmarks/seven-2026.csv). The local replay used the saved V5 experiment
features and base signals. Each prefix was verified against its earlier forecast
and the 21 combinations were also checked directly against the archive.

For a fresh build install experiment.txt dependencies with Python 3.12 and run
OPENBLAS_NUM_THREADS=1 python seven.py from the repository root.
Run python -m unittest test_seven for the enumeration and order tests.

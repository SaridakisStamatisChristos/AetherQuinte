# Joint finishing order experiment

This branch is for historical evaluation. It does not replace the live predictor.
For V2 and the archive assumptions, see [the paired benchmark](BENCHMARK.md).

## One prediction per race

V3 predicts the five most likely finishers in sequence by maximizing the
probability of the whole ordered prefix. It can select a different set of
horses from V2. A second diagnostic restricts V3 to the five runners V2
selected. The diagnostic is scored separately and never used as a second
chance for the primary prediction.

The learner fits three LightGBM models through 2021. It uses their out-of-time
2022 raw scores to learn five position-specific conditional logits. Each stage
uses within-race centered scores, their squared terms and interactions with the
trot indicator. The risk set excludes all earlier finishers. Training minimizes
the negative log likelihood of the observed ordered prefix plus a ridge penalty.
The base learners are then refitted through 2022 and frozen. No 2023 or later
labels tune those parameters. Prior-day histories may update during evaluation.

For each subset of runners already placed, the probability of the next runner
depends only on the subset and the position. The decoder retains the best log
probability and path reaching each subset, with the empty subset initialized
at zero. It tries each possible last entrant for every subset through size five.
The most probable complete path therefore survives without pruning. For fixed
membership, denominators still include runners outside the selected five.

The likelihood assumes five distinct finishers. It does not model dead heats
or explicitly account for interactions such as drafting or blocking. The
decoder is exact for this model. Real-world probabilities can be miscalibrated.
The cohort was already studied in earlier experiments. A genuinely fresh
forward test would be needed before making a general performance claim.

## Reproduce

Use Python 3.12 from the repository root.

```sh
python -m pip install -r experiment.txt
python -m unittest discover -s tests
python -m unittest test_challenger test_joint
OPENBLAS_NUM_THREADS=1 python joint.py
```

The Joint order workflow runs tests on code pushes. Dispatch it manually on
this branch for the full training job and downloadable models. The script
writes models, stage coefficients, per-race scores and aggregate results in
cache/joint. The report checks all V2 perfect sets and annual totals against
the stored benchmark. Each prefix count requires the first k positions to
match in sequence. Slot counts give credit for a correctly placed horse
even when an earlier position is wrong.

## Observed results

[Full report](benchmarks/joint.json) · [Stage coefficients](benchmarks/joint-coefficients.json)

| 1,187 races | V2 | V3 joint | V3 ordering only |
|---|---:|---:|---:|
| All five in any order | 9 | 7 | 9 |
| Exact first two | 44 | 46 | 47 |
| Exact first three | 7 | 10 | 11 |
| Exact first four | 0 | 2 | 0 |
| Exact first five | 0 | 1 | 0 |
| Correct individual positions | 700 | 728 | 694 |

Any-order counts include exact matches. The full model retained three of
V2's nine sets, lost six, and added four. The single exact hit was Vichy R1C4,
3 June 2024. Enumerating all 240,240 prefixes separately confirmed the same
mode as the subset decoder. The [published arrival](https://www.zone-turf.fr/rapports/r1-c4-prix-de-la-source-vichy-celestins-1042076.html)
also agrees. This is retrospective, not a contemporaneous prediction. One hit
cannot establish that V3 is superior. Production remains unchanged.

The local run reused the original V2 feature cache and V2 base models.
Calibration used a separate fit through 2021. The repository regenerates
features with groupwise shifted cumulative totals instead of subtracting
the current day from a cumulative sum. These are mathematically equivalent
but floating-point differences are possible. The full rerun checks V2 parity.

# Quinté+ field ranker experiment

This research branch keeps the live site unchanged. It measures the selection of one
ordered list of five starters per race. A perfect set also counts if the sequence
is exact. No alternative selections, odds, tickets or post-race substitutions.

## Reproduction

Use Python 3.12 in a clean virtual environment.

```sh
python -m pip install -r experiment.txt
python -m unittest test_challenger
OPENBLAS_NUM_THREADS=1 python challenger.py
```

The audit workflow stores the three trained LightGBM models, comparison.json
and paired.json in the field-ranker artifact. The paired file contains a race key
and two score records per race. No raw runner tables are distributed.

## Design

The original archive function determines eligibility, runner order and the
payout-labelled Quinté+ cohort. Both approaches fit on eligible races through
December 2022. Model parameters remain frozen. Prior results, including those
from earlier test days, update historical features as they would in daily use.
The baseline is refitted separately for trot and gallop. The challenger pools
disciplines and permits interactions via decision trees.

89 columns include field-relative form and earnings, class changes, time off,
and smoothed rates for horses, connections, partnerships and local tracks.
Entity rates are centered against 1/n and 5/n for n starters. They use only
completed earlier dates. The three 160-tree models target top-five inclusion,
graded order (XE_NDCG), and winning. Raw scores are standardized within each
field. Membership weights are 65%, 25%, 10% respectively. Ordering weights
are 15%, 45%, 40% applied only to the selected five.

The benchmark is retrospective. The original scores were already known before
this design. A paired exact binomial test compares changed outcomes only,
assuming independent races under a symmetric null. The sample is too small
to estimate exact-order performance precisely. Horse names are imperfect
identifiers. The original archive does not establish point-in-time provenance
for every field, including career statistics. These results do not validate
the live odds blend or estimate financial returns.

## Paired backtest

[Machine-readable counts and race IDs](benchmarks/field-ranker.json) ·
[Training run and model artifact](https://github.com/SaridakisStamatisChristos/AetherQuinte/actions/runs/51275273434)

| Dates | Eligible races | Original any order | Challenger any order | Original exact | Challenger exact |
|---|---:|---:|---:|---:|---:|
| 2023 | 357 | 0 | 1 | 0 | 0 |
| 2024 | 358 | 0 | 2 | 0 | 0 |
| 2025 | 350 | 2 | 4 | 0 | 0 |
| 2026 through May 5 | 122 | 0 | 2 | 0 | 0 |
| Total | 1,187 | 2 | 9 | 0 | 0 |

All nine challenger successes were new and both original successes were lost.
The paired two-sided p-value for perfect sets is 0.06543. The sample supports
further forward testing. It does not establish a repeatable 4.5-fold advantage.
Neither engine produced an exact-order hit. Mean overlap increased from 2.120 to
2.377. Winner matches rose from 184 to 245. The deployed predictor remains unchanged.

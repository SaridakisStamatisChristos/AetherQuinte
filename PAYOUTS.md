# Historical Quinté+ payout replay

[Full CSV in euros](benchmarks/payouts.csv) includes exact, unordered and bonus components, profitable race counts and the largest-race sensitivity check.

Each scenario independently covers all 1,187 races from January 2023 to May 5, 2026.
One ordered list generates one €2 line for every five-element subset, keeping list order.
Exact counts refer to winning lines within a list. All-five counts include exact hits.
Ranking prefixes through seven reproduce the saved lists. Six uses the first six.
For eight through twelve V2 follows membership scores, V3 and V5 append the runner
adding the most covered probability, and V4 follows the frozen selector.
Short fields use all available starters. The numbers capped at sizes 9, 10, 11 and 12
were 1, 1, 2 and 5 respectively. No race was dropped.

Published dividends are gross returns. Each line receives at most one tier.
Before 4 November 2023 Bonus 4 required the first four, and Bonus 3 required
the first three without fourth. From that date Bonus 4sur5 covers exactly four of
the five and Bonus 3 requires the first three without fourth or fifth.
Use Ordre + Tirelire instead of Ordre when offered, never both. No Max or Flexi.
The historical PMU pool is held fixed. This ignores possible dividend dilution,
stake limits, taxes, and changes between forecast and final starter lists. Results
are retrospective and use a previously examined benchmark.

| Engine | Picks | All five | Exact | Cost € | Gross € | Net € | ROI | ROI excluding best race |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 | 5 | 9 | 0 | 2,374.00 | 1,222.60 | -1,151.40 | -48.50% | -54.01% |
| V2 | 6 | 38 | 0 | 14,244.00 | 7,612.40 | -6,631.60 | -46.56% | -50.33% |
| V2 | 7 | 89 | 1 | 49,854.00 | 25,877.60 | -23,976.40 | -48.09% | -49.93% |
| V2 | 8 | 154 | 2 | 132,944.00 | 63,926.80 | -69,017.20 | -51.91% | -54.15% |
| V2 | 9 | 277 | 4 | 298,984.00 | 164,084.40 | -134,899.60 | -45.12% | -50.61% |
| V2 | 10 | 408 | 5 | 597,856.00 | 319,965.80 | -277,890.20 | -46.48% | -49.21% |
| V2 | 11 | 538 | 9 | 1,095,556.00 | 741,017.60 | -354,538.40 | -32.36% | -49.56% |
| V2 | 12 | 695 | 10 | 1,875,676.00 | 1,114,402.60 | -761,273.40 | -40.59% | -50.63% |
| V3 | 5 | 7 | 1 | 2,374.00 | 3,287.60 | +913.60 | +38.48% | -50.27% |
| V3 | 6 | 42 | 2 | 14,244.00 | 45,107.80 | +30,863.80 | +216.68% | -24.30% |
| V3 | 7 | 93 | 2 | 49,854.00 | 61,789.60 | +11,935.60 | +23.94% | -44.99% |
| V3 | 8 | 150 | 2 | 132,944.00 | 97,427.40 | -35,516.60 | -26.72% | -52.59% |
| V3 | 9 | 275 | 5 | 298,984.00 | 211,496.40 | -87,487.60 | -29.26% | -40.76% |
| V3 | 10 | 402 | 8 | 597,856.00 | 370,822.60 | -227,033.40 | -37.97% | -43.71% |
| V3 | 11 | 558 | 11 | 1,095,556.00 | 631,984.00 | -463,572.00 | -42.31% | -45.43% |
| V3 | 12 | 706 | 16 | 1,875,676.00 | 1,193,360.60 | -682,315.40 | -36.38% | -46.41% |
| V4 | 5 | 9 | 0 | 2,374.00 | 1,240.40 | -1,133.60 | -47.75% | -53.25% |
| V4 | 6 | 37 | 0 | 14,244.00 | 7,662.40 | -6,581.60 | -46.21% | -49.98% |
| V4 | 7 | 89 | 1 | 49,854.00 | 25,455.60 | -24,398.40 | -48.94% | -50.78% |
| V4 | 8 | 154 | 2 | 132,944.00 | 63,715.40 | -69,228.60 | -52.07% | -54.31% |
| V4 | 9 | 278 | 4 | 298,984.00 | 164,141.40 | -134,842.60 | -45.10% | -50.59% |
| V4 | 10 | 408 | 6 | 597,856.00 | 321,267.60 | -276,588.40 | -46.26% | -48.99% |
| V4 | 11 | 543 | 10 | 1,095,556.00 | 753,473.60 | -342,082.40 | -31.22% | -48.42% |
| V4 | 12 | 698 | 12 | 1,875,676.00 | 1,122,587.20 | -753,088.80 | -40.15% | -50.19% |
| V5 | 5 | 8 | 0 | 2,374.00 | 1,128.00 | -1,246.00 | -52.49% | -57.99% |
| V5 | 6 | 37 | 1 | 14,244.00 | 41,388.00 | +27,144.00 | +190.56% | -50.44% |
| V5 | 7 | 94 | 2 | 49,854.00 | 62,785.60 | +12,931.60 | +25.94% | -42.99% |
| V5 | 8 | 159 | 2 | 132,944.00 | 99,250.80 | -33,693.20 | -25.34% | -51.22% |
| V5 | 9 | 277 | 4 | 298,984.00 | 192,548.40 | -106,435.60 | -35.60% | -47.10% |
| V5 | 10 | 400 | 7 | 597,856.00 | 359,581.80 | -238,274.20 | -39.85% | -45.60% |
| V5 | 11 | 551 | 11 | 1,095,556.00 | 610,947.00 | -484,609.00 | -44.23% | -47.35% |
| V5 | 12 | 707 | 14 | 1,875,676.00 | 1,174,385.00 | -701,291.00 | -37.39% | -47.43% |

ROI is 100 times total net divided by total stake. The sensitivity column drops
the entire highest gross race for each configuration, including its cost.
The five positive scenarios all reverse sign under this check.

## Reproduction

Install experiment.txt in Python 3.12. Run OPENBLAS_NUM_THREADS=1 python payout.py
and then python verify_payout.py. The replay here reused cached base signals and
the frozen published parameters. The reproduction script rebuilds the base models.
The cache files ledger.csv and summary.csv use integer cents for money.
The separate verifier enumerated 8,134,976 lines across 37,984 race/configuration
pairs, using the per-euro archive column and date-based tiers. Every total agreed.

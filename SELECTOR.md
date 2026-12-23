# Learned selector

One ordered forecast per race, copied intact from V2 or V3. Identical lists count
once. The gate never substitutes runners or gets a second try.

| Engine | 5/5 any order, including exact | Exact 5/5 | Mean overlap |
|---|---:|---:|---:|
| V2 | 9 | 0 | 2.37742 |
| V3 | 7 | 1 | 2.38500 |
| Selector | 9 | 0 | 2.37911 |

The two engines agreed on the whole sequence 231 times. Among 956 disagreements,
the selector used V2 821 times and V3 135 times. It retained the same nine perfect
sets as V2 and missed all four that were unique to V3, including the exact hit at
Vichy on 3 June 2024. The union of 13 perfect sets requires hindsight and is not
a score for a one-list system. The experiment gives no reason to switch production.

## Design

The base models trained through 2021 generate out-of-time signals for 2022.
For each of quarters two through four, fit stage coefficients only on earlier
2022 quarters. Use disagreements in races of at least ten starters, across
all eligible disciplines. The three quarters contribute 1,684, 1,775 and 2,207
examples. The gate fits a ridge regression with penalty 500 on standardized
field, margin, strength and disagreement features. Its target is V3 minus V2
reward. Reward is (hits / 5) cubed plus 0.25 times the fraction of correct
positions. This surrogate provides denser supervision than rare exact matches.
Choose V3 for positive estimated advantage, otherwise V2.

The test runs from January 2023 to May 5, 2026 on the original 1,187 Quinté+
races. Both base approaches use the original through-2022 fits, including the
2022 V3 stage calibration. Prediction receives unlabeled fields. Scoring only
starts after writing decisions. The same test years informed earlier research,
so this is a retrospective comparison. See [V3](JOINT.md) for archive limits.

## Evidence and reproduction

- [Race ledger](benchmarks/selector-ledger.csv) records the source, number of
  correct runners and exact-order flag. Same means both orders were identical.
- [Results and IDs](benchmarks/selector.json) and [weights](benchmarks/selector-weights.json).
- The local run reused existing cached V2 and V3 models, features and stage
  coefficients. The selector was newly trained. Two replays agreed byte for byte.
  Every baseline race was checked for matching hit count and exact flag.
- For a fresh build use Python 3.12 and the commands below. The manual Learned
  selector workflow also builds from scratch. Push CI runs tests only.

```sh
python -m pip install -r experiment.txt
python -m unittest discover -s tests
python -m unittest test_challenger test_joint test_selector
OPENBLAS_NUM_THREADS=1 python selector.py
```

The cache/selector directory holds decision lists, fitted models, stage
coefficients, selector weights, paired scores and the aggregate report.

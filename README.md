# AetherQuinte

[Open the dashboard](https://saridakisstamatischristos.github.io/AetherQuinte/) · [Refresh runs](https://github.com/SaridakisStamatisChristos/AetherQuinte/actions/workflows/pages.yml) · [Forecast ledger](https://github.com/SaridakisStamatisChristos/AetherQuinte/tree/forecasts)

A CPU-only French Quinté+ forecasting experiment. The website displays runner numbers,
notices late or missing feeds, and compares forecasts to subsequently confirmed results.
No betting integration, paid service or API key. Model probabilities are estimates.

## Run locally

Use Python 3.12 with timezone data installed. Commands assume the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m quinte.update
python -m http.server 8020 --bind 127.0.0.1 --directory web
```

Open http://127.0.0.1:8020/ and rerun the update command to refresh.
Windows users can activate with .venv/Scripts/Activate.ps1 and install tzdata.
A first run after the race produces no forecast until the next eligible card.
For the optional browser check, install playwright and Chrome, then run
`python smoke.py http://127.0.0.1:8020/` while serving.

## Data flow

1. GitHub Actions targets 13 and 43 minutes past 05–21 UTC, plus main pushes
   and manual runs. Scheduling and Pages cache propagation are best effort.
   Programme dates and display times use Europe/Paris. Source diagnostics are manual.
2. The unofficial PMU Turfinfo programme identifies QUINTE_PLUS or E_QUINTE_PLUS.
   Offline service is preferred, with online programme fallback. One participants
   request per upcoming race provides pre-start form and optional live win odds.
   Missing numbers, unexpected statuses, field-size mismatches and finished races
   cannot produce a new forecast. Rejected updates retain the previous snapshot.
3. Two regularized conditional logits compare runners within a race. Form features
   include recency, career statistics, earnings, driver and trainer ratings, age
   and starting position. A complete
   set of timestamped win prices within the last hour enables an experimental
   50/50 logarithmic pool with normalized inverse prices. Otherwise only form is used.
   Same odds for multiple horses can produce tied market ranks.
4. An exact Plackett–Luce subset recursion sums all possible prefixes through
   fifth place without simulation noise. Each prefix distributes its mass among
   remaining starters in proportion to their strengths. Win, top-three and
   top-five columns sum to 1, 3 and 5 before rounding. This assumes a complete
   order and ignores correlated tactics and the possibility of too few finishers.
5. The forecasts branch holds derived snapshots and evaluation metrics. Each update
   makes a regular fast-forward commit. Git history retains earlier revisions.
   The latest ledger covers up to 365 days. Main stays free of generated cards.
   Final results never create a forecast retrospectively. Unresolved cards are
   retried for three prior days. A dead heat within the first five or an unknown
   finisher stays unscored. Late withdrawals can hurt a frozen forecast.
6. Only the web directory is deployed. The Pages source must be GitHub Actions.
   Use the refresh workflow manually if a schedule is missed. A green build can
   still contain a feed warning. Check capture time, issues and the official card.

## Reproduce the historical test

[French horse racing archive](https://huggingface.co/datasets/annaelmoussa/horse-racing-france)
by annaelmoussa, Jan 2014 through 5 May 2026. The immutable revision is recorded in
model.json and train.py. No raw archives are committed or published by this project.
The archive lists its licence as other. PMU interfaces are unofficial and may change.
Access does not establish redistribution rights. Check applicable terms before reuse.

```sh
python -m pip install -r training.txt
OPENBLAS_NUM_THREADS=1 python train.py
```

Training downloads fifteen pinned Parquet shards to cache and overwrites local
model.json. The Fit and audit workflow instead outputs a reviewable artifact.
Review data provenance, metrics and schema before promoting replacement weights.
Re-running on an unchanged archive provides no new observations.

- Finalized races with 6–24 active runners and five unique, untied leading places.
  Quinté+ evaluation uses the payout type as a post-race label for cohort selection
  only. Missing payout records can bias that subset.
- Winner likelihood is normalized within race. Evaluation fits through 2022 and
  scores each subsequent year without refitting. Production refits on the full
  eligible archive after evaluation. Historical runner attributes are assumed to be
  pre-race records. Independent point-in-time provenance has not been established.
- The random reference for top-five overlap is 25 divided by field size.
  The archive has final dividends but no pre-race prices, so there is no
  time-matched price baseline.
- Driver and trainer ratings compare past wins with 1/n per start. Training uses
  strictly earlier days. Each test year uses a table frozen on 31 December before it.
  The live table is frozen at the archive's last day and ages until the next fit.
- The payout replay stakes one line per race on the model's five, plus a win bet on
  the first pick, at published dividends. It ignores the bettor's effect on the pool.
  From 2023 to 5 May 2026 the Quinté+ line returned -63.5% over 1,187 races and the
  win bet -21.5%. Over all 41,114 priced races the win bet returned -11.9%.
  roiWithoutBest drops the single best race. The model is not profitable.
- Forward evaluation compares market, form and blend only on paired observations
  with usable prices. Winner log loss is minus the natural log of the probability
  assigned to the eventual winner. Hits ignore order. Exact matches require order.
  The dashboard displays these prospective comparisons once available.

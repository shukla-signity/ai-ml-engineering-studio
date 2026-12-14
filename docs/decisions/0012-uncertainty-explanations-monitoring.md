# ADR 0012: Uncertainty, explanations, the model card and monitoring (Phase 5E)

A prediction used to be a bare number or label. Now it says how sure it is, why, and whether the
input is one the model has seen the like of; and a model in production is watched. Nothing here
involves an LLM: every number is computed from the data.

## Principle: nothing is fitted on the test set
Calibration and intervals need held-out data. The test set is scored exactly once (ADR 0007),
so they are fitted on the **out-of-fold predictions of the training rows** — each training row
predicted by a model that never saw it, which the engine already computes for the weak-segment
check. The test set is used afterwards only to *report* how well they worked
(`test_coverage`, `brier_test_before/after`). No selection depends on it.

Each part is its own file next to the model, hash-checked on read like the model itself:
`uncertainty.json`, `reference.json`, `card.json`. A model trained before this phase lacks them and
keeps serving; its response says `uncertainty: unavailable` instead of pretending.

## Calibrated probabilities
* Two classes: Platt scaling (a logistic map on the log-odds of the model's probability).
  More classes: temperature scaling (one number that softens or sharpens the probabilities).
* It is **applied only if it lowers the Brier score by at least 1%** on the out-of-fold rows;
  otherwise the status is `not_needed` and probabilities pass through untouched. The test-set Brier
  before and after is stored as evidence. Random forests and boosted trees are the usual
  beneficiaries; logistic regression is often already calibrated.
* `prediction` is still the model's own label (the one the gate measured); `probabilities` are the
  calibrated ones. For a binary model with an unusual threshold the label and the 0.5 point of the
  probabilities can disagree. We kept the measured label rather than silently changing the decision rule.

## Intervals (conformal)
* Regression: split-conformal on out-of-fold absolute residuals. The half-width `q` is the
  ⌈(n+1)·0.9⌉-th smallest residual, so about 90% of new rows should land in `prediction ± q`.
  The lower bound is clipped at 0 when every training target was non-negative. The intervals are
  the same width for every row (no heteroscedastic model); that is honest but not tight.
* Forecast: one half-width **per step**, from rolling-origin back-tests: forecast `horizon` periods
  ahead from up to 8 earlier cut-offs inside the training and validation periods, and take the
  errors per step. Steps with fewer than 10 errors borrow the pooled quantile; widths never shrink
  with the horizon. With too little history (under 30 back-test errors) there is no interval.
* Guarantee and its limit: the coverage promise holds when new rows resemble the training rows. It
  is checked once on the test rows and reported (`test_coverage`); if it falls more than 5 points
  short, the model card says the intervals are optimistic. Under drift they are not trustworthy,
  which is what the monitor is for. Grouped or time-ordered data breaks exchangeability somewhat.

## Explanations
* LightGBM: exact TreeSHAP via the booster's `pred_contrib`. Linear/ridge: coefficient × (value −
  training average), using averages saved in `reference.json`. Forests, single trees and baselines:
  `explanation.status = unavailable` with the reason. Contributions are summed per **input column**
  (a one-hot category or a date is one line), in the model's raw units, before calibration.
* Additivity is tested: base + all contributions equals the model's output.
* Capped at 100 rows per request. An explanation says what the model used, not what causes the outcome.

## Input warnings
Computed against `reference.json` at predict time: a number outside the training min/max, a category
never seen (only when the training set's categories were all recorded), text in a number column
(treated as missing), and inputs not sent at all. Warnings never block a prediction.

## Model card
Importances are *permutation importance on the held-out test rows* (up to 2,000, 5 repeats): shuffle one
column, measure the score drop. It describes the model; nothing is chosen from it. The learning curve
uses cross-validation inside the training rows at 20–100% of the data and a one-line verdict
("still improving" / "levelled off"); it is skipped above 60,000 rows or when the time budget is
nearly spent. The card also holds the baseline comparison, weak segments and a rule-generated list of
limitations. Forecasts get a smaller card (no column importances).

## Monitoring
* **Prediction log.** Every served row is stored per tenant (features as sent, with unsent inputs
  as null, and the answer) and returns a `prediction_id`. `STUDIO_PREDICTION_LOG_SAMPLE_RATE` (default
  1.0) samples at high volume; sampled-out rows have `prediction_id: null` and can't get an actual.
  A logging failure never fails a prediction. Rows older than `STUDIO_PREDICTION_LOG_RETENTION_DAYS`
  (30) are deleted, with their actuals. **The log holds customer data**; it lives in the tenant's own
  rows and is never sent to an AI provider.
* **Actuals.** `POST /models/{ref}/actuals` attaches the real outcome to a `prediction_id`; sending
  one again replaces it. An id from another tenant or another model is reported as unknown and
  stores nothing (a composite foreign key backs this at the database level).
* **Monitor job** (`monitor`, per tenant and model name, production version only). Over the newest
  5,000 rows in the last 7 days it computes the population stability index (PSI) of every feature
  and of the model's own outputs against the training summary, missing and unreadable rates, and
  once ≥ 30 actuals exist, live MAE / WAPE / accuracy against the test-set value. PSI below 0.10 is
  stable, 0.10–0.25 a shift (warning), 0.25 or more drift (critical). **Drift** = any feature at 0.25
  or more. Fewer than 100 logged rows gives `insufficient_data`, which leaves alerts untouched.
  PSI shares are floored at 0.5%: with a few hundred rows a smaller share cannot be told from zero,
  and an empty bin would otherwise dominate the number.
* **Alerts** (`drift`, `prediction_shift`, `input_quality`, `performance`, `retrain_recommended`).
  At most one live alert per (model, kind, key): a condition that persists refreshes its alert, and
  one that clears resolves it. An admin can acknowledge an open alert; that does not hide it.
* **Scheduling.** The worker, every `STUDIO_MONITOR_INTERVAL_S` (default 3600; 0 turns it off), prunes
  the log and queues one monitor job per production model with at least 100 new rows since its last
  run, never two for the same model. `POST /models/{ref}/monitor` runs one now.
* **Hand-off to retraining.** The latest complete run of the *current production* model sets the
  `drift` check of `GET /models/{name}/retrain-check` (5D left it "not monitored"). A recommendation
  is all there is: **nothing retrains or promotes itself.** Automatic retraining was deliberately not
  built: a retrain needs *new data* the tenant has to append, and a model that is retrained on the
  same rows would be the same model. When the data is appended, retrain and promotion follow the
  5D rules (full retrain, challenger must beat the champion on the same test rows).

## Known limits
* Intervals are constant-width per model (per step for forecasts), not per row.
* Calibration is global, not per segment; the weak segments on the card are where it matters.
* Drift is measured one feature at a time; a change in how features relate is seen only through the
  live-error check, which needs actuals.
* Forecast models have no input drift check (they have no input columns); only live error against
  actuals is monitored. Forecast points are logged per (series, date), capped at 500 per call.
* The monitor looks at the production version only; a candidate's traffic is not monitored.
* Explanations for forests and trees are not available.

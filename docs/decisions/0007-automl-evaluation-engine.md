# ADR 0007: AutoML selection and evaluation engine (Phase 5C)

`train_task` now runs `studio.ml.automl` instead of one RandomForest. The request can be the
older `{dataset_id, target, task}` or a `task_spec` (validated first; a bad spec is a 422 listing
the issues). Nothing about the choice of algorithm or winner involves an LLM.

## How a run works
1. **Dedupe, then split.** Exact duplicate rows are removed, then the test set is cut (20%) before
   anything else sees the data. Stratified for classification; grouped by `entity_column` so no
   entity is on both sides; recipe tables have one row per entity already. Forecasts are cut by
   time: test = last `horizon` periods, validation = the `horizon` before them.
2. **Features are planned from the training rows only** (`plan_features`), so the test set can't
   influence encoding or exclusions. Columns the quality report excluded are dropped.
3. **Candidates** (`automl/candidates.py`): baseline (prior/median) and a linear model always;
   decision tree up to 50k rows; random forest up to 200k rows; LightGBM at any size. Anything over
   the rows x features cost budget is skipped and the reason is stored. Forecast: naive,
   seasonal naive (needs two full seasons), Ridge on lags, LightGBM on lags.
4. **Tuning.** `HalvingRandomSearchCV` (8 settings, factor 3) when the training set has 400+ rows,
   otherwise `RandomizedSearchCV`. After 80% of the time budget the remaining candidates run with
   defaults and say so. Seed 42 everywhere and recorded. Forecast candidates use a small grid
   scored on the validation block (halving's random subsampling doesn't respect time order).
5. **Choosing.** Rank by CV score minus a penalty for a train-vs-validation gap above 15%. Among
   models within one standard error of the best, the simplest wins. The baseline never wins.
   Per-segment results come from out-of-fold predictions on the biggest categorical columns; a
   clearly worse segment is a `warn` on the gate.
6. **One look at the test set**, then the gate: beats the baseline by a margin (classification
   +0.02 on the primary metric, regression -5% MAE, forecast -5% WAPE), test score is close to CV
   score, and the test set is big enough. A failed gate still saves the model but records
   `gate.passed = false`; deciding what a failed gate blocks belongs to 5D (model versions).
   Primary metric: PR-AUC if the minority class is under 20%, else ROC-AUC; macro-F1 for several
   classes; MAE for regression; WAPE for forecasts.

## Tracking
`experiments` (one row per attempt; split, feature config, selection reasons, test metrics, gate,
task spec, intent id) and `experiment_candidates` (algorithm, params, CV mean/std, train score, gap,
fit seconds, peak RSS, status, rank). `experiments.output_key` is the attempt's storage prefix, so
`GET /models/{id}/experiment` returns the attempt that actually produced the model, never a retried
or late one. Retries start from scratch.

## Known limits
- Peak RSS is the process high-water mark (`ru_maxrss`), so it never goes down between candidates.
- The shipped model is the one that was tested (fit on the training split); it is not refit on
  train + test. Forecasts ship fit on train + validation with the whole history for forward use.
- Forecasts ignore covariates (price, discount) until they can be supplied for the future periods.
  statsmodels ETS from the plan is not included (not a dependency yet).
- The time budget is checked between candidates, not inside a search.
- `amount_column` was added to `TaskSpec` so RFM features can use it; it's optional.
- The older `train_model` was removed; the old `/predict` still works for tabular models, and a
  forecast model's `/predict` returns its forecast.

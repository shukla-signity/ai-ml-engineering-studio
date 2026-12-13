# ADR 0006: TaskSpec, label recipes and feature engineering (Phase 5B)

## Decisions
- **One contract, many producers.** `TaskSpec` (`ml/taskspec.py`) is what training will consume.
  The guided form builds it now; the intent engine (5H) will build it later. Both pass through
  `validate_task_spec`, which only reports problems in plain language and never repairs a spec.
  Exposed as `POST /datasets/{id}/taskspec/validate` (no job, nothing stored).
- **Labels come from code, not from an LLM.** `ml/recipes.py` holds `inactivity_churn`,
  `future_purchase_of` and `aggregate_forecast`. A spec names a recipe and its parameters; each
  recipe fixes a cutoff, so features use rows up to the cutoff and labels look only after it.
- **Features are planned once, rebuilt from JSON.** `plan_features` inspects the training frame and
  returns a `FeatureConfig` (stored with the model in 5D). `build_preprocessor` rebuilds the same
  transformer from it. Date day/month order is fixed at fit time so a small prediction batch can't
  change how dates are read.
- **Tabular**: median fill plus missing flags; one-hot for up to 20 categories; sklearn
  `TargetEncoder` (internal cross-fitting) above that; dates become parts; numbers stored as text
  are parsed; report-excluded, constant, empty, target/time/entity columns are dropped with a reason.
- **Entity/RFM** and **forecast** features use only the past: rolling stats are shifted by one
  period, RFM ignores rows after the cutoff. Tests rewrite the future and assert features at t are
  unchanged, and that every label period is later than its feature period.

## Known limits
- Forecast covariates (price, discount) are used as they are in the same period: the caller must
  know them in advance.
- Missing periods in a series are filled with 0, right for sales, wrong for e.g. temperature.
- Wiring into `train_task` and selecting among models is Phase 5C; `train_model` is unchanged.

# 0005: Dataset quality report (Phase 5A)

## What it is
`studio.quality.build_report(df, target, task)` inspects a dataset and, when given a target
and task, judges it for that goal. It runs as a background `quality` job. The result is JSON
stored in `dataset_reports` (one row per dataset + target + task; `''` means "no target").

* On **upload** a target-less report is queued automatically (`STUDIO_QUALITY_ON_UPLOAD`).
* `POST /datasets/{id}/analyze` (`{target, task}` or nothing) queues a goal-specific one.
  Asking again while the same report is still being built returns the same job.
* `GET /datasets/{id}/report[?target=&task=]` returns `ready` (200, with the report),
  `pending` (202) or `failed` (200, with the error); 404 if nothing was ever requested.

## No opaque score
Each check returns `pass | warn | fail`, the measured value, the threshold and a plain
sentence. `summary.suitable` is "no check failed". All thresholds live in
`quality/config.py` and are embedded in every report, so a verdict can be checked against
the numbers that produced it.

**What `fail` means.** The data cannot give a trustworthy model as it is *and the platform will
not quietly repair it*: too few rows, an unusable or constant target, a target that is mostly
missing, a dominant class (>100:1), half the rows duplicated, no usable feature left.
Everything the platform handles itself (a constant, identifier-like, nearly empty or leaking
column) is `warn` plus an entry in `excluded_columns` with the reason. Phase 5B reads that map
and drops those columns. This keeps "suitable" from blocking a dataset that is fine once an
obviously useless column is removed.

## Checks
rows, duplicate rows, target missing / usable / fits the task, class balance, missing values,
constant columns, identifier-like columns, column types (numbers stored as text, mixed or
ambiguous or impossible date layouts), outliers, date coverage (span, granularity, gaps),
group coverage, recent-vs-overall shift (PSI) and target leakage.

* **Leakage** scores each feature *alone* against the target with out-of-fold (3-fold) models:
  a depth-4 tree for numbers, a category-majority rule for categories (missing counts as a
  category, since "is missing" can itself leak). Classification score is balanced accuracy
  rescaled so chance = 0; regression is R squared floored at 0. >= 0.90 warns and keeps the
  column; >= 0.98 excludes it. A name hint (`refund`, `outcome`, `churn`...) only matters
  together with a score >= 0.5, so names alone never accuse a column.
* **Identifiers**: text that is >90% unique, consecutive integers, or unique integers whose
  name says id/index.
* **Dates** arrive as text (ingestion keeps them so). Layouts are recognised by shape, day
  vs month order is decided from values that can only be one (25/12 vs 12/25), and a column
  with both orders or several layouts is reported as mixed.
* **Shift** compares the most recent 20% of rows (by the date column with most valid
  dates) with all dated rows, PSI >= 0.25 warns. Missing values form their own bin.
* **Outliers**: values outside Q1 - 1.5 IQR .. Q3 + 1.5 IQR. A column where at least half the
  values are identical (IQR 0) is skipped: its spikes are the data, not mistakes.
* A column holding one value plus some missing cells is *not* constant: whether it is missing
  is information (Phase 5B adds missing indicators). The older upload warning in
  `profile_frame` still says "constant" for it; it is only a hint at upload.

## Deviations from the plan, and why
* **Polars lazy mode / 200k sample.** Uploads are capped at 50 MB, so every cheap check runs
  on all rows with eager Polars (300k rows analyse in well under a second). Only the leakage
  screen fits models, so only it samples (stratified for classification, at most 20k rows, and
  the report says so under `sampling`). A single cap used everywhere would have made counts
  inexact for no gain.
* **"A feature with a timestamp after the target"** needs the notion of a target time and a
  prediction horizon. That arrives with `TaskSpec` in 5B, so the check is deferred there
  instead of guessing here.

## Robustness
* One crashing check cannot take the report down, but it is never silent: it is listed in
  `errors`, `summary.incomplete` is true, and the other checks still run (tested).
* Reports are plain JSON: NaN/inf (which Postgres JSONB rejects) become null, numpy scalars
  become numbers (tested with `allow_nan=False`).
* The report is a pure function of an immutable dataset, so the job writes it straight to the
  database; a retried or late attempt writes the same bytes. `save_report` refuses to
  overwrite a row owned by another tenant, and a composite foreign key
  `(dataset_id, tenant_id) -> datasets(id, tenant_id)` makes a report attached to someone
  else's dataset impossible.
* Quality jobs do not count against `max_queued_jobs` for *training* (uploading a file must
  not block training), but `analyze` is limited by it.

## `schema_summary(profile, report)`
The only dataset context that may be sent to an LLM (Phase 5H). Column names, kinds, missing %,
distinct counts, numeric min/max/mean, date ranges, flag codes and excluded-column reasons.
No rows. The most common values of a category are row data, so they appear only with
`include_top_values=True` (a tenant opt-in in 5G). Check messages are left out because they
can quote values; only check ids go in.

## Known limits
* Day-first is assumed when every date in a slash/dash/dot column is ambiguous (reported).
* Leakage sees one feature at a time; a leak that needs two columns together is not found.
* No UI yet: the report is served by the API; the dashboard is Phase 5F.

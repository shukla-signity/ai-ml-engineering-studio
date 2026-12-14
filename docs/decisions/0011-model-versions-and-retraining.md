# ADR 0011: Model versions, promotion, rollback and retraining (Phase 5D)

Training used to end at "a model id". Now every finished run is a **version** of a named model,
exactly one version serves, and a new one has to prove itself against it before it replaces it.
Nothing here involves an LLM.

## Names and versions
* A model has a **name** (`model_name` on `POST /models/train`; default `<target>-<kind>`, e.g.
  `spend-regression`). Names are lowercase `[a-z0-9._-]`, at most 63 characters, and can't look
  like a 32-character hex id, so a reference is unambiguous: a hex id is a model id, anything
  else is a name.
* A name is for **one goal**. Training under an existing name with a different target or a
  different kind of task (classification / regression / forecast) is a 409 `model_name_in_use`.
* `GET /models` lists names; `GET /models/{name}/versions[/{v}]`, `/history`. A name in place of a
  model id on `GET /models/{ref}`, `/experiment` and `/predict` means *the production version*;
  the response says which version answered. Ids keep working exactly as before.

## Registration comes from the database, not from the child process
A version is created from the finished job (`status = done`) joined to the experiment whose
`output_key` equals the job's `output_key`: the same rule that already stops a late or retried
attempt from being mistaken for the real one. `ModelVersionRepo.sync(tenant)` does it and is idempotent. The
worker calls it right after a train job completes; the API calls it before reading models and
before queuing a train. If either misses (a crash between "job done" and "registered"), the next
call catches up. It also **back-fills models trained before this phase** as version 1 of their
default name, so nothing has to be migrated by hand. One advisory lock per tenant serialises
registration, promotion and rollback.

## States
| status | meaning |
|---|---|
| `candidate` | passed its gate, not serving |
| `production` | serving. At most one per (tenant, name), enforced by a partial unique index |
| `archived` | was production once; stays loadable and can be rolled back to |
| `rejected` | failed its promotion gate. `CHECK` constraints stop it ever being production |

The first version that passes its gate becomes production on its own (it has nothing to beat).
Every later version starts as a candidate: **training never changes what is serving.**

## Champion / challenger
When a name already has a production version, the train job carries `champion_model_id`. After the
new model is fitted, the champion is loaded (hash-verified like every artifact) and scored on the
**new model's untouched test rows** with the same primary metric. The result is stored on the
experiment and on the version: `compared` (both scores, `delta` where positive means the new model
is ahead whichever way the metric points, `n_test`) or `not_comparable` with the reason (forecast
models, a different set of classes, columns the champion needs that the new data lacks, a
champion that cannot score the rows). A broken or missing champion never fails the new training.

**Promotion** (`POST /models/{name}/versions/{v}/promote`, admins only) requires:
1. the version is a `candidate` that passed its gate (a rejected one can never be promoted, not even
   with `force`);
2. a comparison made **against the model that is in production right now** (a comparison against
   an older champion is stale), and `delta >= STUDIO_PROMOTION_MIN_IMPROVEMENT` (default 0: not
   worse).
3. the model file still matches its recorded SHA-256.

If 2 is not met the answer is 409 with `code` `comparison_required` or `challenger_not_better` and
`forceable: true`. An admin can override with `{"force": true, "reason": "..."}`; the reason is
required and the override is recorded in the history. The previous production version is archived.

**Rollback** (`POST /models/{name}/rollback`, admins only) puts back the version that the current
one replaced (or `to_version`, which must be an archived one). The version it removes becomes
archived, so a second rollback goes forward again. The history table records every register,
promote and rollback with who, why and whether it was forced.

## Datasets grow by versions
`POST /datasets/{id}/append` (a CSV, optional `key_column`) never edits a dataset. It checks that
the file has the **same columns and types** (integers and floats mix and become float; an empty
column fits any type; anything else is a 422 listing every difference), drops rows that already
exist (every value equal, nulls included; or, with `key_column`, the key already exists: the stored
row wins), and stores the rest as a **new dataset** whose `parent_id` is the old one and whose
`version` is one higher. The response reports rows in the file, added, exact duplicates, key
conflicts and the overlap percentage. A file with nothing new is a 409 and creates nothing. The
quality report is queued for the new dataset like any upload. `GET /datasets/{id}/lineage` lists
the chain.

## Retraining
`GET /models/{name}/retrain-check` compares the dataset the current version was trained on with
the newest one that grew from it (or `dataset_id`). Any one trigger recommends a retrain:
* **new rows**: the data grew by at least `STUDIO_RETRAIN_NEW_ROWS_PCT` (20%);
* **new time coverage**: the task's time column now reaches `STUDIO_RETRAIN_NEW_TIME_PCT` (20%) of
  the old time span further than before;
* **drift**: not monitored until Phase 5E, reported as such and never fires on its own.

`POST /models/{name}/retrain` queues a **full** retrain (no incremental training) with the stored
task spec on the new dataset, as a new version of the same name. It refuses with 409
`retrain_not_needed` when no trigger fired (unless `force`), and with 409 `report_pending` until the
new dataset has a quality report (so leaking columns are excluded the same way as before). The
new version is a candidate scored against the champion; promoting it is a separate, admin step.

## Known limits
* **The champion comparison favours the champion slightly.** The test rows are drawn from the whole
  new dataset, so some were part of the champion's own training data. A challenger that wins here
  has won against a flattering score; one that narrowly loses may be genuinely as good. That is why
  an admin can override a narrow loss, and why the stored comparison shows both scores.
* Forecast models are never compared (their test set is the last periods of the *new* history and
  the champion has not seen them in the same way); promoting one over another needs `force` and a
  reason. The same goes for any version trained without a champion present.
* Promoting a version does not re-compare the other candidates against it; their comparisons
  become stale and they need an override or a retrain.
* "New rows" is simply the new dataset's row count minus the old one's. A dataset that was
  edited or re-uploaded rather than appended can therefore look unchanged even if its content
  differs.
* There is no automatic retrain or auto-promotion. Drift-triggered recommendations arrive with the
  monitor in 5E; promotion stays a person's decision.
* Dataset versions form a tree (appending to an old version makes a sibling, not a rewrite). The
  retrain check follows the newest descendant of the current version's dataset.

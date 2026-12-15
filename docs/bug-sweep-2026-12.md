# Bug sweep, December 2026 (Phase 6A)

Three read-only code reviews (API/auth/storage, worker/ML, LLM/intent/UI) found the items
below. Each was checked against the code. Every fix has a test that fails without it.

## Fixed
| Area | Bug | Fix |
|-|-|-|
| Intent | A confirmed definition was matched as a substring of all answers: "70 days" confirmed 7 | Whole-token match, only on the answer to the definition question |
| Versions | Name/id patterns used `^…$` with `match`, so a trailing newline passed | `fullmatch` |
| AutoML | With an entity column, every candidate without a search space (the baseline, and all candidates after 80% of the time budget) failed: `groups` went through `params=` | `cross_validate(groups=…)` |
| AutoML | The one-standard-error rule assumed 5 folds | Uses the real fold count |
| Forecast | Lag models trained on the label one period too far ahead (a straight line was forecast 10 high) | Train with `step=0`, matching how forecasts are made |
| Worker | A failed heartbeat left the child running; the sweeper then ran the job twice | Kill the child on any error in the supervise loop |
| API | `inf` / `Infinity` in a numeric feature crashed prediction with a 500 | Treated as missing, like any other unusable value |
| API | No request-size cap before the body was read: an anonymous client could fill the disk or memory | `BodyLimitMiddleware` (413 before authentication) |
| API | A missing stored file gave an opaque 500 | 409 `missing`, logged |
| Datasets | Two simultaneous appends forked the dataset lineage and silently dropped rows | Unique index (migration 0010); the second append gets 409 |
| Worker | NaN/Infinity written into `meta.json`, `card.json`, … (not valid JSON) | `dumps_json` writes null and refuses NaN |
| LLM | `reencrypt_all` could overwrite a key rotated in the meantime | Update only when the ciphertext is unchanged |
| LLM | Groq keys were not redacted from logs | Added `gsk_` pattern |

## Known, not fixed here
- **Streamlit UI** (markdown/link injection from column names, session state surviving a key
  change, a preset `STUDIO_API_KEY` offered to every visitor, no "start over" after confirming a
  goal): the UI is replaced in Phase 6D, so these are not patched. The new UI must not
  repeat them (plain-text rendering, state cleared on sign-out, no key in the page).
- **Provider out of credit (HTTP 402)** is treated as a bad key, so no fallback is tried.
- **A rejected operator platform key** tells the tenant to fix a key they cannot see.
- **`max_queued_jobs`** can be exceeded by simultaneous requests (check then insert, no lock).
- **Prediction log** stores long string values as sent (bounded now by the body cap).
- **Forecast series** that end on different dates are not aligned; grouped holdout takes the
  first (largest-entity) fold; `explain._owner` can credit one-hot columns to the wrong column
  when names overlap; binary metrics `KeyError` when the test split has one class.
- **Redaction** does not cover bare-hex provider keys or the `__cause__` chain.
- **`ObjectStore.put(overwrite=True)`** is not atomic with the registry (no caller uses it).

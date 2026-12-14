# ADR 0010: Natural-language intent engine (Phase 5H)

A person types what they want ("which customers will stop buying in the next 30 days"). The
platform turns that into a `TaskSpec` (ADR 0006), the same contract the guided form fills in.
**The LLM proposes. The backend validates. The person confirms. AutoML chooses the model.** The
LLM never picks an algorithm, never sees a row, and never decides whether a model is good enough
to use (the promotion gate does, ADR 0007). Without a configured provider everything else still
works: the guided form is the fallback, not a degraded mode.

## Shape
```
studio/intent/
  schema.py    IntentProposal (the LLM's output), Clarification, AnswerIn
  prompts.py   system prompt + conversation builder, PROMPT_VERSION stored with every intent
  engine.py    evaluate(): proposal -> TaskSpec -> validator -> questions / unsupported / card
  repo.py      prediction_intents, every change a compare-and-set
worker/tasks.py  interpret_intent: one model round, run as a normal job
api/main.py      /datasets/{id}/intents, /intents/{id}[/answers|/confirm|/cancel|/retry],
                 /models/train {intent_id}
ui/intent_view.py  "Describe your goal" page
```
`engine` imports only `LLMService` and the schemas, never an adapter, a URL or a key.

## The conversation
`POST /datasets/{id}/intents` stores the request (status `interpreting`, round 1) and queues
`interpret_intent`. The job builds a `schema_summary` (column names, kinds, null %, cardinality,
numeric min/max/mean, date ranges, quality flags; no rows, no top values), asks the tenant's
provider for an `IntentProposal`, and `evaluate` decides:

| outcome | when | what the person sees |
|---|---|---|
| `unsupported` | the model says the data cannot support it; the dataset failed its quality report; history is shorter than 3 horizons; entity cardinality is too low; 5 rounds used up | the reason in plain words, and the guided form |
| `needs_clarification` | the validator found a fixable problem; a label recipe's definition is unconfirmed; the model asked something | at most 3 questions, validator first, then the definition, then the model's |
| `proposed` | a spec that passes `validate_task_spec` and nothing is open | the interpretation card |

Answers (`POST /intents/{id}/answers`) start another round, at most 5 model calls per intent. A
proposal can also be sent back ("not quite: make it 90 days") through the same endpoint without a
question id. `confirm` validates again against the data as it is then, and stores the validator's
`TaskSpec` (`source: "intent"`), never the model's text. `POST /models/train {intent_id}` trains
only a confirmed intent (409 otherwise) and the experiment records `intent_id` and the spec.

## Decisions
- **Backend, not model, is the authority.** A proposal is evidence. An invented column, an unknown
  recipe, a column of the wrong kind or a missing time column is turned into a question; it is
  never repaired, guessed or silently dropped. The one normalisation is that a horizon on a
  non-forecast is not carried into the spec, and recipe parameters are put in canonical form
  (`"30"` becomes `30`) so paraphrases of one request give one spec.
- **A label's definition is never assumed.** "Churn" is not a column, and "stopped buying for 30
  days" is a business decision. Any recipe that declares `definition_params` makes the engine ask
  the person to confirm them (question id `def:<recipe>`), once, even if the request already
  contained a number, with the model's guess offered first. The prompt tells the model not to ask
  this itself so the person is not asked twice.
- **Reproducibility is at the confirmed spec**, not at the model's output. The model is
  non-deterministic. What is frozen is `task_spec`, plus provider, model, prompt version and the
  whole conversation (`turns`).
- **Prompt injection.** Column names are other people's text. They travel only as JSON inside a
  delimited data block (with `<` escaped, so no name can close it), the prompt says they are data,
  and, more importantly, nothing the model returns can bypass the validator: a spec only ever
  names columns that exist, tasks that are supported, recipes that are registered. Text from the
  model is also escaped before the UI renders it, so it cannot become a link or a heading.
- **Flat output schema.** `IntentProposal` uses `""`/`0` for "not known" instead of null, so the
  JSON schema avoids `anyOf` and works in every provider's structured-output mode. The service
  still validates with Pydantic and re-asks once on a malformed reply (ADR 0008).
- **Only the schema leaves the platform.** `schema_summary` holds names and statistics. Category
  top values are excluded (they are row data). A tenant opt-in for them is not built: it needs a
  tenant settings model that nothing else uses yet, and the intent flow does not need them.
  A dataset that failed its quality report never reaches the provider at all.
- **Failures never corrupt anything.** A provider failure (key rejected, outage after retries and
  fallback, malformed twice) is recorded on the intent with a safe error code and the job fails
  permanently; the dataset and experiments are untouched and the person can press retry. A job
  that dies without recording anything is reconciled when the intent is next read. A round is
  applied only if the intent is still `interpreting` at that round, so a cancelled, retried or late
  job changes nothing. Removing or invalidating the credential gives `409 llm_not_configured` /
  `llm_credential_invalid` before anything is stored, and a confirmed intent still trains.
- **Roles.** Any member may use the engine (it is the product, not configuration). Credentials
  stay admin-only (ADR 0008). Intents are tenant-scoped; another tenant's id is a 404.
- **Intent jobs count toward a tenant's queue limit** (unlike quality reports), because they hold
  a worker for up to the provider's timeout.

## Known limits
- Real providers are only exercised by `scripts/llm_smoke.py`; everything else uses scripted
  responses. Reply quality varies by model: the validator catches wrong answers, not merely
  mediocre ones, and the card exists so a person catches those.
- Recipe grounding is by confirmation, not by parsing the request: the engine does not try to
  verify that "30 days" appears in the person's words.
- Unsupervised anomaly detection (suspicious transactions with no label column) is reported as
  unsupported; it is future work.
- An intent is tied to the dataset-level quality report; a target-specific report is not
  consulted at proposal time.

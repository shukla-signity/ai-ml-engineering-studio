"""The intent engine: a proposal from the LLM goes in, a decision comes out.

``evaluate`` is pure and never calls a model. It builds a ``TaskSpec`` from the proposal,
runs the same backend validator the guided form uses, and decides one of:

- ``unsupported``: the data (or the request) cannot support this; a reason in plain words.
- ``needs_clarification``: at most three questions, from the validator first, then the label
  definition the person must confirm, then whatever the model asked.
- ``proposed``: a valid spec and an interpretation card for the person to confirm.

An invented column, an unknown recipe or a wrong kind of column is never repaired: it becomes
a question. The LLM only ever proposes; nothing here chooses an algorithm or a model.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from studio.intent.prompts import PROMPT_VERSION, build_messages
from studio.intent.schema import (
    MAX_QUESTIONS,
    Clarification,
    IntentProposal,
)
from studio.llm.service import LLMResult, LLMService
from studio.ml.recipes import RECIPES
from studio.ml.taskspec import (
    RecipeRef,
    SpecIssue,
    TaskSpec,
    column_kinds,
    validate_task_spec,
)
from studio.quality.summary import schema_summary

MAX_ROUNDS = 5  # model calls per intent; after the last one an unresolved intent is unsupported
OPTION_LIMIT = 12

# Problems no answer can fix: the data, not the wording, is the obstacle.
_BLOCKING = ("quality_fail:",)

TASK_LABELS = {
    "binary": "a yes/no outcome",
    "multiclass": "one of several categories",
    "regression": "a number",
    "forecast": "a value over time",
}
_UNITS = {"D": "day", "W": "week", "M": "month"}
_ROLE_LABELS = {
    "target": "the column to predict",
    "time_column": "the date column",
    "entity_column": "the customer (or item) column",
    "series_id": "the column that separates one series from another",
    "amount_column": "the money column",
    "recipe": "the column the definition needs",
}
_ROLE_KINDS: dict[str, set[str]] = {
    "time_column": {"datetime"},
    "amount_column": {"numeric"},
    "series_id": {"categorical", "boolean", "numeric"},
}

_DEFINITION_TEXT = {
    "inactivity_churn": "What counts as a customer who has stopped buying? For example, no "
    "purchase for how many days?",
    "future_purchase_of": "Which product do you mean, and within how many days should a "
    "purchase count?",
}


@dataclass
class Interpretation:
    status: str  # "unsupported" | "needs_clarification" | "proposed"
    spec: TaskSpec | None = None
    issues: list[SpecIssue] = field(default_factory=list)
    questions: list[Clarification] = field(default_factory=list)
    reason: str | None = None
    card: dict[str, Any] | None = None


# ---- proposal -> TaskSpec ----------------------------------------------------------------


def build_spec(p: IntentProposal) -> tuple[TaskSpec | None, list[SpecIssue]]:
    """Make a TaskSpec from a proposal, or say why that is not possible yet. Column names are
    copied exactly as proposed: whether they exist is the validator's job."""
    issues: list[SpecIssue] = []

    def bad(field_: str, code: str, msg: str) -> None:
        issues.append(SpecIssue(field=field_, code=code, message=msg))

    if not p.task_type:
        bad("task", "no_task", "I could not tell what kind of prediction you want")
        return None, issues
    if bool(p.target_column) == bool(p.label_recipe):
        bad(
            "target",
            "target_or_recipe",
            "I need to know either which existing column holds the outcome, or what counts "
            "as the outcome",
        )
        return None, issues

    fields: dict[str, Any] = {
        "task": p.task_type,
        "target": p.target_column or None,
        "time_column": p.time_column or None,
        "entity_column": p.entity_column or None,
        "series_id": p.series_id or None,
        "amount_column": p.amount_column or None,
        "horizon": p.horizon or None,
        "freq": p.freq or None,
        "objective": p.objective_summary or None,
        "source": "intent",
    }
    if p.task_type != "forecast":
        fields["horizon"] = fields["freq"] = None  # only forecasts have one; never silently kept

    ref = None
    if p.label_recipe:
        ref = RecipeRef(id=p.label_recipe, params=dict(p.label_recipe_params))
        recipe = RECIPES.get(ref.id)
        parsed = None
        if recipe is not None:
            try:
                parsed = recipe.parse(ref.params)
            except ValueError:
                pass  # the validator reports it, with the same message
        if parsed is not None:
            ref = RecipeRef(id=ref.id, params=parsed.model_dump())  # one canonical form
            for key in ("entity_column", "time_column", "freq", "horizon"):
                want = getattr(parsed, key, None)
                if want is None:
                    continue
                have = fields.get(key)
                if have and have != want:
                    bad(key, "recipe_conflict", f"you gave '{have}' for {key}, but the "
                        f"definition uses '{want}'")  # fmt: skip
                fields[key] = want
    if issues:
        return None, issues
    try:
        return TaskSpec(**fields, label_recipe=ref), []
    except ValidationError as exc:
        for err in exc.errors():
            msg = str(err["msg"]).removeprefix("Value error, ")
            bad(".".join(str(x) for x in err["loc"]) or "task", "incomplete", msg)
        return None, issues


# ---- issues -> questions -----------------------------------------------------------------


def _options(role: str, spec_task: str | None, kinds: dict[str, str]) -> list[str]:
    allowed = _ROLE_KINDS.get(role)
    if role == "target":
        allowed = {"numeric"} if spec_task in ("regression", "forecast") else None
    names = [n for n, k in kinds.items() if allowed is None or k in allowed]
    return names if 0 < len(names) <= OPTION_LIMIT else []


def question_for(issue: SpecIssue, task: str | None, kinds: dict[str, str]) -> Clarification:
    """One validator issue, as a question a business person can answer."""
    role = issue.field
    code = issue.code
    msg = issue.message[:1].upper() + issue.message[1:]
    if code in ("missing_column", "wrong_kind", "excluded"):
        what = _ROLE_LABELS.get(role, "the column")
        text = f"{msg}. Which of your columns is {what}?"
        options = _options(role, task, kinds)
    elif code == "classes":
        text = f"{msg}. Which column holds the outcome you want to predict?"
        options = _options("target", task, kinds)
    elif code in ("unknown_recipe", "bad_recipe_params", "recipe_task", "target_or_recipe"):
        text = f"{msg}. In a sentence, what should count as the outcome?"
        options = []
    elif code in ("no_task", "incomplete"):
        text = (
            f"{msg}. What do you want to predict, and for forecasts how far ahead "
            "(for example the next 3 months)?"
        )
        options = []
    else:
        text = f"{msg}. Could you tell me more about what you want?"
        options = []
    return Clarification(
        id=f"v:{code}:{role}"[:40], text=text, options=options, source="validator", field=role
    )


def _answer_to(turns: list[dict[str, Any]], question_id: str) -> str:
    """What the person said in answer to one question (all rounds), lower-cased."""
    return " ".join(
        a["answer"].lower()
        for t in turns
        if t["type"] == "answers"
        for a in t["answers"]
        if a.get("question_id") == question_id
    )


def _said(value: Any, text: str) -> bool:
    """True when ``value`` appears in ``text`` as a whole token, so 7 is not found in 70."""
    pattern = rf"(?<![\w.]){re.escape(str(value).lower())}(?!\w|\.\d)"
    return re.search(pattern, text) is not None


def _definition_question(spec: TaskSpec, turns: list[dict[str, Any]]) -> Clarification | None:
    """The person must confirm what a label recipe means before it is used."""
    ref = spec.label_recipe
    if ref is None or ref.id not in RECIPES or not RECIPES[ref.id].definition_params:
        return None
    qid = f"def:{ref.id}"
    recipe = RECIPES[ref.id]
    guess = {k: ref.params.get(k) for k in recipe.definition_params}
    # Confirmed means: the person answered, and every defining value now proposed is one they
    # actually said. If the model drifts from the answer, the person is asked again.
    said = _answer_to(turns, qid)
    if qid in answered_ids(turns) and all(_said(v, said) for v in guess.values()):
        return None
    options = []
    if ref.id == "inactivity_churn":
        proposed = guess["window_days"]
        days = sorted({proposed, 30, 60, 90} - {None}, key=lambda d: (d != proposed, d))
        options = [f"No purchase for {d} days" for d in days]
    else:
        options = ["; ".join(f"{k}: {v}" for k, v in guess.items())]
    text = _DEFINITION_TEXT.get(
        ref.id,
        f"To define “{recipe.describe}” I need you to confirm: "
        + ", ".join(recipe.definition_params)
        + ".",
    )
    return Clarification(id=qid, text=text, options=options, source="validator", field="definition")


def answered_ids(turns: list[dict[str, Any]]) -> set[str]:
    return {
        a["question_id"]
        for t in turns
        if t["type"] == "answers"
        for a in t["answers"]
        if a.get("question_id")
    }


# ---- the decision ------------------------------------------------------------------------


def quality_blockers(report: dict[str, Any] | None) -> str | None:
    """A plain-language reason when the dataset itself failed its quality report."""
    if not report or not report["summary"]["fails"]:
        return None
    failed = {c["id"]: c for c in report["checks"] if c["status"] == "fail"}
    why = " ".join(f"{c['title']}: {c['message']}" for c in failed.values())
    return (
        "This dataset did not pass the data quality report, so no model could be trusted. "
        + why
        + " Fix the data and upload it again."
    )[:900]


def _card(
    spec: TaskSpec,
    proposal: IntentProposal,
    report: dict[str, Any] | None,
) -> dict[str, Any]:
    """What the person is asked to confirm. Every line is built from the validated spec; only
    ``summary`` and ``assumptions`` are the model's own words, and they are labelled so."""
    rows: list[dict[str, str]] = []
    ref = spec.label_recipe
    if ref:
        recipe = RECIPES[ref.id]
        rows.append({"label": "What will be predicted", "value": recipe.describe})
        for k, v in ref.params.items():
            rows.append({"label": f"Definition: {k}", "value": str(v)})
    else:
        rows.append({"label": "What will be predicted", "value": f"“{spec.target}”"})
    rows.append({"label": "The answer is", "value": TASK_LABELS[spec.task]})
    for label, col in (
        ("For each", spec.entity_column),
        ("Dates are in", spec.time_column),
        ("Separate forecast for each", spec.series_id),
        ("Money column", spec.amount_column),
    ):
        if col:
            rows.append({"label": label, "value": f"“{col}”"})
    if spec.task == "forecast":
        unit = _UNITS[spec.freq]
        plural = "s" if spec.horizon != 1 else ""
        rows.append({"label": "How far ahead", "value": f"{spec.horizon} {unit}{plural}"})
    notes = []
    for c in (report or {}).get("checks", []):
        if c["status"] == "warn":
            notes.append({"title": c["title"], "message": c["message"]})
    return {
        "summary": proposal.objective_summary,  # the model's words
        "rows": rows,
        "assumptions": proposal.assumptions,  # the model's words
        "data_notes": notes[:6],
        "shared_with_ai": "Only column names and summary statistics were sent to the AI "
        "provider. No rows.",
    }


def final_spec(
    proposal: IntentProposal, profile: dict[str, Any], report: dict[str, Any] | None
) -> tuple[TaskSpec | None, list[SpecIssue]]:
    """Build and validate the spec of a stored proposal again, against the data as it is now.
    Used when the person confirms: the spec that gets frozen is never the model's output
    taken on trust, it is what the backend validator passes at that moment."""
    spec, issues = build_spec(proposal)
    if spec is not None:
        issues = validate_task_spec(spec, profile, report)
    return (spec if not issues else None), issues


def evaluate(
    proposal: IntentProposal,
    profile: dict[str, Any],
    report: dict[str, Any] | None,
    turns: list[dict[str, Any]],
    rounds: int,
) -> Interpretation:
    """Decide what the proposal means. ``turns`` are the stored turns so far (to know which
    label definitions the person has already confirmed); ``rounds`` is how many model calls
    this intent has used, including the one that produced ``proposal``."""
    if proposal.unsupported_reason:
        return Interpretation("unsupported", reason=proposal.unsupported_reason)
    blocked = quality_blockers(report)
    if blocked:
        return Interpretation("unsupported", reason=blocked)

    kinds = column_kinds(profile, report)
    spec, issues = build_spec(proposal)
    if spec is not None:
        issues = validate_task_spec(spec, profile, report)
    hard = [i for i in issues if i.code.startswith(_BLOCKING)]
    if hard:
        return Interpretation(
            "unsupported",
            spec=None,
            issues=issues,
            reason=" ".join(i.message[:1].upper() + i.message[1:] + "." for i in hard),
        )

    questions: list[Clarification] = [question_for(i, proposal.task_type, kinds) for i in issues]
    if spec is not None and not issues:
        definition = _definition_question(spec, turns)
        if definition:
            questions.append(definition)
    questions += [
        Clarification(id=f"l{rounds}.{n}", text=q.text, options=q.options, source="llm", field=None)
        for n, q in enumerate(proposal.questions, start=1)
        if q.text
    ]
    unique: dict[str, Clarification] = {}
    for q in questions:
        unique.setdefault(q.text, q)
    questions = list(unique.values())[:MAX_QUESTIONS]

    if questions:
        if rounds >= MAX_ROUNDS:
            return Interpretation(
                "unsupported",
                issues=issues,
                reason=f"I still could not pin this down after {MAX_ROUNDS} rounds. Please use "
                "the guided form to choose the column and the kind of prediction yourself.",
            )
        return Interpretation("needs_clarification", issues=issues, questions=questions)
    assert spec is not None  # no issues and no questions means the spec built and validated
    return Interpretation("proposed", spec=spec, card=_card(spec, proposal, report))


# ---- calling the model ---------------------------------------------------------------------


def interpret(
    service: LLMService,
    tenant_id: str,
    *,
    profile: dict[str, Any],
    report: dict[str, Any] | None,
    turns: list[dict[str, Any]],
    rounds: int,
) -> tuple[Interpretation, IntentProposal, LLMResult]:
    """One round: send the conversation, get a proposal, decide. Raises the LLM errors
    unchanged; the caller records them on the intent."""
    summary = schema_summary(profile, report)
    result = service.run(tenant_id, "intent", build_messages(summary, turns), IntentProposal)
    proposal = result.value
    assert isinstance(proposal, IntentProposal)
    return evaluate(proposal, profile, report, turns, rounds), proposal, result


__all__ = [
    "MAX_ROUNDS",
    "PROMPT_VERSION",
    "Interpretation",
    "answered_ids",
    "build_spec",
    "evaluate",
    "final_spec",
    "interpret",
    "question_for",
    "quality_blockers",
]

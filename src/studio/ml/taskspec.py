"""TaskSpec: the one description of "what to predict" that training consumes.

Two producers will fill it in: the guided form (this phase) and the natural-language
intent engine (Phase 5H). Both go through ``validate_task_spec``, which checks the spec
against the dataset's profile and, when there is one, its quality report. It only ever
returns problems in plain language; it never repairs a spec silently.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from studio.ml.recipes import RECIPES

TaskType = Literal["binary", "multiclass", "regression", "forecast"]
Freq = Literal["D", "W", "M"]
MAX_CLASSES = 50
MIN_PERIODS_PER_HORIZON = 3  # history needed: at least this many horizons
MIN_ENTITIES = 2


class RecipeRef(BaseModel):
    id: str
    params: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    task: TaskType
    target: str | None = None  # an existing column, or...
    label_recipe: RecipeRef | None = None  # ...a registered recipe that derives the label
    time_column: str | None = None
    entity_column: str | None = None
    amount_column: str | None = None  # optional: money per row, for customer (RFM) features
    series_id: str | None = None  # forecasting: one series per value of this column
    horizon: int | None = Field(default=None, ge=1, le=366)
    freq: Freq | None = None
    objective: str | None = Field(default=None, max_length=500)
    source: Literal["form", "intent"] = "form"

    @model_validator(mode="after")
    def _shape(self):
        if (self.target is None) == (self.label_recipe is None):
            raise ValueError("give either a target column or a label recipe, not both or neither")
        if self.task == "forecast" and not (self.time_column and self.horizon and self.freq):
            raise ValueError("a forecast needs time_column, horizon and freq")
        return self


class SpecIssue(BaseModel):
    field: str
    code: str
    message: str


class TaskSpecError(ValueError):
    def __init__(self, issues: list[SpecIssue]):
        self.issues = issues
        super().__init__("; ".join(i.message for i in issues))


def _kind(col: dict[str, Any], rep: dict[str, Any] | None) -> str:
    if rep and rep.get("kind"):
        return rep["kind"]
    return {"integer": "numeric", "float": "numeric", "boolean": "boolean",
            "datetime": "datetime"}.get(col["dtype"], "categorical")  # fmt: skip


def column_kinds(profile: dict[str, Any], report: dict[str, Any] | None = None) -> dict[str, str]:
    """Every column's kind (numeric, categorical, boolean, datetime), the report's view first."""
    rep_cols = {c["name"]: c for c in (report or {}).get("columns", [])}
    return {c["name"]: _kind(c, rep_cols.get(c["name"])) for c in profile["columns"]}


def required_columns(spec: TaskSpec) -> dict[str, str]:
    """Every column the spec uses, mapped to its role."""
    roles: dict[str, str] = {}
    if spec.target:
        roles[spec.target] = "target"
    for role in ("time_column", "entity_column", "series_id", "amount_column"):
        if getattr(spec, role):
            roles[getattr(spec, role)] = role
    if spec.label_recipe and spec.label_recipe.id in RECIPES:
        try:
            for name in RECIPES[spec.label_recipe.id].columns(spec.label_recipe.params):
                roles.setdefault(name, "recipe")
        except ValueError:
            pass  # reported as a recipe issue below
    return roles


def validate_task_spec(
    spec: TaskSpec, profile: dict[str, Any], report: dict[str, Any] | None = None
) -> list[SpecIssue]:
    issues: list[SpecIssue] = []

    def bad(field: str, code: str, msg: str) -> None:
        issues.append(SpecIssue(field=field, code=code, message=msg))

    cols = {c["name"]: c for c in profile["columns"]}
    rep_cols = {c["name"]: c for c in (report or {}).get("columns", [])}
    kind = {n: _kind(c, rep_cols.get(n)) for n, c in cols.items()}

    recipe = None
    if spec.label_recipe:
        recipe = RECIPES.get(spec.label_recipe.id)
        if recipe is None:
            bad("label_recipe", "unknown_recipe", f"unknown label recipe '{spec.label_recipe.id}'")
        else:
            try:
                recipe.parse(spec.label_recipe.params)
            except ValueError as exc:
                bad("label_recipe", "bad_recipe_params", str(exc))
            else:
                if recipe.task != spec.task:
                    bad(
                        "task", "recipe_task", f"recipe '{recipe.id}' produces a {recipe.task} task"
                    )

    for name, role in required_columns(spec).items():
        if name not in cols:
            bad(role, "missing_column", f"column '{name}' is not in this dataset")
    if issues and any(i.code == "missing_column" for i in issues):
        return issues  # the rest would only repeat the same problem

    def check_role(role: str, allowed: set[str], what: str) -> None:
        name = getattr(spec, role)
        if name and kind[name] not in allowed:
            bad(role, "wrong_kind", f"'{name}' is {kind[name]}; {what}")

    check_role("time_column", {"datetime"}, "the time column must hold dates")
    check_role("amount_column", {"numeric"}, "the amount column must hold numbers")
    check_role("series_id", {"categorical", "boolean", "numeric"}, "cannot identify series")
    names = [
        n
        for n in (spec.target, spec.time_column, spec.entity_column, spec.series_id,
                  spec.amount_column)
        if n
    ]  # fmt: skip
    if len(names) != len(set(names)):
        bad("columns", "role_clash", "target, time, entity and series columns must differ")

    if spec.target:
        t, tk = cols[spec.target], kind[spec.target]
        if spec.task in ("regression", "forecast") and tk != "numeric":
            bad("target", "wrong_kind", f"'{spec.target}' is {tk}; {spec.task} needs a number")
        if spec.task == "binary" and t["n_unique"] != 2:
            bad("target", "classes", f"binary needs exactly 2 values; '{spec.target}' has "
                f"{t['n_unique']}")  # fmt: skip
        if spec.task == "multiclass" and not 3 <= t["n_unique"] <= MAX_CLASSES:
            bad("target", "classes", f"multiclass needs 3 to {MAX_CLASSES} values; "
                f"'{spec.target}' has {t['n_unique']}")  # fmt: skip
        if (
            tk == "numeric"
            and spec.task in ("binary", "multiclass")
            and t["n_unique"] > MAX_CLASSES
        ):
            bad("target", "wrong_kind", f"'{spec.target}' looks continuous; use regression")
        if report and spec.target in (report.get("excluded_columns") or {}):
            bad("target", "excluded", f"'{spec.target}' was flagged unusable in the quality report")

    if spec.entity_column and cols[spec.entity_column]["n_unique"] < MIN_ENTITIES:
        bad("entity_column", "cardinality", f"'{spec.entity_column}' has fewer than "
            f"{MIN_ENTITIES} distinct values")  # fmt: skip
    if spec.task != "forecast" and (spec.horizon or spec.freq):
        bad("horizon", "not_forecast", "horizon and freq only apply to forecasts")

    if spec.task == "forecast" and spec.time_column:
        rng = rep_cols.get(spec.time_column, {}).get("date_range")
        if rng:
            days = (_day(rng["last"]) - _day(rng["first"])).days
            span = days / {"D": 1, "W": 7, "M": 30.4}[spec.freq]
            need = spec.horizon * MIN_PERIODS_PER_HORIZON
            if span < need:
                bad("horizon", "history", f"history covers about {span:.0f} {spec.freq} "
                    f"periods; a horizon of {spec.horizon} needs at least {need}")  # fmt: skip

    if report:
        for check_id in report["summary"]["fails"]:
            bad("quality", f"quality_fail:{check_id}", f"the quality report failed '{check_id}'")
    return issues


def _day(text: str):
    from datetime import datetime

    return datetime.fromisoformat(text)


def check_task_spec(spec: TaskSpec, profile: dict[str, Any], report: dict | None = None) -> None:
    issues = validate_task_spec(spec, profile, report)
    if issues:
        raise TaskSpecError(issues)

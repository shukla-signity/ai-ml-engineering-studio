"""The shapes the intent engine passes around.

``IntentProposal`` is what the LLM must return. It is deliberately flat, and "not known" is an
empty string or 0 rather than null, so the JSON schema is simple enough for every provider's
structured-output mode. Nothing in it is trusted: ``engine.evaluate`` turns it into a
``TaskSpec`` and the backend validator has the last word.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_QUESTIONS = 3
MAX_ASSUMPTIONS = 8


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())  # one line: no layout tricks in anything we display
    return text if len(text) <= limit else text[: limit - 1] + "…"


class LLMQuestion(BaseModel):
    """A question the model wants the person to answer, in business language."""

    model_config = ConfigDict(extra="ignore")
    text: str
    options: list[str] = Field(default_factory=list)

    @field_validator("text", mode="before")
    @classmethod
    def _text(cls, v: Any) -> str:
        return _clip(v, 300)

    @field_validator("options", mode="before")
    @classmethod
    def _options(cls, v: Any) -> list[str]:
        return [_clip(o, 80) for o in (v or [])[:6]] if isinstance(v, list) else []


class IntentProposal(BaseModel):
    """What the model understood. Use "" (or 0) for anything not known or not needed."""

    model_config = ConfigDict(extra="ignore")

    objective_summary: str = Field(
        default="", description="One sentence: what will be predicted, for whom, how far ahead."
    )
    unsupported_reason: str = Field(
        default="",
        description="Only if this request cannot be turned into a supported task with this "
        "dataset: say why, in plain words. Otherwise empty.",
    )
    task_type: Literal["", "binary", "multiclass", "regression", "forecast"] = ""
    target_column: str = Field(
        default="", description="An existing column to predict. Empty when a label_recipe is used."
    )
    label_recipe: str = Field(
        default="", description="A label recipe id from the list, when the label is not a column."
    )
    label_recipe_params: dict[str, Any] = Field(default_factory=dict)
    entity_column: str = Field(default="", description="Who or what each prediction is about.")
    time_column: str = ""
    series_id: str = Field(default="", description="Forecast one series per value of this column.")
    amount_column: str = Field(default="", description="Money per row, if the data has it.")
    horizon: int = Field(default=0, ge=0, le=366, description="Forecast steps ahead; 0 if none.")
    freq: Literal["", "D", "W", "M"] = ""
    assumptions: list[str] = Field(default_factory=list)
    questions: list[LLMQuestion] = Field(default_factory=list)

    @field_validator("objective_summary", "unsupported_reason", mode="before")
    @classmethod
    def _long_text(cls, v: Any) -> str:
        return _clip(v, 500) if v else ""

    @field_validator(
        "target_column", "label_recipe", "entity_column", "time_column", "series_id",
        "amount_column", mode="before",
    )  # fmt: skip
    @classmethod
    def _name(cls, v: Any) -> str:
        return str(v).strip() if v is not None else ""

    @field_validator("task_type", mode="before")
    @classmethod
    def _task(cls, v: Any) -> str:
        return str(v).strip().lower() if v is not None else ""

    @field_validator("freq", mode="before")
    @classmethod
    def _freq(cls, v: Any) -> str:
        return str(v).strip().upper() if v is not None else ""

    @field_validator("horizon", mode="before")
    @classmethod
    def _horizon(cls, v: Any) -> Any:
        return 0 if v is None else v

    @field_validator("label_recipe_params", mode="before")
    @classmethod
    def _params(cls, v: Any) -> Any:
        return {} if v is None else v

    @field_validator("assumptions", mode="before")
    @classmethod
    def _assumptions(cls, v: Any) -> list[str]:
        items = v if isinstance(v, list) else []
        return [_clip(a, 300) for a in items[:MAX_ASSUMPTIONS]]

    @field_validator("questions", mode="before")
    @classmethod
    def _questions(cls, v: Any) -> Any:
        items = v if isinstance(v, list) else []
        # the model may send a bare string for a question
        return [{"text": q} if isinstance(q, str) else q for q in items[:MAX_QUESTIONS]]


class Clarification(BaseModel):
    """A question put to the person. ``id`` is stable so an answer can be matched to it."""

    id: str
    text: str
    options: list[str] = Field(default_factory=list)
    source: Literal["llm", "validator"]
    field: str | None = None  # the part of the task it settles, e.g. "target"


class AnswerIn(BaseModel):
    """One answer. ``question_id`` is omitted when the person is changing a proposal."""

    question_id: str | None = Field(default=None, max_length=40)
    answer: str = Field(min_length=1, max_length=500)

    @field_validator("answer", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

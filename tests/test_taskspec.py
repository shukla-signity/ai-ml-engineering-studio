import pytest
from pydantic import ValidationError

from studio.ml.taskspec import TaskSpec, TaskSpecError, check_task_spec, validate_task_spec

PROFILE = {
    "rows": 1000,
    "columns": [
        {"name": "churned", "dtype": "boolean", "n_unique": 2},
        {"name": "segment", "dtype": "string", "n_unique": 4},
        {"name": "revenue", "dtype": "float", "n_unique": 900},
        {"name": "day", "dtype": "string", "n_unique": 100},
        {"name": "cust", "dtype": "string", "n_unique": 200},
    ],
}
REPORT = {
    "summary": {"fails": [], "warnings": []},
    "excluded_columns": {"cust": {"reason": "identifier"}},
    "columns": [{"name": "day", "kind": "datetime",
                 "date_range": {"first": "2024-01-01T00:00:00", "last": "2024-03-01T00:00:00"}}],
}  # fmt: skip


def codes(spec, report=None):
    return {i.code for i in validate_task_spec(spec, PROFILE, report)}


def test_valid_specs_pass():
    assert not codes(TaskSpec(task="binary", target="churned"))
    assert not codes(TaskSpec(task="regression", target="revenue"))
    assert not codes(TaskSpec(task="multiclass", target="segment"))  # 4 classes
    f = TaskSpec(task="forecast", target="revenue", time_column="day", horizon=7, freq="D")
    assert not codes(f, REPORT)


def test_shape_errors_are_rejected_at_construction():
    with pytest.raises(ValidationError):
        TaskSpec(task="binary")  # no target, no recipe
    with pytest.raises(ValidationError):
        TaskSpec(task="forecast", target="revenue")  # no time/horizon/freq
    with pytest.raises(ValidationError):
        TaskSpec(task="binary", target="x", label_recipe={"id": "inactivity_churn"})


def test_each_problem_is_reported():
    assert "missing_column" in codes(TaskSpec(task="binary", target="nope"))
    assert "wrong_kind" in codes(TaskSpec(task="regression", target="segment"))
    assert "classes" in codes(TaskSpec(task="binary", target="segment"))
    assert "classes" in codes(TaskSpec(task="multiclass", target="churned"))
    assert "wrong_kind" in codes(TaskSpec(task="forecast", target="revenue", time_column="cust",
                                          horizon=1, freq="D"), REPORT)  # fmt: skip
    assert "role_clash" in codes(TaskSpec(task="binary", target="churned", entity_column="churned"))
    assert "excluded" in codes(TaskSpec(task="binary", target="cust"), REPORT)
    assert "unknown_recipe" in codes(TaskSpec(task="binary", label_recipe={"id": "magic"}))


def test_forecast_needs_enough_history():
    f = TaskSpec(task="forecast", target="revenue", time_column="day", horizon=30, freq="D")
    assert "history" in codes(f, REPORT)  # 60 days of history < 3 x 30


def test_quality_fails_are_respected():
    bad = {**REPORT, "summary": {"fails": ["row_count"], "warnings": []}}
    assert "quality_fail:row_count" in codes(TaskSpec(task="binary", target="churned"), bad)


def test_recipe_spec_checks_its_columns_and_params():
    ok = {"entity_column": "cust", "time_column": "day", "window_days": 30}
    spec = TaskSpec(task="binary", label_recipe={"id": "inactivity_churn", "params": ok},
                    entity_column="cust", time_column="day")  # fmt: skip
    assert not codes(spec, REPORT)
    bad = TaskSpec(task="binary", label_recipe={"id": "inactivity_churn",
                   "params": {**ok, "entity_column": "ghost"}})  # fmt: skip
    assert "missing_column" in codes(bad)
    wrong = TaskSpec(task="regression", label_recipe={"id": "inactivity_churn", "params": ok})
    assert "recipe_task" in codes(wrong)


def test_check_raises_with_all_issues():
    with pytest.raises(TaskSpecError) as e:
        check_task_spec(TaskSpec(task="regression", target="segment"), PROFILE)
    assert e.value.issues

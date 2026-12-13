"""The registry of candidate algorithms, with a cost estimate for each.

Which candidates run is decided by rules on the data's size, not by an LLM or a hunch:
a baseline and a linear model always run; trees join when the data is small enough for
them; LightGBM runs at any size; anything whose estimated cost exceeds the budget is
skipped and the reason is recorded.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42
DECISION_TREE_MAX_ROWS = 50_000  # beyond this a single tree is neither small nor readable
RANDOM_FOREST_MAX_ROWS = 200_000
COST_BUDGET = 1.5e9  # rows x features x per-algorithm factor

CLASSIFICATION = ("binary", "multiclass")


@dataclass(frozen=True)
class Candidate:
    id: str
    label: str
    kind: str  # baseline | linear | tree | boosting
    complexity: int  # 0 = simplest; ties inside one standard error go to the lower number
    cost_factor: float  # relative cost per (row x feature)
    make: Callable[[str], Any]  # task -> unfitted estimator
    space: Callable[[], dict[str, Any]]  # hyper-parameter distributions (pipeline step "model")
    needs_scaling: bool = False
    max_rows: int | None = None
    notes: str = field(default="")

    def cost(self, n_rows: int, n_features: int) -> float:
        return float(n_rows) * max(n_features, 1) * self.cost_factor


def _is_clf(task: str) -> bool:
    return task in CLASSIFICATION


CANDIDATES: list[Candidate] = [
    Candidate(
        "baseline",
        "Baseline (predicts the majority/prior or the median)",
        "baseline",
        0,
        0.01,
        lambda t: (
            DummyClassifier(strategy="prior") if _is_clf(t) else DummyRegressor(strategy="median")
        ),
        lambda: {},
        notes="The yardstick: a model that cannot beat it has learned nothing useful.",
    ),
    Candidate(
        "linear",
        "Logistic / Ridge regression",
        "linear",
        1,
        3,
        lambda t: (
            LogisticRegression(max_iter=2000, random_state=SEED)
            if _is_clf(t)
            else Ridge(random_state=SEED)
        ),
        lambda: {"C": loguniform(1e-3, 1e2)},
        needs_scaling=True,
        notes="Always included: simple, fast, and easy to explain.",
    ),
    Candidate(
        "decision_tree",
        "Decision tree",
        "tree",
        2,
        1,
        lambda t: (
            DecisionTreeClassifier(random_state=SEED)
            if _is_clf(t)
            else DecisionTreeRegressor(random_state=SEED)
        ),
        lambda: {"max_depth": randint(2, 12), "min_samples_leaf": randint(1, 40)},
        max_rows=DECISION_TREE_MAX_ROWS,
        notes="Small data only: readable as a set of rules.",
    ),
    Candidate(
        "random_forest",
        "Random forest",
        "tree",
        3,
        60,
        lambda t: (
            RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1)
            if _is_clf(t)
            else RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1)
        ),
        lambda: {
            "max_depth": [None, 6, 12, 20],
            "min_samples_leaf": randint(1, 20),
            "max_features": uniform(0.3, 0.7),
        },
        max_rows=RANDOM_FOREST_MAX_ROWS,
    ),
    Candidate(
        "lightgbm",
        "LightGBM (gradient boosted trees)",
        "boosting",
        4,
        15,
        lambda t: (
            LGBMClassifier(n_estimators=200, random_state=SEED, n_jobs=1, verbose=-1)
            if _is_clf(t)
            else LGBMRegressor(n_estimators=200, random_state=SEED, n_jobs=1, verbose=-1)
        ),
        lambda: {
            "learning_rate": loguniform(0.02, 0.3),
            "num_leaves": randint(4, 64),
            "min_child_samples": randint(5, 60),
            "subsample": uniform(0.6, 0.4),
            "subsample_freq": [1],
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_lambda": loguniform(1e-3, 10),
        },
        notes="Runs at any size; the default for large data.",
    ),
]
BY_ID = {c.id: c for c in CANDIDATES}


def space_for(c: Candidate, task: str) -> dict[str, Any]:
    """Search space for the estimator step. Ridge's strength is ``alpha``, not ``C``."""
    space = c.space()
    if c.id == "linear" and not _is_clf(task):
        space = {"alpha": loguniform(1e-3, 1e3)}
    return {f"model__{k}": v for k, v in space.items()}


def select_candidates(
    task: str, n_rows: int, n_features: int, cost_budget: float = COST_BUDGET
) -> tuple[list[Candidate], list[dict[str, str]]]:
    """(candidates to run, [{id, reason}] for the ones skipped)."""
    run, skipped = [], []
    for c in CANDIDATES:
        if c.max_rows is not None and n_rows > c.max_rows:
            skipped.append({"id": c.id, "reason": f"data has {n_rows:,} rows; "
                            f"{c.label} is limited to {c.max_rows:,}"})  # fmt: skip
        elif c.cost(n_rows, n_features) > cost_budget and c.kind not in ("baseline", "linear"):
            skipped.append({"id": c.id, "reason": "estimated cost exceeds the compute budget "
                            f"({n_rows:,} rows x {n_features} features)"})  # fmt: skip
        else:
            run.append(c)
    return run, skipped

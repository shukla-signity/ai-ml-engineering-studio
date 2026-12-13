"""The dataset quality report.

``build_report`` inspects a dataset (and, once the user has picked a target and a task,
how suitable it is for that goal) and returns a JSON-safe dict:

* ``checks``: each one ``pass | warn | fail`` with the measured value, the threshold and a
  plain-language reason. There is no overall score. ``summary.suitable`` is simply "no
  check failed".
* ``excluded_columns``: columns the platform will not train on (constant, identifier-like,
  nearly empty, or leaking the target), with the reason. Phase 5B reads this.
* ``columns``: per-column facts (inferred kind, stats, flags).

What ``fail`` means: the data cannot give a trustworthy model as it is, and the platform
will not quietly repair it (too few rows, an unusable target, nothing left to learn from).
Problems the platform handles itself, such as a constant or leaking column, are ``warn``
plus an entry in ``excluded_columns``.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from studio.datasets import kind_of
from studio.quality import stats
from studio.quality.checks import (
    Check,
    Finding,
    Skipped,
    from_findings,
    grade,
    grade_low,
    worst,
)
from studio.quality.config import DEFAULT_THRESHOLDS, Thresholds
from studio.quality.inference import DateInfo, detect_dates, is_id_like, numeric_text
from studio.quality.leakage import POST_OUTCOME_NAME, feature_strengths

log = logging.getLogger("studio.quality")

REPORT_VERSION = 1
TASKS = ("classification", "regression")
DISPLAY_ORDER = [
    "row_count",
    "duplicate_rows",
    "target_missing",
    "target_values",
    "task_fit",
    "class_balance",
    "missing_values",
    "constant_columns",
    "identifier_columns",
    "type_issues",
    "outliers",
    "date_coverage",
    "segment_coverage",
    "distribution_shift",
    "leakage_risk",
    "usable_features",
]


@dataclass
class Col:
    """What we know about one column, computed once and shared by the checks."""

    name: str
    series: pl.Series
    storage: str  # integer | float | boolean | string | datetime | other
    nulls: int
    n_unique: int
    kind: str = "categorical"  # numeric | categorical | boolean | datetime
    stored_as_text: bool = False
    numtext: tuple[float, pl.Series] | None = None
    date: DateInfo | None = None
    id_reason: str | None = None

    @property
    def non_null(self) -> int:
        return self.series.len() - self.nulls

    @property
    def native_numeric(self) -> bool:
        return self.storage in ("integer", "float")

    def numeric(self) -> pl.Series | None:
        """The values as numbers, if the column is numeric (stored as text or not)."""
        if self.native_numeric:
            return self.series
        return self.numtext[1] if self.numtext else None

    def dates(self) -> pl.Series | None:
        """The values as timestamps (Datetime us), if the column holds dates."""
        if self.storage == "datetime":
            return self.series.cast(pl.Datetime("us"))
        return self.date.parsed if self.date else None


@dataclass
class Ctx:
    df: pl.DataFrame
    t: Thresholds
    target: str | None
    task: str | None
    cols: dict[str, Col]
    excluded: dict[str, dict[str, str]] = field(default_factory=dict)
    strengths: dict[str, float] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.df.height

    def features(self) -> list[Col]:
        return [c for c in self.cols.values() if c.name != self.target]

    def usable(self) -> list[Col]:
        return [c for c in self.features() if c.name not in self.excluded]

    def exclude(self, col: str, reason: str, detail: str) -> None:
        self.excluded.setdefault(col, {"reason": reason, "detail": detail})


# ---- helpers ---------------------------------------------------------------


def _pct(part: float, whole: float) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def jsonable(x: Any) -> Any:
    """Plain JSON types only: numpy scalars become Python numbers, NaN/inf become null
    (Postgres JSONB rejects them), dates become ISO text."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple | set):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if hasattr(x, "isoformat"):  # datetime, date
        return x.isoformat()
    return x


def _analyse_columns(df: pl.DataFrame, t: Thresholds) -> dict[str, Col]:
    cols: dict[str, Col] = {}
    for name in df.columns:
        s = df[name]
        col = Col(
            name=name,
            series=s,
            storage=kind_of(s.dtype),
            nulls=s.null_count(),
            n_unique=s.drop_nulls().n_unique(),
        )
        if col.storage in ("integer", "float"):
            col.kind = "numeric"
        elif col.storage == "boolean":
            col.kind = "boolean"
        elif col.storage == "datetime":
            col.kind = "datetime"
        elif col.storage == "string" and col.non_null:
            col.date = detect_dates(s, t)
            if col.date is not None:
                col.kind, col.stored_as_text = "datetime", True
            else:
                col.numtext = numeric_text(s, t)
                if col.numtext is not None:
                    col.kind, col.stored_as_text = "numeric", True
        if col.kind in ("categorical", "numeric") and not col.numtext:
            col.id_reason = is_id_like(s, name, t)
        cols[name] = col
    return cols


def _stratified_sample(
    df: pl.DataFrame, target: str, task: str, limit: int, seed: int
) -> tuple[pl.DataFrame, bool]:
    """At most ~limit rows. Classification keeps every class represented: each gets its
    proportional share but never fewer than min(its size, 50) rows."""
    if df.height <= limit:
        return df, False
    if task == "classification":
        groups = df.partition_by(target, maintain_order=True)
        if len(groups) <= 1000:
            share = limit / df.height
            parts = []
            for g in groups:
                keep = min(g.height, max(round(g.height * share), 50))
                parts.append(g if keep >= g.height else g.sample(n=keep, seed=seed))
            return pl.concat(parts), True
    return df.sample(n=limit, seed=seed), True


# ---- checks ----------------------------------------------------------------


def check_row_count(c: Ctx) -> Check:
    usable = c.n - (c.cols[c.target].nulls if c.target else 0)
    t = c.t
    status = grade_low(usable, t.min_rows_warn, t.min_rows_fail)
    what = "rows with a target value" if c.target else "rows"
    msgs = {
        "pass": f"{usable:,} {what}: enough to learn from.",
        "warn": f"Only {usable:,} {what}. Models trained on so little data are unreliable; "
        f"{t.min_rows_warn:,}+ is a safer minimum.",
        "fail": f"Only {usable:,} {what}; at least {t.min_rows_fail} are needed to train and test.",
    }
    return Check(
        "row_count",
        "Enough rows",
        status,
        msgs[status],
        usable,
        {"warn_below": t.min_rows_warn, "fail_below": t.min_rows_fail},
    )


def check_duplicates(c: Ctx) -> Check:
    dup = c.n - c.df.unique().height
    pct = _pct(dup, c.n)
    t = c.t
    status = grade(pct, t.duplicate_warn_pct, t.duplicate_fail_pct)
    if dup == 0:
        msg = "No exact duplicate rows."
    elif status == "pass":
        msg = f"{_plural(dup, 'row')} ({pct}%) exactly repeat another row, which is negligible."
    else:
        msg = (
            f"{_plural(dup, 'row')} ({pct}%) exactly repeat another row. Copies can land in both "
            "the training and test data and make results look better than they are."
        )
    threshold = {"warn_pct": t.duplicate_warn_pct, "fail_pct": t.duplicate_fail_pct}
    return Check("duplicate_rows", "Duplicate rows", status, msg, pct, threshold)


def check_target_missing(c: Ctx) -> Check:
    col, t = c.cols[c.target], c.t
    pct = _pct(col.nulls, c.n)
    status = grade(pct, t.target_missing_warn_pct, t.target_missing_fail_pct)
    if col.nulls == c.n:
        status = "fail"
    if col.nulls == 0:
        msg = f"Every row has a value for '{c.target}'."
    elif status == "fail":
        msg = (
            f"{pct}% of rows have no value for '{c.target}' to learn from "
            f"({col.nulls:,} of {c.n:,})."
        )
    else:
        msg = f"{col.nulls:,} rows ({pct}%) have no value for '{c.target}' and will be skipped."
    return Check(
        "target_missing",
        "Target values present",
        status,
        msg,
        pct,
        {"warn_pct": t.target_missing_warn_pct, "fail_pct": t.target_missing_fail_pct},
    )


def check_target_values(c: Ctx) -> Check:
    col = c.cols[c.target]
    problems = []
    if c.task == "regression" and not col.native_numeric:
        if col.numtext is not None:
            problems.append(
                f"'{c.target}' holds numbers stored as text; remove the currency signs or "
                "separators so it can be used as a numeric target."
            )
        else:
            problems.append(
                f"regression needs a numeric target, but '{c.target}' holds {col.storage} "
                "values. Classification may be what you want."
            )
    if col.n_unique < 2:
        problems.append(
            f"'{c.target}' has {'a single value' if col.n_unique else 'no values'}, "
            "so there is nothing to learn."
        )
    if problems:
        return Check("target_values", "Target is usable", "fail", " ".join(problems), col.n_unique)
    return Check(
        "target_values",
        "Target is usable",
        "pass",
        f"'{c.target}' has {col.n_unique:,} distinct values and can be used for {c.task}.",
        col.n_unique,
    )


def _has_decimals(col: Col) -> bool:
    if col.storage != "float":
        return False
    values = col.series.drop_nulls()
    return bool((values != values.round(0)).any())


def check_task_fit(c: Ctx) -> Check:
    col, t = c.cols[c.target], c.t
    if col.n_unique < 2:
        raise Skipped("the target has fewer than two values")
    msg, status = f"The target looks consistent with {c.task}.", "pass"
    if c.task == "classification":
        if _has_decimals(col) and col.n_unique > t.continuous_target_unique:
            status = "warn"
            msg = (
                f"'{c.target}' has {col.n_unique:,} distinct decimal values, which looks like a "
                "quantity to estimate rather than classes. Regression may fit better."
            )
        elif col.n_unique > t.max_classes_warn:
            status = "warn"
            msg = (
                f"'{c.target}' has {col.n_unique:,} different values, so classification would "
                f"need to tell {col.n_unique:,} classes apart. Check that this is intended."
            )
    elif col.n_unique <= 5 or col.storage == "boolean":
        status = "warn"
        msg = (
            f"'{c.target}' takes only {col.n_unique} different values, which looks like "
            "categories. Classification may fit better."
        )
    return Check(
        "task_fit",
        "Target suits the task",
        status,
        msg,
        col.n_unique,
        {"max_classes": t.max_classes_warn} if c.task == "classification" else {"min_values": 6},
    )


def check_class_balance(c: Ctx) -> Check:
    if c.task != "classification":
        raise Skipped("only for classification")
    counts = stats.value_counts(c.cols[c.target].series)
    if len(counts) < 2:
        raise Skipped("the target has fewer than two classes")
    t = c.t
    biggest, smallest = counts[0], counts[-1]
    ratio = smallest[1] / biggest[1]
    status = grade_low(ratio, t.class_ratio_warn, t.class_ratio_fail)
    total = sum(n for _, n in counts)
    share = _pct(biggest[1], total)
    if status == "pass":
        msg = f"Classes are reasonably balanced (the largest is {share}% of rows)."
    else:
        msg = (
            f"The rarest class ('{smallest[0]}', {smallest[1]:,} rows) has "
            f"{ratio * 100:.1f}% as many rows as the most common ('{biggest[0]}', "
            f"{biggest[1]:,}). A model can look accurate by mostly guessing the common class."
        )
    top = [{"value": str(v)[:60], "count": n} for v, n in counts[:20]]
    return Check(
        "class_balance",
        "Class balance",
        status,
        msg,
        round(ratio, 4),
        {"warn_below": t.class_ratio_warn, "fail_below": t.class_ratio_fail},
        details={"classes": top},
    )


def check_missing(c: Ctx) -> Check:
    t, findings = c.t, []
    worst_pct = 0.0
    for col in c.features():
        pct = _pct(col.nulls, c.n)
        worst_pct = max(worst_pct, pct)
        if col.nulls == c.n:
            code, msg = "all_missing", "is empty. It will not be used."
        elif pct >= t.missing_exclude_pct:
            code, msg = "mostly_missing", f"is {pct}% missing. It will not be used."
        elif pct >= t.missing_warn_pct:
            code, msg = "high_missing", f"is {pct}% missing. Gaps are filled in automatically."
        else:
            continue
        if code != "high_missing":
            c.exclude(col.name, code, f"{pct}% of values are missing")
        findings.append(Finding("warn", f"'{col.name}' {msg}", col.name, code, pct))
    return from_findings(
        "missing_values",
        "Missing values",
        findings,
        ok_message=f"No column is more than {t.missing_warn_pct:g}% missing.",
        threshold={"warn_pct": t.missing_warn_pct, "exclude_pct": t.missing_exclude_pct},
        value=worst_pct,
    )


def check_constant(c: Ctx) -> Check:
    findings = []
    for col in c.features():
        if col.n_unique == 1 and col.nulls == 0:
            c.exclude(col.name, "constant", "every row has the same value")
            findings.append(
                Finding(
                    "warn",
                    f"'{col.name}' has the same value in every row, so it tells a model nothing. "
                    "It will not be used.",
                    col.name,
                    "constant",
                    1.0,
                )
            )
    return from_findings(
        "constant_columns",
        "Constant columns",
        findings,
        ok_message="No column is constant.",
        threshold={"max_distinct": 1},
        value=len(findings),
    )


def check_identifiers(c: Ctx) -> Check:
    findings = []
    for col in c.features():
        if col.id_reason and col.name not in c.excluded:
            c.exclude(col.name, "id_like", col.id_reason)
            findings.append(
                Finding(
                    "warn",
                    f"'{col.name}' looks like an identifier: {col.id_reason}. "
                    "It will not be used as a feature.",
                    col.name,
                    "id_like",
                    float(col.n_unique),
                )
            )
    return from_findings(
        "identifier_columns",
        "Identifier-like columns",
        findings,
        ok_message="No identifier-like columns found.",
        threshold={"unique_ratio": c.t.id_unique_ratio},
        value=len(findings),
    )


def check_types(c: Ctx) -> Check:
    t, findings = c.t, []
    for col in c.cols.values():
        if col.numtext is not None:
            share, parsed = col.numtext
            bad = col.non_null - (parsed.len() - parsed.null_count())
            msg = (
                f"'{col.name}' holds numbers stored as text (for example '1,234' or '$5')"
                + (f"; {_plural(bad, 'value')} are not numbers" if bad else "")
                + ". It will be read as a number."
            )
            findings.append(
                Finding("warn", msg, col.name, "numeric_as_text", round(100 * share, 2))
            )
        d = col.date
        if d is None:
            continue
        if d.mixed:
            seen = ", ".join(sorted(d.layouts))
            if d.order == "conflicting":
                why = "both day-first and month-first dates (for example 25/12/2020 and 12/25/2020)"
            else:
                why = f"several date layouts ({seen})"
            findings.append(Finding("warn", f"'{col.name}' mixes {why}.", col.name, "mixed_dates"))
        elif d.order == "ambiguous":
            findings.append(
                Finding(
                    "warn",
                    f"In '{col.name}' every date could be read day-first or month-first "
                    "(for example 03/04/2020). Day-first is assumed.",
                    col.name,
                    "ambiguous_dates",
                )
            )
        if d.invalid:
            findings.append(
                Finding(
                    "warn",
                    f"'{col.name}' has {_plural(d.invalid, 'value')} shaped like a date that is "
                    "not a real date (for example month 13).",
                    col.name,
                    "invalid_dates",
                    float(d.invalid),
                )
            )
    return from_findings(
        "type_issues",
        "Column types",
        findings,
        ok_message="Column types look consistent.",
        threshold={
            "numeric_text_share": t.numeric_text_share,
            "date_text_share": t.date_text_share,
        },
        value=len(findings),
    )


def check_outliers(c: Ctx) -> Check:
    t, findings = c.t, []
    worst_pct, tested = 0.0, 0
    for col in c.cols.values():
        if col.name in c.excluded or col.numtext is not None or not col.native_numeric:
            continue
        result = stats.outliers(col.series, t)
        if result is None:
            continue
        tested += 1
        worst_pct = max(worst_pct, result["pct"])
        if result["pct"] > t.outlier_warn_pct:
            lo, hi = result["lower"], result["upper"]
            findings.append(
                Finding(
                    "warn",
                    f"{result['pct']}% of '{col.name}' ({_plural(result['count'], 'value')}) lies "
                    f"far outside the usual range ({lo:.4g} to {hi:.4g}). Check for entry errors.",
                    col.name,
                    "outliers",
                    result["pct"],
                    result,
                )
            )
    if tested == 0:
        raise Skipped("no numeric column with spread to test")
    return from_findings(
        "outliers",
        "Outliers",
        findings,
        ok_message=f"No numeric column has more than {t.outlier_warn_pct:g}% extreme values.",
        threshold={"warn_pct": t.outlier_warn_pct, "iqr_k": t.iqr_k},
        value=worst_pct,
    )


_STEPS = [
    (3600, "sub-hourly"),
    (86_400, "hourly"),
    (1.5 * 86_400, "daily"),
    (8 * 86_400, "weekly"),
    (35 * 86_400, "monthly"),
    (100 * 86_400, "quarterly"),
]


def _granularity(step_seconds: float) -> str:
    for limit, name in _STEPS:
        if step_seconds < limit:
            return name
    return "yearly or coarser"


def _date_columns(c: Ctx) -> list[tuple[Col, pl.Series]]:
    found = []
    for col in c.cols.values():
        parsed = col.dates()
        if parsed is not None and parsed.null_count() < parsed.len():
            found.append((col, parsed))
    return found


def check_dates(c: Ctx) -> Check:
    found = _date_columns(c)
    if not found:
        raise Skipped("no date columns")
    t, findings, info = c.t, [], {}
    for col, parsed in found:
        valid = parsed.drop_nulls()
        lo, hi = valid.min(), valid.max()
        days = valid.dt.truncate("1d").unique().sort()
        entry: dict[str, Any] = {
            "first": lo,
            "last": hi,
            "span_days": (hi - lo).days,
            "rows_with_date": valid.len(),
            "distinct_days": days.len(),
        }
        if days.len() >= 3:
            step = valid.unique().sort().diff().drop_nulls().dt.total_seconds().median()
            entry["granularity"] = _granularity(float(step))
            gaps_days = days.diff().drop_nulls().dt.total_days()
            typical = max(float(gaps_days.median()), 1.0)
            holes = int((gaps_days > t.gap_factor * typical).sum())
            entry["gaps"] = holes
            if holes:
                longest = int(gaps_days.max())
                entry["longest_gap_days"] = longest
                findings.append(
                    Finding(
                        "warn",
                        f"'{col.name}' has {_plural(holes, 'gap')} much longer than its usual "
                        f"{typical:g}-day step (the longest is {longest} days). Missing stretches "
                        "of time can hide seasonality.",
                        col.name,
                        "date_gaps",
                        float(longest),
                        entry,
                    )
                )
        info[col.name] = entry
    check = from_findings(
        "date_coverage",
        "Date coverage",
        findings,
        ok_message="Dates span a continuous period without large holes.",
        threshold={"gap_factor": t.gap_factor},
        value=max((e.get("longest_gap_days", 0) for e in info.values()), default=0),
    )
    check.details["columns"] = info
    return check


def check_segments(c: Ctx) -> Check:
    t, findings, tested = c.t, [], 0
    for col in c.usable():
        if (
            col.kind not in ("categorical", "boolean")
            or not 2 <= col.n_unique <= t.segment_max_cardinality
        ):
            continue
        counts = stats.value_counts(col.series)
        tested += 1
        tiny = [(v, n) for v, n in counts if n < t.segment_min_rows]
        pct = _pct(sum(n for _, n in tiny), col.non_null)
        if pct >= t.segment_warn_pct:
            findings.append(
                Finding(
                    "warn",
                    f"{pct}% of rows have a '{col.name}' value that appears in fewer than "
                    f"{t.segment_min_rows} rows ({_plural(len(tiny), 'such value')}). Predictions "
                    "for those groups will be unreliable.",
                    col.name,
                    "thin_segments",
                    pct,
                    {"thin_values": len(tiny)},
                )
            )
    if tested == 0:
        raise Skipped("no low-cardinality category columns")
    return from_findings(
        "segment_coverage",
        "Group coverage",
        findings,
        ok_message="Every category has enough rows to learn from.",
        threshold={"min_rows": t.segment_min_rows, "warn_pct": t.segment_warn_pct},
        value=max((f.value or 0 for f in findings), default=0.0),
    )


def check_shift(c: Ctx) -> Check:
    t = c.t
    dates = _date_columns(c)
    if not dates:
        raise Skipped("no date column to define 'recent'")
    col, parsed = max(dates, key=lambda d: d[1].len() - d[1].null_count())
    valid = parsed.len() - parsed.null_count()
    recent_n = math.ceil(valid * t.psi_recent_share)
    if recent_n < t.psi_min_recent_rows:
        raise Skipped(f"fewer than {t.psi_min_recent_rows} rows in the recent period")
    # Row positions ordered by date (undated rows last, dropped by the slice).
    order = (
        parsed.to_frame("d")
        .with_row_index("i")
        .sort("d", nulls_last=True, maintain_order=True)["i"][:valid]
    )
    recent_idx = order[-recent_n:]
    date_names = {d[0].name for d in dates}
    findings, tested, worst_psi = [], 0, 0.0
    for other in c.cols.values():
        if other.name in date_names or (other.name in c.excluded) or other.id_reason:
            continue
        numeric = other.numeric()
        if numeric is None and not (
            other.kind in ("categorical", "boolean") and other.n_unique <= t.segment_max_cardinality
        ):
            continue
        series = numeric if numeric is not None else other.series
        value = stats.shift_psi(
            series.gather(order), series.gather(recent_idx), numeric is not None, t
        )
        if value is None:
            continue
        tested += 1
        worst_psi = max(worst_psi, value)
        if value >= t.psi_warn:
            findings.append(
                Finding(
                    "warn",
                    f"'{other.name}' in the most recent {t.psi_recent_share:.0%} of rows (by "
                    f"'{col.name}') is distributed differently from the whole dataset "
                    f"(PSI {value:.2f}). A model trained on all of it may not fit today's data.",
                    other.name,
                    "recent_shift",
                    round(value, 4),
                )
            )
    if tested == 0:
        raise Skipped("no column could be compared")
    return from_findings(
        "distribution_shift",
        "Recent data vs overall",
        findings,
        ok_message=f"The most recent period looks like the rest (largest PSI {worst_psi:.2f}).",
        threshold={"warn_psi": t.psi_warn, "recent_share": t.psi_recent_share},
        value=round(worst_psi, 4),
    )


def check_leakage(c: Ctx) -> Check:
    t = c.t
    tgt = c.cols[c.target]
    n_classes = tgt.n_unique
    if c.task == "classification" and not 2 <= n_classes <= t.leakage_max_classes:
        raise Skipped(f"{n_classes} target classes is outside the range this screen supports")
    if c.task == "regression" and tgt.numeric() is None:
        raise Skipped("the target is not numeric")

    kinds: dict[str, str] = {}
    work = {c.target: tgt.numeric() if c.task == "regression" else tgt.series}
    for col in c.usable():
        if col.kind == "datetime":
            continue
        numeric = col.numeric()
        if numeric is not None:
            kinds[col.name], work[col.name] = "numeric", numeric
        elif col.n_unique <= min(1000, max(col.non_null // 2, 1)):
            kinds[col.name], work[col.name] = "categorical", col.series
    if not kinds:
        raise Skipped("no feature columns to test")

    frame = pl.DataFrame(work).filter(pl.col(c.target).is_not_null())
    if frame.height < t.leakage_min_rows:
        raise Skipped(
            f"fewer than {t.leakage_min_rows} rows with a target; too few to test reliably"
        )
    sample, sampled = _stratified_sample(frame, c.target, c.task, t.leakage_rows, t.seed)
    c.notes["leakage_sample"] = {"rows": sample.height, "of": frame.height, "sampled": sampled}
    strengths = feature_strengths(sample, c.target, c.task, kinds, t)
    c.strengths = strengths
    c.notes["leakage_sample"].update(features_tested=len(strengths), features_total=len(kinds))

    findings = []
    for name, s in sorted(strengths.items(), key=lambda kv: -kv[1]):
        hint = bool(POST_OUTCOME_NAME.search(name))
        if s >= t.leakage_exclude:
            c.exclude(name, "leakage", f"predicts '{c.target}' almost perfectly on its own")
            msg = (
                f"'{name}' alone predicts '{c.target}' almost perfectly (score {s:.2f} out of 1). "
                "That usually means it is calculated from the target or only known afterwards. "
                "It will not be used."
            )
            code = "leakage_excluded"
        elif s >= t.leakage_warn:
            msg = (
                f"'{name}' alone predicts '{c.target}' suspiciously well (score {s:.2f} out of 1). "
                "If it is only known after the outcome, remove it; it is kept for now."
            )
            code = "leakage_suspect"
        elif hint and s >= t.leakage_name_hint_min:
            msg = (
                f"'{name}' predicts '{c.target}' quite well (score {s:.2f}) and its name suggests "
                "it is recorded after the outcome. Check that it is known at prediction time."
            )
            code = "leakage_name_hint"
        else:
            continue
        findings.append(Finding("warn", msg, name, code, round(s, 4)))
    return from_findings(
        "leakage_risk",
        "Target leakage",
        findings,
        ok_message="No single feature predicts the target suspiciously well.",
        threshold={
            "warn": t.leakage_warn,
            "exclude": t.leakage_exclude,
            "scale": "0 chance, 1 perfect",
        },
        value=round(max(strengths.values(), default=0.0), 4),
    )


def check_usable_features(c: Ctx) -> Check:
    usable = c.usable()
    total = len(c.features())
    if usable:
        return Check(
            "usable_features",
            "Features to learn from",
            "pass",
            f"{len(usable)} of {total} other columns can be used as features.",
            len(usable),
            {"fail_below": 1},
        )
    return Check(
        "usable_features",
        "Features to learn from",
        "fail",
        f"None of the {total} other columns can be used as a feature (see the excluded columns).",
        0,
        {"fail_below": 1},
    )


# ---- assembly --------------------------------------------------------------


def _column_report(c: Ctx, checks: list[Check]) -> list[dict[str, Any]]:
    flags: dict[str, set[str]] = {}
    date_info: dict[str, Any] = {}
    for chk in checks:
        for f in chk.findings:
            if f.column and f.code and f.status != "pass":
                flags.setdefault(f.column, set()).add(f.code)
        date_info.update(chk.details.get("columns", {}) if chk.id == "date_coverage" else {})
    out = []
    for col in c.cols.values():
        entry: dict[str, Any] = {
            "name": col.name,
            "storage": col.storage,
            "kind": col.kind,
            "stored_as_text": col.stored_as_text,
            "nulls": col.nulls,
            "null_pct": _pct(col.nulls, c.n),
            "n_unique": col.n_unique,
            "role": "target" if col.name == c.target else "feature",
            "flags": sorted(flags.get(col.name, ())),
        }
        numeric = col.numeric()
        if numeric is not None:
            entry["stats"] = stats.numeric_summary(numeric)
        if col.kind in ("categorical", "boolean") and col.non_null:
            entry["top_values"] = stats.top_values(col.series)
        if col.name in date_info:
            d = date_info[col.name]
            entry["date_range"] = {"first": d["first"], "last": d["last"]}
            entry["granularity"] = d.get("granularity")
        if col.name in c.excluded:
            entry["role"] = "excluded"
            entry["excluded_reason"] = c.excluded[col.name]["reason"]
        if col.name in c.strengths:
            entry["predictive_strength"] = round(c.strengths[col.name], 4)
        out.append(entry)
    return out


def _headline(fails: list[Check], warns: list[Check]) -> str:
    if fails:
        return "Not ready: " + "; ".join(f.message for f in fails[:3])
    if warns:
        return f"Usable, with {_plural(len(warns), 'thing')} worth a look."
    return "Looks good."


def build_report(
    df: pl.DataFrame,
    target: str | None = None,
    task: str | None = None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Quality report for ``df``. With ``target`` and ``task`` it also judges suitability
    for that goal; without them only the dataset itself is examined."""
    if (target is None) != (task is None):
        raise ValueError("give both target and task, or neither")
    if task is not None and task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    if target is not None and target not in df.columns:
        raise ValueError(f"target column '{target}' not found")
    if df.height == 0:
        raise ValueError("dataset has no rows")

    ctx = Ctx(df, thresholds, target, task, _analyse_columns(df, thresholds))
    # Order matters: exclusions found by earlier checks feed the later ones.
    plan: list[tuple[str, Callable[[Ctx], Check], bool]] = [
        ("row_count", check_row_count, False),
        ("duplicate_rows", check_duplicates, False),
        ("target_missing", check_target_missing, True),
        ("target_values", check_target_values, True),
        ("task_fit", check_task_fit, True),
        ("class_balance", check_class_balance, True),
        ("missing_values", check_missing, False),
        ("constant_columns", check_constant, False),
        ("identifier_columns", check_identifiers, False),
        ("type_issues", check_types, False),
        ("outliers", check_outliers, False),
        ("date_coverage", check_dates, False),
        ("segment_coverage", check_segments, False),
        ("distribution_shift", check_shift, False),
        ("leakage_risk", check_leakage, True),
        ("usable_features", check_usable_features, True),
    ]
    checks: dict[str, Check] = {}
    skipped: list[dict[str, str]] = []
    errors: list[str] = []
    for check_id, fn, needs_target in plan:
        if needs_target and target is None:
            skipped.append({"id": check_id, "reason": "needs a target and task"})
            continue
        try:
            checks[check_id] = fn(ctx)
        except Skipped as why:
            skipped.append({"id": check_id, "reason": str(why)})
        except Exception as exc:
            # One broken check must not take the whole report down, but it must not be
            # silent either: it is listed under "errors" and the report is marked incomplete.
            log.exception("quality check %s failed", check_id)
            errors.append(check_id)
            skipped.append({"id": check_id, "reason": f"internal error ({type(exc).__name__})"})

    ordered = [checks[i] for i in DISPLAY_ORDER if i in checks]
    fails = [k for k in ordered if k.status == "fail"]
    warns = [k for k in ordered if k.status == "warn"]
    report = {
        "version": REPORT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "target": target,
        "task": task,
        "rows": df.height,
        "columns_count": df.width,
        "scope": "dataset+target" if target else "dataset",
        "summary": {
            "suitable": not fails,
            "headline": _headline(fails, warns),
            "fails": [k.id for k in fails],
            "warnings": [k.id for k in warns],
            "passed": sum(k.status == "pass" for k in ordered),
            "incomplete": bool(errors),
        },
        "checks": [asdict(k) for k in ordered],
        "skipped": skipped,
        "errors": errors,
        "excluded_columns": ctx.excluded,
        "sampling": {
            "full_dataset_rows": df.height,
            "note": "Every check uses all rows except the leakage screen, which fits small "
            "models on at most "
            f"{thresholds.leakage_rows:,} rows.",
            **ctx.notes.get("leakage_sample", {}),
        },
        "thresholds": asdict(thresholds),
        "columns": _column_report(ctx, ordered),
    }
    worst_status = worst([k.status for k in ordered])
    report["summary"]["status"] = worst_status
    return jsonable(report)

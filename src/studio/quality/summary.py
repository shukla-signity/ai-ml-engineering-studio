"""The compact description of a dataset that is safe to hand to an LLM (Phase 5H).

It contains column names and statistics only: kinds, missing %, number of distinct
values, numeric min/max/mean, date ranges and quality flags. It never contains rows.
The most common values of a category column ARE row data, so they are left out unless the
caller explicitly opts in (a tenant setting in Phase 5G). Check messages are left out too,
because they can quote values; only check ids and flag codes are included.
"""

from typing import Any

_PROFILE_KIND = {
    "integer": "numeric",
    "float": "numeric",
    "boolean": "boolean",
    "datetime": "datetime",
    "string": "categorical",
}


def schema_summary(
    profile: dict[str, Any],
    report: dict[str, Any] | None = None,
    *,
    include_top_values: bool = False,
) -> dict[str, Any]:
    """``profile`` is the dataset's stored profile; ``report`` an optional quality report
    (richer: it knows numbers stored as text, dates, exclusions and flags)."""
    rep_cols = {c["name"]: c for c in (report or {}).get("columns", [])}
    columns = []
    for col in profile["columns"]:
        rep = rep_cols.get(col["name"], {})
        entry: dict[str, Any] = {
            "name": col["name"],
            "kind": rep.get("kind") or _PROFILE_KIND.get(col["dtype"], "categorical"),
            "null_pct": col["null_pct"],
            "n_unique": col["n_unique"],
        }
        if rep.get("stored_as_text"):
            entry["stored_as_text"] = True
        stats = rep.get("stats") or {}
        low = stats.get("min", col.get("min"))
        high = stats.get("max", col.get("max"))
        mean = stats.get("mean", col.get("mean"))
        if entry["kind"] == "numeric" and low is not None:
            entry.update(min=low, max=high, mean=mean)
        if rep.get("date_range"):
            entry["date_first"] = rep["date_range"]["first"]
            entry["date_last"] = rep["date_range"]["last"]
        if rep.get("flags"):
            entry["flags"] = rep["flags"]
        if rep.get("excluded_reason"):
            entry["excluded_reason"] = rep["excluded_reason"]
        if include_top_values and rep.get("top_values"):
            entry["top_values"] = rep["top_values"]
        columns.append(entry)

    out: dict[str, Any] = {"rows": profile["rows"], "columns": columns}
    if report:
        summary = report["summary"]
        out["quality"] = {
            "scope": report["scope"],
            "suitable": summary["suitable"],
            "failed_checks": summary["fails"],
            "warning_checks": summary["warnings"],
        }
    return out

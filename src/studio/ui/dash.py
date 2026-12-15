"""Small pieces the dashboard pages share. Everything here shows text that came from the
server or from user data, so it goes through ``plain`` first: nothing in it can turn into a
link, a heading or other formatting."""

import time
from collections.abc import Callable
from typing import Any

import streamlit as st

from studio.ui.intent_view import plain

__all__ = ["plain", "num", "pct", "STATUS_ICON", "is_admin", "pick_model", "wait_for_job"]

STATUS_ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
POLL_SECONDS = 1
POLL_LIMIT = 300


def num(v: Any, digits: int = 3) -> str:
    """A number for people; a dash when there is none."""
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
        return "—" if v is None else plain(v)
    if v != v:  # NaN
        return "—"
    if isinstance(v, int) or float(v).is_integer() and abs(v) >= 1000:
        return f"{int(v):,}"
    return f"{v:.{digits}g}" if abs(v) >= 1000 or 0 < abs(v) < 0.001 else f"{v:.{digits}f}"


def pct(v: Any) -> str:
    return "—" if not isinstance(v, (int, float)) or v != v else f"{v:.0%}"


def is_admin(me: dict[str, Any]) -> bool:
    return me.get("role") in ("owner", "admin")


def pick_model(call: Callable[..., Any], key: str, *, production_first: bool = True):
    """Choose a model name and one of its versions. Returns the version row (it carries
    ``model_id``, ``status``, ``metrics`` ...), or None when there is nothing to choose."""
    models = call("GET", "/models")["models"]
    if not models:
        st.info("No models yet. Train one from “Data to model” or “Describe your goal”.")
        return None
    by_name = {m["name"]: m for m in models}
    left, right = st.columns(2)
    name = left.selectbox(
        "Model",
        list(by_name),
        key=f"{key}_name",
        format_func=lambda n: f"{plain(n)}  ({plain(by_name[n]['target'])})",
    )
    rows = call("GET", f"/models/{name}/versions")["versions"]
    labels = {r["version"]: f"v{r['version']} · {r['status']}" for r in rows}
    order = [r["version"] for r in rows]
    start = 0
    if production_first:
        start = next((i for i, r in enumerate(rows) if r["status"] == "production"), 0)
    version = right.selectbox(
        "Version", order, index=start, key=f"{key}_version", format_func=labels.get
    )
    chosen = next(r for r in rows if r["version"] == version)
    return {**chosen, "versions": rows}


def wait_for_job(
    call: Callable[..., Any], job_id: int, sleep: Callable[[float], None] = time.sleep
) -> dict[str, Any]:
    """Follow a background job until it ends (or about five minutes pass)."""
    bar = st.progress(0)
    job: dict[str, Any] = {}
    for _ in range(POLL_LIMIT):
        job = call("GET", f"/jobs/{job_id}")
        bar.progress(min(max(job.get("progress") or 0, 0), 100) / 100)
        if job["status"] in ("done", "failed", "cancelled"):
            break
        sleep(POLL_SECONDS)
    bar.empty()
    return job

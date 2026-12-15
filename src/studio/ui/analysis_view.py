"""Dataset Analysis: is this data good enough to learn from, and what will the platform do
about the problems? Every check says pass, warn or fail with the number behind it; there is no
opaque score."""

import time
from collections.abc import Callable
from typing import Any

import streamlit as st

from studio.ui.dash import POLL_LIMIT, POLL_SECONDS, STATUS_ICON, num, plain

ANY_GOAL = "No goal yet (check the data only)"


def render(
    call: Callable[..., Any], me: dict[str, Any], sleep: Callable[[float], None] = time.sleep
) -> None:
    st.header("Dataset analysis")
    st.caption(
        "Checks the data before any model is trained: missing values, duplicates, odd types, "
        "outliers, columns that give the answer away, and whether the data suits your goal."
    )
    ds = st.session_state.get("dataset")
    if ds is None:
        up = st.file_uploader("Upload a CSV to analyse", type="csv")
        if up and st.button("Upload"):
            st.session_state["dataset"] = call(
                "POST", "/datasets", files={"file": (up.name, up.getvalue(), "text/csv")}
            )
            st.rerun()
        return
    st.caption(f"Dataset: {plain(ds['name'])} ({ds['rows']} rows, {len(ds['columns'])} columns)")

    names = [c["name"] for c in ds["columns"]]
    left, right = st.columns(2)
    target = left.selectbox("Goal: predict this column", [ANY_GOAL, *names], key="an_target")
    task = right.radio(
        "Problem type", ["classification", "regression"], horizontal=True, key="an_task"
    )
    params = {} if target == ANY_GOAL else {"target": target, "task": task}
    path = f"/datasets/{ds['dataset_id']}"

    status, body = call("GET", f"{path}/report", params=params, tolerate=(404,))
    if status == 404:
        st.info("No report for this goal yet.")
        if st.button("Analyse this dataset", type="primary"):
            call("POST", f"{path}/analyze", json=params)
            st.rerun()
        return
    if body["status"] == "pending":
        with st.spinner("Analysing..."):
            for _ in range(POLL_LIMIT):
                sleep(POLL_SECONDS)
                status, body = call("GET", f"{path}/report", params=params, tolerate=(404,))
                if status == 404 or body["status"] != "pending":
                    break
        if status == 404 or body["status"] == "pending":
            st.info("Still analysing.")
            if st.button("Check again"):
                st.rerun()
            return
    if body["status"] == "failed":
        st.error(f"The analysis did not finish: {plain(body.get('error', 'unknown error'))}")
        if st.button("Try again"):
            call("POST", f"{path}/analyze", json=params)
            st.rerun()
        return
    _show(body["report"])


def _show(report: dict[str, Any]) -> None:
    s = report["summary"]
    if not s["suitable"]:
        st.error(plain(s["headline"]))
    elif s["warnings"]:
        st.warning(plain(s["headline"]))
    else:
        st.success(plain(s["headline"]))
    if s.get("incomplete"):
        st.caption("Some checks could not run, so this report is incomplete.")
    a, b, c = st.columns(3)
    a.metric("Rows", num(report["rows"]))
    b.metric("Columns", num(report["columns_count"]))
    c.metric("Checks passed", f"{s['passed']} of {len(report['checks'])}")
    st.caption(plain(report["sampling"]["note"]))

    st.subheader("Checks")
    for chk in report["checks"]:
        if chk["status"] == "pass":
            continue
        with st.expander(f"{STATUS_ICON[chk['status']]} {plain(chk['title'])}", expanded=True):
            st.write(plain(chk["message"]))
            for f in chk.get("findings", [])[:8]:
                where = f"**{plain(f['column'])}**: " if f.get("column") else ""
                st.markdown(f"- {where}{plain(f['message'])}")
    passed = [chk for chk in report["checks"] if chk["status"] == "pass"]
    if passed:
        with st.expander(f"{len(passed)} checks passed"):
            for chk in passed:
                st.markdown(f"{STATUS_ICON['pass']} {plain(chk['title'])}: {plain(chk['message'])}")

    excluded = report.get("excluded_columns") or {}
    if excluded:
        st.subheader("Columns the platform will not train on")
        st.dataframe(
            [
                {"column": k, "why": v.get("reason"), "detail": v.get("detail")}
                for k, v in excluded.items()
            ],
            hide_index=True,
        )
    st.subheader("Columns")
    st.dataframe(
        [
            {
                "column": c["name"],
                "type": c["kind"],
                "role": c["role"],
                "missing %": c["null_pct"],
                "distinct": c["n_unique"],
                "flags": ", ".join(c["flags"]),
            }
            for c in report["columns"]
        ],
        hide_index=True,
    )
    if report.get("skipped"):
        with st.expander("Checks that did not apply"):
            for k in report["skipped"]:
                st.markdown(f"- {plain(k.get('id'))}: {plain(k.get('reason'))}")

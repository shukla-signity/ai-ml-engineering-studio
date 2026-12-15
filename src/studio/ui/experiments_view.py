"""Experiments: how a model was chosen. Every algorithm that was tried, how it scored on data
it was not fitted to, why the winner won, and whether it passed the promotion gate."""

from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from studio.ui.dash import STATUS_ICON, num, pick_model, plain


def render(call: Callable[..., Any], me: dict[str, Any]) -> None:
    st.header("Experiments")
    st.caption(
        "A baseline (a trivial guess) is always included. A model is only used if it beats "
        "that baseline on rows it never saw during training."
    )
    chosen = pick_model(call, "exp")
    if chosen is None:
        return
    status, exp = call("GET", f"/models/{chosen['model_id']}/experiment", tolerate=(404,))
    if status == 404:
        st.info("No experiment was recorded for this model.")
        return
    show(exp)


def show(exp: dict[str, Any]) -> None:
    gate = exp["gate"]
    if gate["passed"]:
        st.success(f"Winner: **{plain(exp['winner'])}**. It passed every promotion check.")
    else:
        st.error(
            f"Winner: **{plain(exp['winner'])}**, but it did not pass the promotion checks, "
            "so it should not be used for decisions."
        )
    a, b, c = st.columns(3)
    a.metric("Compared on", plain(exp["primary_metric"]))
    b.metric("Algorithms tried", str(sum(k["status"] != "skipped" for k in exp["candidates"])))
    sp = exp["split"]
    c.metric("Held-out test rows", num(sp.get("n_test")))

    st.subheader("Promotion checks")
    for chk in gate["checks"]:
        st.markdown(f"{STATUS_ICON.get(chk['status'], '•')} {plain(chk['reason'])}")

    st.subheader("Candidates")
    st.caption(
        "Scores are cross-validated on the training rows, then the winner is scored once on "
        "the held-out test rows. “Gap” is how much better a model looks on its own training "
        "data than on unseen data: a large gap means it memorised."
    )
    rows = [
        {
            "algorithm": k["label"],
            "result": k["status"],
            "selected": "✅" if k["selected"] else "",
            "cv score": k["cv_score"],
            "± std": k["cv_std"],
            "train score": k["train_score"],
            "gap": k["gap"],
            "seconds": k["fit_seconds"],
            "note": k["note"],
        }
        for k in exp["candidates"]
    ]
    st.dataframe(rows, hide_index=True)
    scored = [(k["label"], k["cv_score"]) for k in exp["candidates"] if k["cv_score"] is not None]
    if scored:
        st.bar_chart(
            pd.DataFrame(scored, columns=["algorithm", "cv score"]).set_index("algorithm"),
            height=240,
        )

    sel = exp["selection"]
    if sel.get("reasons"):
        st.subheader("Why this one")
        for r in sel["reasons"]:
            st.markdown(f"- {plain(r)}")
    if sel.get("skipped"):
        with st.expander("Algorithms not tried"):
            for s in sel["skipped"]:
                st.markdown(f"- {plain(s.get('id'))}: {plain(s.get('reason'))}")

    st.subheader("Test result")
    test, base = exp["test_metrics"], exp["baseline_test_metrics"]
    keys = [k for k in test if isinstance(test[k], (int, float)) and not isinstance(test[k], bool)]
    st.dataframe(
        [{"metric": k, "model": test[k], "baseline": base.get(k)} for k in keys],
        hide_index=True,
    )
    with st.expander("How the data was split"):
        st.json(sp)
    spec = exp.get("task_spec")
    if spec:
        with st.expander("The task this was trained for"):
            st.json(spec)

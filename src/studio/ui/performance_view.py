"""Model Performance: how good the model is on data it never saw, compared with a trivial
guess; whether it memorised; how far to trust its probabilities and ranges; where it is weak;
and how it is doing live."""

import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from studio.ui.dash import STATUS_ICON, num, pct, pick_model, plain, wait_for_job

# For these a smaller number is better; for the rest, bigger is better.
LOWER_IS_BETTER = {"mae", "rmse", "wape", "mape", "brier", "log_loss", "smape"}
LEVEL_ICON = {"stable": "✅", "warning": "⚠️", "drift": "❌", "high": "❌", "moderate": "⚠️"}


def render(
    call: Callable[..., Any], me: dict[str, Any], sleep: Callable[[float], None] = time.sleep
) -> None:
    st.header("Model performance")
    chosen = pick_model(call, "perf")
    if chosen is None:
        return
    mid = chosen["model_id"]
    status, card = call("GET", f"/models/{mid}/card", tolerate=(404,))
    if status == 404:
        st.info("This model was trained before model cards existed. Train it again to see one.")
        return
    est, exp = call("GET", f"/models/{mid}/experiment", tolerate=(404,))
    exp = exp if est == 200 else None
    headline(card, exp)
    overfit(exp)
    trust(card)
    explain(card["card"])
    if chosen["status"] == "production":
        live(call, me, chosen["model_name"], sleep)
    else:
        st.caption(
            f"Live monitoring covers the production version only (this is {chosen['status']})."
        )


def headline(card: dict[str, Any], exp: dict[str, Any] | None) -> None:
    c = card["card"]
    metric = c["baseline"]["metric"]
    model, base = c["baseline"]["model"], c["baseline"]["baseline"]
    gate = card.get("gate") or (exp or {}).get("gate")
    if gate is not None:
        if gate["passed"]:
            st.success("This model passed its promotion checks.")
        else:
            st.error("This model did not pass its promotion checks. Do not rely on it.")
    st.subheader("Against a trivial guess")
    a, b, d = st.columns(3)
    better_low = metric in LOWER_IS_BETTER
    delta = None if model is None or base is None else model - base
    a.metric(
        f"This model ({plain(metric)})",
        num(model),
        None if delta is None else f"{delta:+.3g} vs baseline",
        delta_color="inverse" if better_low else "normal",
    )
    b.metric("Baseline (always guess the typical value)", num(base))
    d.metric("Better is", "lower" if better_low else "higher")
    if gate:
        for chk in gate["checks"]:
            st.markdown(f"{STATUS_ICON.get(chk['status'], '•')} {plain(chk['reason'])}")
    if exp is not None:
        test, base_t = exp["test_metrics"], exp["baseline_test_metrics"]
        keys = [
            k for k in test if isinstance(test[k], (int, float)) and not isinstance(test[k], bool)
        ]
        with st.expander("All test metrics"):
            st.dataframe(
                [{"metric": k, "model": test[k], "baseline": base_t.get(k)} for k in keys],
                hide_index=True,
            )


def overfit(exp: dict[str, Any] | None) -> None:
    """Did it memorise? Compare how it scored on its own training data with unseen data."""
    if exp is None:
        return
    win = next((k for k in exp["candidates"] if k["selected"]), None)
    if win is None or win.get("gap") is None:
        return
    st.subheader("Did it memorise the training data?")
    gap, cv = win["gap"], win["cv_score"]
    big = abs(gap) > max(0.1 * abs(cv or 0), 0.05)
    a, b, c = st.columns(3)
    a.metric("Score on training rows", num(win["train_score"]))
    b.metric("Score on unseen rows (cross-validated)", num(cv))
    c.metric("Gap", num(gap), "large" if big else "small", delta_color="inverse" if big else "off")
    st.caption(
        "A large gap means the model learned its training rows rather than the pattern, and "
        "will do worse on new data than its training score suggests."
    )


def trust(card: dict[str, Any]) -> None:
    unc = card.get("uncertainty") or {}
    st.subheader("How far to trust the numbers")
    if card.get("task") in ("regression", "forecast"):
        if unc.get("status") == "applied":
            cov, tcov = unc.get("coverage"), unc.get("test_coverage")
            st.markdown(
                f"Each prediction comes with a range intended to hold the true value "
                f"**{pct(cov)}** of the time. On the held-out test rows it held "
                f"**{pct(tcov)}** of the time."
            )
        else:
            st.info(f"No prediction ranges: {plain(unc.get('reason', 'not available'))}")
        return
    status = unc.get("status")
    if status in ("applied", "not_needed"):
        before, after = unc.get("brier_test_before"), unc.get("brier_test_after")
        what = (
            "adjusted so they match how often the model is right"
            if status == "applied"
            else ("already well matched to how often the model is right")
        )
        st.markdown(f"Predicted probabilities are {what}.")
        if before is not None and after is not None:
            st.caption(
                f"Brier score on test rows (lower is better): {num(before)} before, "
                f"{num(after)} after adjusting."
            )
    else:
        st.info(
            "Probabilities could not be calibrated: "
            f"{plain(unc.get('reason', 'not available'))}. Read them as scores, not chances."
        )


def explain(c: dict[str, Any]) -> None:
    st.subheader("What drives the predictions")
    imp = c.get("importances") or {}
    if imp.get("features"):
        frame = pd.DataFrame(imp["features"]).set_index("feature")[["importance"]]
        st.bar_chart(frame, horizontal=True, height=min(60 + 28 * len(frame), 480))
        st.caption(
            f"{plain(imp['unit'])}, measured on {num(imp['rows_used'])} unseen rows. "
            "This describes the model; it does not prove a column causes the outcome."
        )
    else:
        st.caption(f"Not available: {plain(imp.get('reason', ''))}")

    curve = c.get("learning_curve") or {}
    if curve.get("points"):
        st.subheader("Would more data help?")
        frame = pd.DataFrame(curve["points"]).set_index("n_train")[
            ["train_score", "validation_score"]
        ]
        st.line_chart(frame, height=240)
        st.caption(plain(curve["verdict"]))

    weak = c.get("weak_segments") or []
    if weak:
        st.subheader("Where it is less accurate")
        st.dataframe(
            [{k: v for k, v in w.items() if not isinstance(v, (dict, list))} for w in weak],
            hide_index=True,
        )
    st.subheader("Limits to keep in mind")
    for line in c.get("limitations", []):
        st.markdown(f"- {plain(line)}")


def live(
    call: Callable[..., Any], me: dict[str, Any], name: str, sleep: Callable[[float], None]
) -> None:
    st.subheader("Live monitoring")
    mon = call("GET", f"/models/{name}/monitoring")
    a, b, c = st.columns(3)
    a.metric("Predictions logged", num(mon["logged"]))
    b.metric("With known outcomes", num(mon["actuals"]))
    c.metric("Open alerts", num(mon["open_alerts"]))
    run = mon.get("latest_run")
    if run is None:
        st.caption("The monitor has not run yet.")
    elif run["status"] == "insufficient_data":
        st.info(plain(run["report"].get("message", "Not enough predictions logged yet.")))
    else:
        verdict = (
            "Inputs look different from training data."
            if run["drift"]
            else ("Inputs look like the training data.")
        )
        st.markdown(
            f"{'❌' if run['drift'] else '✅'} {verdict}  _(checked {plain(run['ran_at'])})_"
        )
        perf = run["report"].get("performance") or {}
        if perf.get("message"):
            st.markdown(f"{LEVEL_ICON.get(perf.get('level'), '•')} {plain(perf['message'])}")
        feats = run["report"].get("features") or []
        if feats:
            st.dataframe(
                [
                    {
                        "column": f["feature"],
                        "drift (PSI)": f["psi"],
                        "level": f["level"],
                        "missing now": f.get("missing_rate"),
                        "missing in training": f.get("reference_missing_rate"),
                    }
                    for f in feats
                ],
                hide_index=True,
            )
            st.caption("PSI below 0.10 is stable, 0.10 to 0.25 is a warning, above 0.25 is drift.")
    if st.button("Check now"):
        status, out = call("POST", f"/models/{name}/monitor", tolerate=(409,))
        if status == 409:
            st.info(plain(out.get("detail", "A check is already running.")))
        else:
            job = wait_for_job(call, out["job_id"], sleep)
            if job["status"] != "done":
                st.error(plain(job.get("error") or f"job {job['status']}"))
                return
            st.rerun()

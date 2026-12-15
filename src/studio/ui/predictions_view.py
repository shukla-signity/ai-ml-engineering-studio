"""Predictions: ask the serving model about one case or a whole CSV, see how sure it is and
what drove each answer, and later tell it what really happened so it can be monitored."""

import io
import json
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from studio.ui.dash import num, pct, pick_model, plain

TOLERATED = (404, 409, 422, 429)
MAX_ROWS = 1000
EXPLAIN_ROWS = 100


def _why(out: Any) -> str:
    body = out if isinstance(out, dict) else {"detail": str(out)}
    detail = body.get("detail", "")
    if not isinstance(detail, str):
        detail = "; ".join(
            str(d.get("message", d)) if isinstance(d, dict) else str(d) for d in detail
        )
    return plain(detail)


def render(call: Callable[..., Any], me: dict[str, Any]) -> None:
    st.header("Predictions")
    chosen = pick_model(call, "pred")
    if chosen is None:
        return
    if chosen["status"] != "production":
        st.warning(
            f"This is a {chosen['status']} version, not the one serving your business. "
            "Promote it under Model management to make it the default."
        )
    meta = call("GET", f"/models/{chosen['model_id']}")
    if meta.get("task_type") == "forecast":
        forecast(call, chosen)
        return
    features = meta["numeric_features"] + meta["categorical_features"]
    single, batch = st.tabs(["One case", "A CSV of cases"])
    with single:
        one(call, chosen, meta, features)
    with batch:
        many(call, chosen, features)
    outcomes(call, chosen, meta)


def one(call, chosen: dict[str, Any], meta: dict[str, Any], features: list[str]) -> None:
    st.caption(
        "Leave a box empty if you do not know the value: it is filled in with a typical one."
    )
    values: dict[str, str] = {}
    cols = st.columns(2)
    for i, col in enumerate(features):
        kind = "number" if col in meta["numeric_features"] else "text"
        values[col] = cols[i % 2].text_input(f"{plain(col)} ({kind})", key=f"one_{col}")
    explain = st.checkbox("Show what drove the answer", value=True, key="one_explain")
    if st.button("Predict", type="primary", key="one_go"):
        row = {k: v.strip() for k, v in values.items() if v.strip()}
        status, out = call(
            "POST",
            f"/models/{chosen['model_id']}/predict",
            json={"rows": [row], "explain": explain},
            tolerate=TOLERATED,
        )
        if status >= 400:
            st.error(_why(out))
            return
        st.session_state["last_prediction"] = out
    out = st.session_state.get("last_prediction")
    if out and out.get("model_id") == chosen["model_id"]:
        show(out, meta)


def show(out: dict[str, Any], meta: dict[str, Any]) -> None:
    res = out["results"][0]
    target = plain(meta["target"])
    if "probabilities" in res:
        probs = res["probabilities"]
        st.metric(f"Predicted {target}", plain(res["prediction"]))
        st.bar_chart(
            pd.DataFrame({"chance": probs}).sort_values("chance", ascending=False), height=200
        )
        cal = out.get("calibration", {}).get("status")
        st.caption(
            "Chances are adjusted to match how often the model was right in testing."
            if cal == "applied"
            else "Chances are the model's own scores and may be over- or under-confident."
        )
    else:
        iv = res.get("interval")
        st.metric(f"Predicted {target}", num(res["prediction"]))
        if iv:
            st.markdown(
                f"**{pct(iv['coverage'])} range:** {num(iv['lower'])} to {num(iv['upper'])}. "
                "The true value should fall inside a range like this about "
                f"{pct(iv['coverage'])} of the time."
            )
        else:
            st.caption("No range is available for this model.")
    for w in out.get("warnings", []):
        st.warning(plain(w["message"]))
    ex = res.get("explanation")
    if ex:
        unit = out.get("explanation", {}).get("unit", "")
        st.markdown("**What drove it** (right pushes up, left pushes down)")
        frame = pd.DataFrame(ex["top"])
        frame["label"] = frame["feature"].astype(str) + " = " + frame["value"].astype(str)
        st.bar_chart(frame.set_index("label")[["contribution"]], horizontal=True, height=220)
        st.caption(f"In {plain(unit)}. {plain(out.get('explanation', {}).get('note', ''))}")
    elif "explanation" in out:
        st.caption(plain(out["explanation"].get("reason", "No explanation for this model.")))
    if res.get("prediction_id") is not None:
        st.caption(
            f"Prediction id {res['prediction_id']}: use it to report the real outcome below."
        )


def many(call, chosen: dict[str, Any], features: list[str]) -> None:
    st.caption(
        f"A CSV with some of these columns: {', '.join(plain(f) for f in features)}. "
        f"Up to {MAX_ROWS} rows."
    )
    up = st.file_uploader("CSV of cases", type="csv", key="batch_file")
    if up is None:
        return
    try:
        frame = pd.read_csv(io.BytesIO(up.getvalue()))
    except Exception:
        st.error("That file could not be read as a CSV.")
        return
    if not set(frame.columns) & set(features):
        st.error("None of the model's input columns are in this file.")
        return
    if len(frame) > MAX_ROWS:
        st.warning(f"Only the first {MAX_ROWS} of {len(frame)} rows are used.")
        frame = frame.head(MAX_ROWS)
    if st.button("Predict all", type="primary", key="batch_go"):
        rows = json.loads(frame.to_json(orient="records"))
        status, out = call(
            "POST",
            f"/models/{chosen['model_id']}/predict",
            json={"rows": rows, "explain": len(rows) <= EXPLAIN_ROWS},
            tolerate=TOLERATED,
        )
        if status >= 400:
            st.error(_why(out))
            return
        table = frame.copy()
        table["prediction"] = [r["prediction"] for r in out["results"]]
        if "probabilities" in out["results"][0]:
            table["confidence"] = [max(r["probabilities"].values()) for r in out["results"]]
        elif out["results"][0].get("interval"):
            table["lower"] = [r["interval"]["lower"] for r in out["results"]]
            table["upper"] = [r["interval"]["upper"] for r in out["results"]]
        table["prediction_id"] = [r.get("prediction_id") for r in out["results"]]
        st.dataframe(table, hide_index=True)
        st.download_button("Download results", table.to_csv(index=False), "predictions.csv")
        for w in out.get("warnings", [])[:10]:
            st.warning(plain(w["message"]))


def forecast(call, chosen: dict[str, Any]) -> None:
    st.caption("This model forecasts the coming periods; there is nothing to enter.")
    if not st.button("Show the forecast", type="primary"):
        return
    status, out = call(
        "POST", f"/models/{chosen['model_id']}/predict", json={"rows": [{}]}, tolerate=TOLERATED
    )
    if status >= 400:
        st.error(_why(out))
        return
    frame = pd.DataFrame(out["forecast"])
    st.caption(f"Forecast of {len(frame)} points.")
    for series, part in frame.groupby("series"):
        st.markdown(f"**{plain(series)}**")
        cols = [c for c in ("lower", "y", "upper") if c in part]
        st.line_chart(part.set_index("ds")[cols], height=240)
    st.dataframe(frame.drop(columns=["prediction_id"], errors="ignore"), hide_index=True)
    unc = out.get("uncertainty", {})
    if unc.get("status") == "applied":
        st.caption(f"The band is a {pct(unc.get('coverage'))} range; wider later on.")


def outcomes(call, chosen: dict[str, Any], meta: dict[str, Any]) -> None:
    """Report what really happened, so the monitor can measure live accuracy."""
    with st.expander("Tell the model what really happened"):
        st.caption(
            "Once outcomes are known, record them here (by prediction id). The monitor then "
            "compares live accuracy with what was measured in testing."
        )
        pid = st.number_input("Prediction id", min_value=1, step=1, key="act_id")
        classes = meta.get("classes")
        if classes:
            actual: Any = st.selectbox("What happened", [str(c) for c in classes], key="act_cls")
        else:
            actual = st.number_input("What happened (the real value)", key="act_val")
        if st.button("Record outcome"):
            status, out = call(
                "POST",
                f"/models/{chosen['model_id']}/actuals",
                json={"actuals": [{"prediction_id": int(pid), "actual": actual}]},
                tolerate=TOLERATED,
            )
            if status >= 400:
                st.error(_why(out))
            elif out["unknown_prediction_ids"]:
                st.error("That prediction id was not found for this model.")
            else:
                st.success("Recorded.")

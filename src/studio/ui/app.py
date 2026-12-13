"""Streamlit UI: sign in with an API key, upload CSV -> train -> predict. Run with:

streamlit run src/studio/ui/app.py
"""

import os
import time

import httpx
import streamlit as st

API = os.environ.get("STUDIO_API_URL", "http://localhost:8000")

st.set_page_config(page_title="AI/ML Engineering Studio", layout="centered")
st.title("AI/ML Engineering Studio")


api_key = st.sidebar.text_input(
    "API key",
    type="password",
    value=os.environ.get("STUDIO_API_KEY", ""),
    help="Created with `python -m studio.admin create-tenant`, or by an admin of your workspace.",
)
if not api_key:
    st.info("Enter your API key in the sidebar to start.")
    st.stop()


def call(method: str, path: str, **kw):
    try:
        r = httpx.request(
            method,
            f"{API}{path}",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=120,
            **kw,
        )
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {API}: {exc}")
        st.stop()
    if r.status_code >= 400:
        st.error(r.json().get("detail", r.text))
        st.stop()
    return r.json()


who = call("GET", "/me")
st.sidebar.caption(f"Signed in as {who['email']} ({who['role']}) in workspace '{who['tenant']}'")

st.header("1. Upload a CSV")
up = st.file_uploader("Dataset", type="csv")
if up and st.button("Upload"):
    st.session_state["dataset"] = call(
        "POST", "/datasets", files={"file": (up.name, up.getvalue(), "text/csv")}
    )
    st.session_state.pop("model", None)

ds = st.session_state.get("dataset")
if ds:
    st.caption(f"{ds['rows']} rows, {len(ds['columns'])} columns (sha256 {ds['sha256'][:12]}...)")
    st.dataframe(
        [
            {k: c.get(k) for k in ("name", "dtype", "nulls", "null_pct", "n_unique", "min", "max")}
            for c in ds["columns"]
        ],
        hide_index=True,
    )
    for w in ds["warnings"]:
        st.warning(f"{w['column'] or 'dataset'}: {w['message']}")

    st.header("2. Train")
    names = [c["name"] for c in ds["columns"]]
    target = st.selectbox("What do you want to predict (target column)?", names)
    task = st.radio("Problem type", ["classification", "regression"], horizontal=True)
    if st.button("Train model"):
        started = call(
            "POST",
            "/models/train",
            json={"dataset_id": ds["dataset_id"], "target": target, "task": task},
        )
        bar, note = st.progress(0), st.empty()
        while True:  # training runs in a worker process; poll until it finishes
            job = call("GET", f"/jobs/{started['job_id']}")
            bar.progress(min(job["progress"], 100) / 100)
            note.caption(
                f"job {job['job_id']}: {job['status']} (attempt {job['attempts']}/"
                f"{job['max_attempts']}) {job['message'] or ''}"
            )
            if job["status"] == "done":
                st.session_state["model"] = call("GET", f"/models/{started['model_id']}")
                break
            if job["status"] in ("failed", "cancelled"):
                st.error(job["error"] or f"job {job['status']}")
                st.stop()
            time.sleep(1)

model = st.session_state.get("model")
if model:
    st.success(f"Model {model['model_id'][:8]} trained")
    st.json(model["metrics"])

    st.header("3. Predict")
    values = {}
    for col in model["numeric_features"]:
        values[col] = st.number_input(col, value=0.0)
    for col in model["categorical_features"]:
        values[col] = st.text_input(col)
    if st.button("Predict"):
        out = call("POST", f"/models/{model['model_id']}/predict", json={"rows": [values]})
        st.metric(f"Predicted {model['target']}", str(out["predictions"][0]))

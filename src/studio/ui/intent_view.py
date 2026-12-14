"""Describe your goal: say in words what you want to predict, check what the platform
understood, confirm it, and train. The AI only proposes; every proposal is checked against
your data by the backend, and nothing is trained until you confirm.

``render`` takes the API caller (and the sleep used while polling) as arguments, so the page
can be tested without a server.
"""

import re
import time
from collections.abc import Callable
from typing import Any

import streamlit as st

TOLERATED = (404, 409, 422, 429, 502, 503, 504)
POLL_SECONDS = 1
POLL_LIMIT = 120
OTHER = "Something else (type it below)"
ERROR_HELP = {
    "llm_not_configured": "No AI provider is set up for this workspace. An admin can add one "
    "under Settings, or you can use the guided form on the first page.",
    "llm_credential_invalid": "The AI provider rejected this workspace's API key. An admin needs "
    "to replace it under Settings. You can use the guided form meanwhile.",
    "provider_unavailable": "The AI provider seems to be down. Try again in a moment.",
    "rate_limited": "The AI provider is rate limiting this workspace. Try again in a moment.",
    "timeout": "The AI provider did not answer in time. Try again.",
    "invalid_response": "The AI's reply could not be used. Try again, or reword your request.",
    "job_failed": "The background job did not finish. Try again.",
    "secrets_unavailable": "The server cannot read the stored AI key. Ask the operator.",
}
_MARKDOWN = re.compile(r"([\\`*_{}\[\]<>()#+!|~$])")


def plain(text: Any) -> str:
    """Text from the AI or from your data, safe to show: nothing in it can become a link,
    a heading or other formatting."""
    return _MARKDOWN.sub(r"\\\1", " ".join(str(text).split()))


def _body(out: Any) -> dict[str, Any]:
    return out if isinstance(out, dict) else {"detail": str(out)}


def _explain(out: Any) -> str:
    body = _body(out)
    detail = body.get("detail")
    if not isinstance(detail, str):
        detail = "; ".join(str(d.get("message", d)) for d in detail) if detail else ""
    return plain(ERROR_HELP.get(body.get("code"), "") + " " + detail).strip()


def render(
    call: Callable[..., Any], me: dict[str, Any], sleep: Callable[[float], None] = time.sleep
):
    st.header("Describe your goal")
    st.caption(
        "Say in your own words what you want to predict. An AI provider reads your request "
        "with your column names and summary statistics (never your rows) and proposes a "
        "task. You check it and confirm it, and only then is anything trained. The AI never "
        "chooses the model: that is decided by testing on data it has not seen."
    )
    ds = st.session_state.get("dataset")
    if ds is None:
        up = st.file_uploader("Upload a CSV to start", type="csv")
        if up and st.button("Upload"):
            st.session_state["dataset"] = call(
                "POST", "/datasets", files={"file": (up.name, up.getvalue(), "text/csv")}
            )
            st.rerun()
        st.stop()
    st.caption(f"Dataset: {plain(ds['name'])} ({ds['rows']} rows, {len(ds['columns'])} columns)")

    iid = st.session_state.get("intent_id")
    if iid is None:
        _start(call, ds)
        return
    view = _wait(call, iid, sleep)
    if view["dataset_id"] != ds["dataset_id"]:  # the dataset on the first page changed
        _forget()
        st.rerun()
    _show(call, view, ds, sleep)


def _forget() -> None:
    for key in ("intent_id", "intent_model_id"):
        st.session_state.pop(key, None)


def _start(call, ds) -> None:
    active = call("GET", "/llm/active")["intent"]
    if active is None:
        st.info(ERROR_HELP["llm_not_configured"])
        return
    if active["status"] != "active":
        st.error(ERROR_HELP["llm_credential_invalid"])
        return
    st.caption(f"AI provider in use: {plain(active['provider'])} / {plain(active['model'])}")
    with st.form("describe"):
        text = st.text_area(
            "What do you want to predict?",
            placeholder="e.g. Which customers are likely to stop buying in the next 30 days?",
            max_chars=2000,
        )
        if st.form_submit_button("Interpret my request", type="primary"):
            if len(text.strip()) < 3:
                st.warning("Please describe your goal in a few words.")
                return
            status, out = call(
                "POST",
                f"/datasets/{ds['dataset_id']}/intents",
                json={"text": text.strip()},
                tolerate=TOLERATED,
            )
            if status >= 400:
                st.error(_explain(out))
                return
            st.session_state["intent_id"] = out["intent_id"]
            st.rerun()


def _wait(call, iid: str, sleep) -> dict[str, Any]:
    """The intent, once the AI has finished with it (or after about two minutes)."""
    view = call("GET", f"/intents/{iid}")
    if view["status"] != "interpreting":
        return view
    with st.spinner("Reading your request and checking it against your data..."):
        for _ in range(POLL_LIMIT):
            sleep(POLL_SECONDS)
            view = call("GET", f"/intents/{iid}")
            if view["status"] != "interpreting":
                return view
    st.info("Still working. This can take a minute with some providers.")
    if st.button("Check again"):
        st.rerun()
    st.stop()


def _show(call, view: dict[str, Any], ds, sleep) -> None:
    status = view["status"]
    iid = view["intent_id"]
    for turn in view["history"]:
        if turn["question"]:
            st.markdown(f"**{plain(turn['question'])}**")
        st.markdown(f"> {plain(turn['answer'])}")

    if status == "needs_clarification":
        _questions(call, view)
    elif status == "proposed":
        _card(view)
        left, mid, right = st.columns(3)
        if left.button("Yes, this is right", type="primary", key="confirm"):
            status_code, out = call("POST", f"/intents/{iid}/confirm", tolerate=TOLERATED)
            if status_code >= 400:
                st.error(_explain(out))
            else:
                st.rerun()
        with st.expander("Not quite? Say what to change"):
            with st.form("change", clear_on_submit=True):
                change = st.text_input("What should be different?", max_chars=500)
                if st.form_submit_button("Update") and change.strip():
                    _answer(call, iid, [{"answer": change.strip()}])
        if right.button("Start over", key="cancel"):
            call("POST", f"/intents/{iid}/cancel", tolerate=TOLERATED)
            _forget()
            st.rerun()
        return
    elif status == "unsupported":
        st.warning(plain(view["reason"]))
        st.caption(
            "You can still use the guided form on the first page (Data to model) to choose the "
            "column and the kind of prediction yourself."
        )
    elif status == "failed":
        err = view["error"] or {}
        st.error(ERROR_HELP.get(err.get("code"), plain(err.get("message", "It did not work."))))
        if st.button("Try again", key="retry"):
            status_code, out = call("POST", f"/intents/{iid}/retry", tolerate=TOLERATED)
            if status_code >= 400:
                st.error(_explain(out))
            else:
                st.rerun()
    elif status == "cancelled":
        st.info("This request was cancelled.")
    elif status == "confirmed":
        _confirmed(call, view, sleep)
        return
    if st.button("Start over", key="reset"):
        if status in ("needs_clarification", "unsupported", "failed"):
            call("POST", f"/intents/{iid}/cancel", tolerate=TOLERATED)
        _forget()
        st.rerun()


def _questions(call, view: dict[str, Any]) -> None:
    st.subheader("A few questions")
    st.caption("The AI proposed something, but these things need your answer first.")
    with st.form("answers"):
        chosen: dict[str, tuple[str | None, str]] = {}
        for q in view["questions"]:
            st.markdown(f"**{plain(q['text'])}**")
            pick = None
            if q["options"]:
                pick = st.radio(
                    "Choose one",
                    [*q["options"], OTHER],
                    key=f"pick-{q['id']}",
                    label_visibility="collapsed",
                )
            typed = st.text_input("Your answer", key=f"text-{q['id']}", max_chars=500)
            chosen[q["id"]] = (pick, typed)
        if st.form_submit_button("Continue", type="primary"):
            answers = []
            for qid, (pick, typed) in chosen.items():
                text = typed.strip() or (pick if pick and pick != OTHER else "")
                if text:
                    answers.append({"question_id": qid, "answer": text})
            if not answers:
                st.warning("Please answer at least one question.")
                return
            _answer(call, view["intent_id"], answers)


def _answer(call, iid: str, answers: list[dict[str, str]]) -> None:
    status, out = call(
        "POST", f"/intents/{iid}/answers", json={"answers": answers}, tolerate=TOLERATED
    )
    if status >= 400:
        st.error(_explain(out))
        return
    st.rerun()


def _card(view: dict[str, Any]) -> None:
    card = view["card"]
    st.subheader("Here is what I understood")
    if card["summary"]:
        st.markdown(f"_{plain(card['summary'])}_ (the AI's words)")
    for row in card["rows"]:
        st.markdown(f"- **{plain(row['label'])}:** {plain(row['value'])}")
    if card["assumptions"]:
        st.markdown("**Assumptions the AI made** (tell us if any is wrong):")
        for a in card["assumptions"]:
            st.markdown(f"- {plain(a)}")
    if card["data_notes"]:
        st.markdown("**What your data cannot fully support:**")
        for n in card["data_notes"]:
            st.markdown(f"- {plain(n['title'])}: {plain(n['message'])}")
    reader = f"{view['provider']} / {view['model']}"
    st.caption(f"Read by {plain(reader)}. {plain(card['shared_with_ai'])}")
    if view["fallback_used"]:
        st.caption("A backup provider was used because the main one was unavailable.")


def _confirmed(call, view: dict[str, Any], sleep) -> None:
    st.success("Goal confirmed. This is the task that will be trained, exactly as shown.")
    _card(view)
    model_id = st.session_state.get("intent_model_id")
    if model_id is None:
        if not st.button("Train a model for this goal", type="primary"):
            return
        status, started = call(
            "POST", "/models/train", json={"intent_id": view["intent_id"]}, tolerate=TOLERATED
        )
        if status >= 400:
            st.error(_explain(started))
            return
        bar, note = st.progress(0), st.empty()
        while True:
            job = call("GET", f"/jobs/{started['job_id']}")
            bar.progress(min(job["progress"], 100) / 100)
            note.caption(f"{job['status']}: {plain(job['message'] or '')}")
            if job["status"] == "done":
                break
            if job["status"] in ("failed", "cancelled"):
                st.error(plain(job["error"] or f"job {job['status']}"))
                return
            sleep(POLL_SECONDS)
        model_id = started["model_id"]
        st.session_state["intent_model_id"] = model_id
    _results(call, model_id)


def _results(call, model_id: str) -> None:
    exp = call("GET", f"/models/{model_id}/experiment")
    st.subheader("How it did")
    st.caption(f"Chosen by testing {len(exp['candidates'])} candidates: {plain(exp['winner'])}.")
    base = exp["baseline_test_metrics"]
    rows = [
        {"measure": k, "this model": round(v, 4), "guessing baseline": round(base[k], 4)}
        for k, v in exp["test_metrics"].items()
        if isinstance(v, (int, float)) and isinstance(base.get(k), (int, float))
    ]
    if rows:
        st.dataframe(rows, hide_index=True)
    gate = exp["gate"]
    if gate["passed"]:
        st.success("It is reliably better than a naive guess on data it had not seen.")
    else:
        st.error("It is NOT reliably better than a naive guess. Do not rely on it.")
    for c in gate["checks"]:
        icon = {"pass": "✅", "fail": "❌", "warn": "⚠️"}.get(c["status"], "•")
        st.markdown(f"{icon} {plain(c['reason'])}")

"""Settings > AI provider. Admins add a provider key, pick a model, test it and switch it on;
every member can see which provider is in use. Keys are write-only: they are typed into a
password field that is cleared on submit, and the page only ever shows the last four
characters.

``render`` takes the API caller as an argument, so the page can be tested without a server.
"""

from collections.abc import Callable
from typing import Any

import streamlit as st

TOLERATED = (400, 404, 422, 429, 502, 503, 504)
FEATURE = "intent"
FEATURE_LABEL = "Prediction goals (turning a plain-language request into a task)"
ERROR_HELP = {
    "provider_auth": "The provider rejected the API key. Check it, or replace it.",
    "model_not_found": "The provider does not know this model for your key. Pick one from "
    "the list.",
    "rate_limited": "The provider is rate limiting this key. Wait and try again.",
    "timeout": "The provider did not answer in time. Try again.",
    "provider_unavailable": "The provider seems to be down. Try again later.",
    "invalid_response": "The model answered, but not in the requested JSON format. "
    "Try a different model.",
    "bad_request": "The provider refused the request. Try a different model.",
}


def _ok(result: tuple[int, Any]) -> tuple[bool, Any]:
    status, body = result
    return status < 400, body


def _message(body: Any) -> str:
    if isinstance(body, dict):
        code = body.get("code")
        return f"{ERROR_HELP.get(code, '')} {body.get('detail', '')}".strip()
    return str(body)


def render(call: Callable[..., Any], me: dict[str, Any]) -> None:
    st.header("AI provider")
    st.caption(
        "Optional. An AI provider turns a plain-language request into a prediction task. It "
        "sees column names and summary statistics, never your rows, and it only proposes: "
        "you confirm before anything is trained. Without one, the guided form still works."
    )
    info = call("GET", "/llm/providers")
    active = call("GET", "/llm/active")[FEATURE]

    st.subheader("In use")
    if active is None:
        st.info("No AI provider is set up for this workspace.")
    else:
        where = "operator default" if active["source"] == "platform" else "this workspace"
        text = f"{FEATURE_LABEL}: **{active['provider']}** / `{active['model']}` ({where})"
        if active["status"] != "active":
            st.error(text + f" is {active['status']}: an admin needs to replace its key.")
        else:
            st.success(text)

    if me["role"] not in ("owner", "admin"):
        st.caption("Only an owner or admin can change these settings.")
        return
    if not info["encryption_ready"]:
        st.error(
            "This server has no encryption key for stored API keys (STUDIO_SECRETS_KEY), so "
            "provider keys cannot be saved yet. To fix it, on the machine that runs the server: "
            "run `python -m studio.admin setup-secrets`, then restart the API and reload this "
            "page. (It writes a new key into `.env` and never replaces an existing one.)"
        )
        return

    providers = {p["id"]: p for p in info["providers"]}
    creds = call("GET", "/llm/credentials")

    st.subheader("1. Provider keys")
    for c in creds:
        flag = "OK" if c["status"] == "active" else c["status"].upper()
        title = f"{c['provider_label']} {('- ' + c['label']) if c['label'] else ''} [{flag}]"
        with st.expander(title):
            key = f"saved ...{c['key_hint']}" if c["key_hint"] else "no key needed"
            st.caption(f"{key}. Last tested: {c['last_tested_at'] or 'never'}")
            if c["last_error_code"]:
                st.warning(ERROR_HELP.get(c["last_error_code"], c["last_error_code"]))
            if providers.get(c["provider"], {}).get("needs_key"):
                with st.form(f"replace-{c['credential_id']}", clear_on_submit=True):
                    new = st.text_input("New API key", type="password", autocomplete="off")
                    if st.form_submit_button("Replace key") and new:
                        call("PUT", f"/llm/credentials/{c['credential_id']}", json={"api_key": new})
                        st.rerun()
            if st.button("Remove", key=f"rm-{c['credential_id']}"):
                out = call("DELETE", f"/llm/credentials/{c['credential_id']}")
                if out["deactivated"]:
                    st.toast("It was in use, so the AI provider is now switched off.")
                st.rerun()

    with st.form("add-credential", clear_on_submit=True):
        st.markdown("**Add a provider key**")
        pid = st.selectbox("Provider", list(providers), format_func=lambda p: providers[p]["label"])
        st.caption(providers[pid]["note"])
        api_key = st.text_input("API key", type="password", autocomplete="off")
        label = st.text_input("Label (optional)", max_chars=100)
        if st.form_submit_button("Save key"):
            body = {"provider": pid, "label": label}
            if providers[pid]["needs_key"]:
                body["api_key"] = api_key
            ok, out = _ok(call("POST", "/llm/credentials", json=body, tolerate=TOLERATED))
            if ok:
                st.rerun()
            st.error(_message(out))

    if not creds:
        return
    st.subheader("2. Choose and test a model")
    ids = {c["credential_id"]: c for c in creds}
    pick = st.selectbox(
        "Key to use",
        list(ids),
        format_func=lambda i: (
            f"{ids[i]['provider_label']} {ids[i]['label']} (...{ids[i]['key_hint']})"
        ),
    )
    models_key = f"models-{pick}"
    if st.button("Load models"):
        ok, out = _ok(call("GET", f"/llm/credentials/{pick}/models", tolerate=TOLERATED))
        if ok:
            st.session_state[models_key] = out["models"]
        else:
            st.error(_message(out))
    listed = st.session_state.get(models_key, [])
    chosen = st.selectbox("Model", listed, index=None, placeholder="Load the list, or type below")
    typed = st.text_input("...or enter a model id")
    model = (typed or chosen or "").strip()

    if st.button("Test connection", disabled=not model):
        ok, out = _ok(
            call("POST", f"/llm/credentials/{pick}/test", json={"model": model}, tolerate=TOLERATED)
        )
        if not ok:
            st.error(_message(out))
        elif out["ok"]:
            st.success(f"Connected in {out['seconds']}s. The model returned structured output.")
            st.caption(out["note"])
        else:
            wait = f" Retry after {out['retry_after']:g}s." if out.get("retry_after") else ""
            st.error(ERROR_HELP.get(out["error_code"], out["message"]) + wait)

    st.subheader("3. Switch it on")
    others = {i: c for i, c in ids.items() if i != pick}
    fb_pick = st.selectbox(
        "Fallback if this provider is down (optional)",
        [None, *others],
        format_func=lambda i: (
            "none" if i is None else f"{others[i]['provider_label']} {others[i]['label']}"
        ),
    )
    fb_model = st.text_input("Fallback model id") if fb_pick else ""
    st.caption(
        "A fallback is used only when the provider is unavailable, slow or rate limiting, "
        "never when a key is rejected. Each use is recorded below."
    )
    if st.button("Save and activate", type="primary", disabled=not model):
        body: dict[str, Any] = {"credential_id": pick, "model": model, "fallbacks": []}
        if fb_pick and fb_model.strip():
            body["fallbacks"] = [{"credential_id": fb_pick, "model": fb_model.strip()}]
        ok, out = _ok(call("PUT", f"/llm/active/{FEATURE}", json=body, tolerate=TOLERATED))
        if ok:
            st.success("Activated. The model passed its test first.")
            st.rerun()
        st.error(_message(out))
    if active and st.button("Switch AI provider off"):
        call("DELETE", f"/llm/active/{FEATURE}")
        st.rerun()

    st.subheader("History")
    audit = call("GET", "/llm/audit")
    st.dataframe(
        [
            {
                "when": a["at"][:19].replace("T", " "),
                "who": a["actor"],
                "action": a["action"],
                "provider": a["provider"] or "",
                "model": a["model"] or "",
            }
            for a in audit
        ],
        hide_index=True,
    )

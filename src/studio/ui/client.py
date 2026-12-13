"""What every UI page shares: the API key in the sidebar and one way to call the API."""

import os

import httpx
import streamlit as st

API = os.environ.get("STUDIO_API_URL", "http://localhost:8000")


def sign_in() -> str:
    api_key = st.sidebar.text_input(
        "API key",
        type="password",
        value=os.environ.get("STUDIO_API_KEY", ""),
        help="Created with `python -m studio.admin create-tenant`, or by a workspace admin.",
    )
    if not api_key:
        st.info("Enter your API key in the sidebar to start.")
        st.stop()
    st.session_state["api_key"] = api_key
    return api_key


def call(method: str, path: str, *, tolerate: tuple[int, ...] = (), **kw):
    """Call the API as the signed-in user. An error stops the page with the server's message,
    unless its status is in ``tolerate``: then the (status, body) pair is returned."""
    try:
        r = httpx.request(
            method,
            f"{API}{path}",
            headers={"Authorization": f"Bearer {st.session_state['api_key']}"},
            timeout=120,
            **kw,
        )
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {API}: {type(exc).__name__}")
        st.stop()
    body = r.json() if r.content else None
    if r.status_code >= 400:
        if r.status_code in tolerate:
            return r.status_code, body
        detail = body.get("detail", r.text) if isinstance(body, dict) else r.text
        st.error(detail if isinstance(detail, str) else str(detail))
        st.stop()
    return (r.status_code, body) if tolerate else body

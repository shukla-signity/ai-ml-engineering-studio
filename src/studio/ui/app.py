"""Streamlit UI: sign in with an API key, then pick a page. Run with:

streamlit run src/studio/ui/app.py
"""

import streamlit as st

from studio.ui.client import call, sign_in

st.set_page_config(page_title="AI/ML Engineering Studio", layout="centered")
st.title("AI/ML Engineering Studio")
sign_in()

who = call("GET", "/me")
st.session_state["me"] = who
st.sidebar.caption(f"Signed in as {who['email']} ({who['role']}) in workspace '{who['tenant']}'")

pages = [
    st.Page("studio_page.py", title="Data to model", icon=":material/table_chart:", default=True),
    st.Page("intent_page.py", title="Describe your goal", icon=":material/chat:"),
    st.Page("settings_page.py", title="Settings: AI provider", icon=":material/tune:"),
]
st.navigation(pages).run()

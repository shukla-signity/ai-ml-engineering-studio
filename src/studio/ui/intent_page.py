"""Page: Describe your goal."""

import streamlit as st

from studio.ui.client import call
from studio.ui.intent_view import render

render(call, st.session_state["me"])

"""Page: Settings > AI provider."""

import streamlit as st

from studio.ui.client import call
from studio.ui.settings_view import render

render(call, st.session_state["me"])

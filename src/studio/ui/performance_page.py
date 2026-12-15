"""Page: Model performance."""

import streamlit as st

from studio.ui.client import call
from studio.ui.performance_view import render

render(call, st.session_state["me"])

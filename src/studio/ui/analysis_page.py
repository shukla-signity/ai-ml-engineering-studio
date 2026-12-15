"""Page: Dataset analysis."""

import streamlit as st

from studio.ui.analysis_view import render
from studio.ui.client import call

render(call, st.session_state["me"])

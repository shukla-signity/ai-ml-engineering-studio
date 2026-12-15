"""Page: Experiments."""

import streamlit as st

from studio.ui.client import call
from studio.ui.experiments_view import render

render(call, st.session_state["me"])

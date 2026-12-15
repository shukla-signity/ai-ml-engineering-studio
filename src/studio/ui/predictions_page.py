"""Page: Predictions."""

import streamlit as st

from studio.ui.client import call
from studio.ui.predictions_view import render

render(call, st.session_state["me"])

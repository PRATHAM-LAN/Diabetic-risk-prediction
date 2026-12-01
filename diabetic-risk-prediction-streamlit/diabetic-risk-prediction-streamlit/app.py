"""
Diabetic Risk Prediction - Streamlit app

The look & feel is the HTML UI in ./ui/index.html.  Streamlit hosts it as a
two-way component: whenever the UI needs something (login, prediction,
saving history ...) it sends a request here, `backend.py` handles it with
the trained SVM model + MongoDB, and the answer is sent back to the UI.

Run locally :  streamlit run app.py
"""
import os

import joblib
import streamlit as st
import streamlit.components.v1 as components
from pymongo import MongoClient
from pymongo.server_api import ServerApi

from backend import Backend

st.set_page_config(
    page_title="Diabetic Risk Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

HERE = os.path.dirname(os.path.abspath(__file__))
_ui = components.declare_component("risk_ui", path=os.path.join(HERE, "ui"))


def get_setting(name, default=None):
    """Read a setting from environment variables first, then Streamlit secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets[name]
    except Exception:
        return default


@st.cache_resource(show_spinner="Connecting to database...")
def get_backend():
    uri = get_setting("MONGO_URI")
    if not uri:
        raise RuntimeError("MONGO_URI is not set")
    client = MongoClient(uri, serverSelectionTimeoutMS=8000, server_api=ServerApi("1"))
    db = client[get_setting("MONGO_DB", "diabetes_app")]
    model = joblib.load(os.path.join(HERE, "diabetes_model.pkl"))
    scaler = joblib.load(os.path.join(HERE, "scaler_svm.pkl"))
    return Backend(db, model, scaler)


# Make the UI fill the whole browser window (hide Streamlit's own chrome).
st.markdown(
    """
    <style>
      header[data-testid="stHeader"], footer, #MainMenu,
      div[data-testid="stToolbar"], div[data-testid="stDecoration"] { display: none !important; }
      .block-container, div[data-testid="stMainBlockContainer"] {
          padding: 0 !important; max-width: 100% !important; }
      div[data-testid="stAppViewContainer"] > .main { padding: 0 !important; }
      iframe[title$="risk_ui"] { height: 100vh !important; height: 100dvh !important;
                                 width: 100% !important; border: 0; display: block; }
      div[data-testid="stElementContainer"] { margin: 0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    backend = get_backend()
except RuntimeError:
    st.error(
        "**MONGO_URI is missing.**  Add it in Streamlit Cloud → App settings → Secrets "
        "(or in `.streamlit/secrets.toml` when running locally). "
        "See `.streamlit/secrets.toml.example`."
    )
    st.stop()
except Exception as e:  # e.g. cannot parse the URI / model file missing
    st.error(f"Could not start the backend: {e}")
    st.stop()

# The UI sends one request at a time, e.g. {"id": "...", "action": "login", "payload": {...}}.
request = _ui(response=st.session_state.get("ui_response"), key="risk_ui_main", default=None)

if request and request.get("id") != st.session_state.get("ui_last_id"):
    st.session_state["ui_last_id"] = request["id"]
    data = backend.handle(request.get("action"), request.get("payload"), st.session_state)
    st.session_state["ui_response"] = {"id": request["id"], "data": data}
    st.rerun()  # re-render the component so the UI receives the answer

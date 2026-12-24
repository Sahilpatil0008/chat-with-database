"""Entry point for Streamlit Community Cloud. Needs no settings, secrets or API key.

The free tier has at most 2.7 GB of memory, too little for the trained model, so only the built-in rules run here.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("PUBLIC_DEMO", "true")
os.environ.setdefault("SQL_ENGINE", "rules")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.database.seed import seed  # noqa: E402
from app.ui.dashboard import run  # noqa: E402


@st.cache_resource(show_spinner="Preparing the sample database")
def prepare() -> None:
    """The server's disk starts empty, so create the sample data once per start."""
    seed(get_settings().database_url)


prepare()
run()

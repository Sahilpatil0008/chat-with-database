"""Entry point for Streamlit Community Cloud. Needs no settings, secrets or API key.

The free tier has at most 2.7 GB of memory, too little for the trained model, so only the built-in rules run here.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("PUBLIC_DEMO", "true")
os.environ.setdefault("SQL_ENGINE", "rules")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

# After a push, the host replaces the files but keeps running the old code from memory unless a visitor
# has the page open at that moment. So notice new files here and load them.
version = max(f.stat().st_mtime_ns for f in (ROOT / "app").rglob("*") if f.suffix in (".py", ".json", ".sql"))
if "app" in sys.modules and getattr(sys.modules["app"], "loaded_version", None) != version:
    for name in [n for n in sys.modules if n == "app" or n.startswith("app.")]:
        del sys.modules[name]
    st.cache_resource.clear()

import app  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.database.seed import seed  # noqa: E402
from app.ui.dashboard import run  # noqa: E402

app.loaded_version = version


@st.cache_resource(show_spinner="Preparing the sample database")
def prepare() -> None:
    """The server's disk starts empty, so create the sample data once per start."""
    seed(get_settings().database_url)


prepare()
run()

"""Entry point: streamlit run app/main.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # Streamlit only adds app/ to the path

from app.ui.dashboard import run  # noqa: E402

run()

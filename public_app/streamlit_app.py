"""Compatibility entry point: both existing URLs run the unified dashboard."""
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / 'streamlit_app.py'), run_name='__main__')

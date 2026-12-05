"""Run the release-root summary consistency checks."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).resolve().parents[1] / 'verify_saved_summaries.py'), run_name='__main__')

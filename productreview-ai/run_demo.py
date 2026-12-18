"""One-command demo: python run_demo.py  (no API keys needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from productreview_ai.cli import main  # noqa: E402

sys.exit(main(["demo"] + sys.argv[1:]))

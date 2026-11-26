import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_declarations_are_aligned():
    """Every declaration block in the packages is column-aligned (`python tools/align.py` fixes it)."""
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "align.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout

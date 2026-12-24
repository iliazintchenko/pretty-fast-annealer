"""A clean checkout gives build instructions without a ctypes traceback."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    shutil.copytree("pfa", Path(tmp) / "pfa", ignore=shutil.ignore_patterns("native", "__pycache__"))
    result = subprocess.run([sys.executable, "-c", "import pfa"], cwd=tmp, capture_output=True, text=True)
    assert result.returncode and "ImportError:" in result.stderr and "OSError:" not in result.stderr, result.stderr
    assert "libpfa.so" in result.stderr and "make" in result.stderr, result.stderr

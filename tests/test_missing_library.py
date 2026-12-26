"""A clean checkout gives build instructions without a ctypes traceback."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    shutil.copytree("uhps", Path(tmp) / "uhps", ignore=shutil.ignore_patterns("native", "__pycache__"))
    result = subprocess.run([sys.executable, "-c", "import uhps"], cwd=tmp, capture_output=True, text=True)
    assert result.returncode and "ImportError:" in result.stderr and "OSError:" not in result.stderr, result.stderr
    assert "libuhps.so" in result.stderr and "make" in result.stderr, result.stderr

"""C probes built against the library's source in uhps/native, for tests that inspect native code the bindings do not
export. Importing it runs nothing.
- run_c(source, *flags, capture=False): compile source (C text, or the path of a .c file) into a temporary
  executable, run it and require exit status 0; with capture, return its standard output.
- load_c(source, *flags): compile source into a temporary shared library and load it with ctypes.
- ARCH: the Makefile's default target flag (this machine), for probes that exercise the SIMD paths.
Every build has -ffp-contract=off, which the Makefile requires of the kernels (no fused multiply-adds), and the native
folder on the include path; flags adds the probe's own optimisation level and defines (-O0 -DTEST_SCALAR for probes
that include all of uhps.c). A compile error or a failing probe raises CalledProcessError."""
import ctypes
from pathlib import Path
import platform
import subprocess
import tempfile

import uhps

NATIVE = Path(uhps.__file__).parent / "native"
ARCH = "-march=native" if platform.machine() == "x86_64" else "-mcpu=native"


def _build(source, out, flags):
    text = isinstance(source, str)
    subprocess.run(["cc", "-ffp-contract=off", *flags, "-I", NATIVE, *(["-x", "c", "-"] if text else [source]),
                    "-lm", "-o", out], input=source if text else None, text=True, check=True)


def run_c(source, *flags, capture=False):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        _build(source, exe, flags)
        return subprocess.run([exe], check=True, text=True, stdout=subprocess.PIPE if capture else None).stdout


def load_c(source, *flags):
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "probe.so"
        _build(source, so, ("-shared", "-fPIC", *flags))
        return ctypes.CDLL(str(so))

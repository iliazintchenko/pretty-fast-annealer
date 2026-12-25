# Run from a clean checkout with sh tests/test_install.sh or sh tests/test_install.sh -e.
set -eu
unset PYTHONPATH
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 -m venv --system-site-packages --without-pip "$tmp"
"$tmp/bin/python3" -m pip install --no-build-isolation "$@" .
cd "$tmp"
bin/python3 - "$OLDPWD" "$@" <<'PY'
import sys
from pathlib import Path

import numpy as np
import pfa

assert Path(pfa.__file__).is_relative_to(sys.argv[1] if "-e" in sys.argv else sys.prefix)
_, spins = pfa.ising(np.array([[0., 1.], [1., 0.]]), num_steps=100)
assert spins[0] * spins[1] == -1
print(pfa.__file__, pfa.simd_path(), spins)
PY

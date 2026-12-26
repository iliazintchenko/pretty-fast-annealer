"""The sparse kernels' draws against exact enumeration. tests/sampling_check.c, compiled with the library's source,
draws from sums.c's tree (the sparse spin and categorical kernels) and from sparse_swap.c's draw on small cases and
compares the counts with the exact distribution exp(beta x) / Z by chi-square: plain, at a beta risen since the
weights (rejection), with the largest x falling far below the rest at cold beta (the references move on the changed
path), with x in levels thousands of 1/beta apart, the exchange draw at two to four values, after a walk, and with the
two best single moves a coupled pair whose exchange is poor, so that its block's uncoupled weight cancels below Z Z's
rounding. Checks: every case within 5 sigma of its degrees of freedom; the exchange draw at a fixed beta builds its
weights once, as do two rising-beta draws where the best single moves would form an impossible pair. No data.
Usage: PYTHONPATH=. python3 tests/test_sampling.py (needs cc)."""
from pathlib import Path
import sys

from native import ARCH, run_c

out = run_c(Path(__file__).resolve().parent / "sampling_check.c", "-O2", ARCH, capture=True)
bad = 0
for line in out.strip().splitlines():
    name, draws, cells, x2, df, builds = line.split()
    x2, df, builds = float(x2), int(df), int(builds)
    ok = abs(x2 - df) <= 5 * (2 * max(df, 1)) ** 0.5
    fixed = name.startswith("swap")
    ok_b = builds == 1 or not fixed
    print(f"{name:24s} draws {draws} cells {cells:>4s} chi2 {x2:10.2f} df {df:4d} builds {builds}"
          f"{'' if ok and ok_b else '  FAIL'}")
    bad += not (ok and ok_b)
print("ok" if bad == 0 else f"FAIL: {bad} cases")
sys.exit(1 if bad else 0)

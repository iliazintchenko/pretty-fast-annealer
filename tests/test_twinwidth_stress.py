"""twinwidth()'s stress tests, seconds to minutes of CPU and gigabytes of memory, kept out of test_twinwidth.py: a CPU
limit used whole when the first pass grows its arena on a timed contraction, and a wide sequence replayed by
twinwidth_of in a 3 GB process (the cap is set by setrlimit(RLIMIT_AS), which macOS refuses).
Usage: PYTHONPATH=. python tests/test_twinwidth_stress.py"""
import resource
import subprocess
import sys
import time

import numpy as np

import uhps

# the first pass times every 16th contraction to judge whether the rest fits the limit; here its arena (the neighbour
# lists) grows early (step 544 of seed 41) on a timed contraction. The growth is not counted as contraction time, so
# the pass's rate stays true and the run uses its 6 s rather than ending early judging that no replay fits
n = 50_000
E = np.random.default_rng(7).integers(0, n, (2_000_000, 2))
t = time.process_time()
w, seq = uhps.twinwidth(n, E, seed=41, cpu_limit=6.0)
used = time.process_time() - t
assert used > 0.8 * 6.0 and uhps.twinwidth_of(n, E, seq) == w, (used, w)
print(f"an arena growth on a timed first-pass contraction: the run used {used:.2f} s of 6 s (width {w})")

# a wide valid sequence: carriers c_0 .. c_{L-1} (vertex 2i) each with one leaf (2i + 1); c_i contracted into c_{i+1}
# in turn (the last carrier ends red to every other leaf), then the leaves into the last leaf (the first makes its
# edge red: width L) and it into the last carrier. At L 30000 the moves churn the replay's lists through at least
# 2.68e9 arena entries (past 2^31 offsets) while the trigraph keeps at most L edges: the replay returns L within 3 GB
CHAIN = """
import numpy as np
def chain(L):
    E = np.array([(2 * i, 2 * i + 1) for i in range(L)])
    S = [(2 * i + 2, 2 * i) for i in range(L - 1)] + [(2 * L - 1, 2 * i + 1) for i in range(L - 1)]
    return 2 * L, E, np.array(S + [(2 * L - 2, 2 * L - 1)])
"""


def capped():   # the child's address space at 3 GB
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))


r = subprocess.run([sys.executable, "-c", CHAIN + "import uhps; print(uhps.twinwidth_of(*chain(30000)))"],
                   capture_output=True, text=True, timeout=600, preexec_fn=capped)
assert r.returncode == 0 and r.stdout.split() == ["30000"], ("wide replay", r.returncode, r.stdout[-200:],
                                                            r.stderr[-500:])
print("a wide sequence (width 30000, 2.68e9 arena entries churned) replayed in a 3 GB process")

print("ok: every test passed")

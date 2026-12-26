"""Moving a single conflict around an odd cycle keeps the last tie with one full copy."""
from pathlib import Path
import subprocess
import tempfile

import uhps


probe = r"""
#include <stdlib.h>
#include "population.c"
static size_t copied;
#define memcpy(d,s,n) (copied += (n), memcpy(d,s,n))
#include "colour.c"

int main(void) {
    enum { n = 101 };
    int off[n+1] = {0}, adj[2*n], col[n], best[n];
    double stats[8];
    for (int i = 0; i < n; i++) {
        off[i+1] = 2*i+2; adj[2*i] = (i+n-1)%n; adj[2*i+1] = (i+1)%n; col[i] = i%2;
    }
    long cost = uhps_colour_tabu(n, 2, off, adj, col, 500, 42, best, stats);
    return cost != 1 || stats[2] != 500 || memcmp(best, col, sizeof(col)) || copied > sizeof(col);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "probe"
    subprocess.run(["cc", "-O2", "-I", Path(uhps.__file__).parent / "native", "-x", "c", "-", "-lm", "-o", exe],
                   input=probe, text=True, check=True)
    subprocess.run([exe], check=True)

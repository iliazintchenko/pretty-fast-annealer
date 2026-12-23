"""A cumulative route fold can keep the best mixture that fits the fleet."""
from pathlib import Path
import subprocess
import tempfile

import pfa


probe = r"""
#include "pfa.c"

int main(void) {
    const double x[] = {10, -10, 1, -1, 9, -9, 2, -2, 0}, y[9] = {0};
    const int a[] = {8,0,1, 9,2,3, 10,4, 11,5, 12,6, 13,7};
    const int b[] = {8,0, 9,1, 10,2, 11,3, 12,4,5, 13,6,7};
    int child[14], taken, groups;
    double cost = route_gfold_cc(8, 6, x, y, 0, NULL, a, b, child, &taken, &groups,
                                 NULL, 0, NULL, NULL, NULL, 0);
    printf("fleet cost %g, groups %d, taken %d\n", cost, groups, taken);
    int ok = cost == 50 && groups == 4 && taken == 2;
    if (ok) {
        GSet g = route_blocks(8, 6, child);
        int seen = 0;
        double total = 0;
        for (int i = 0; i < g.nr; i++) {
            int c = g.seq[g.start[i]];
            ok &= g.len[i] == (fabs(x[c]) <= 2 ? 2 : 1);
            double at = 0, prev = 0;
            for (int j = 0; j < g.len[i]; j++) {
                c = g.seq[g.start[i] + j];
                seen |= 1 << c;
                at += fabs(x[c] - prev);
                total += at;
                prev = x[c];
            }
        }
        ok &= g.nr == 6 && seen == 255 && total == cost;
        gf_free(&g);
    }

    return !ok;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "probe"
    subprocess.run(["cc", "-O0", "-DTEST_SCALAR", "-ffp-contract=off", "-I", Path(pfa.__file__).parent / "native",
                    "-x", "c", "-", "-lm", "-o", exe], input=probe, text=True, check=True)
    subprocess.run([exe], check=True)

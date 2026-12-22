"""Two reversed routes have the same undirected edges but different arrival costs."""
from pathlib import Path
import subprocess
import tempfile

import pfa

probe = r"""
#include "pfa.c"

int main(void) {
    const double x[] = {1, 10, -1, -10, 0}, y[5] = {0};
    const int a[] = {4, 0, 1, 5, 3, 2}, b[] = {4, 1, 0, 5, 2, 3};
    int child[6], taken, groups;
    double cost = route_gfold_cc(4, 2, x, y, 0, NULL, a, b, child, &taken, &groups,
                                 NULL, 0, NULL, NULL, NULL, 0);
    printf("arrival sum %g, groups %d, taken %d\n", cost, groups, taken);
    if (cost != 22 || groups != 2 || taken != 1) return 1;
    GSet routes = route_blocks(4, 2, child);
    int seen = 0;
    for (int i = 0; i < routes.nr; i++) {
        int *s = routes.seq + routes.start[i];
        if (routes.len[i] == 2 && s[1] == s[0] + 1) seen |= 1 << s[0];
    }
    gf_free(&routes);
    if (seen != ((1 << 0) | (1 << 2))) return 1;
    cost = route_gfold(4, 2, x, y, 0, NULL, a, b, child, &taken, &groups, NULL, 0, NULL, NULL, NULL, 0);
    if (cost != 40 || groups || taken) return 1;

    // Moving the last customer to the front loses, but reversing the route wins.
    const double line[] = {10, 9, -8, -9, 0}, tw[15] = {0};
    const int dem[] = {1, 1, 1, 1};
    LS_cc s;
    ls_open_cc(&s, 4, 1, line, y, 0, dem, 4, 1, 0, NULL, NULL, NULL, tw, 1, NULL, 0);
    ls_insert_cc(&s.R[0], 0, (int[]){1, 2, 3, 4}, 4);
    ls_update_cc(&s, 0);
    int moved = ls_try_cc(&s, 4, 0, -1);
    printf("reversed route %g\n", s.R[0].warp);
    int ok = moved && s.R[0].warp == 74 && s.R[0].seq[0] == 4;
    ls_close_cc(&s);
    return !ok;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "probe"
    subprocess.run(["cc", "-O0", "-DTEST_SCALAR", "-ffp-contract=off", "-I", Path(pfa.__file__).parent / "native",
                    "-x", "c", "-", "-lm", "-o", exe], input=probe, text=True, check=True)
    subprocess.run([exe], check=True)

"""Two reversed routes have the same undirected edges but different arrival costs."""
from pathlib import Path
import subprocess
import tempfile

import uhps

probe = r"""
#include "uhps.c"

int main(void) {
    const double x[] = {1, 10, -1, -10, 0}, y[5] = {0};
    const int a[] = {4, 0, 1, 5, 3, 2}, b[] = {4, 1, 0, 5, 2, 3};
    int child[6], taken, groups;
    RouteModel m = {{4, 2, .directed=1}, x, y, .arrivals=1};
    PopSlot out[2];
    PopBlocks donor = route_read(&m, b);
    double cost = route_gfold(&m, a, &donor, out, child, &taken, &groups);
    gf_free(&donor);
    printf("arrival sum %g, groups %d, taken %d\n", cost, groups, taken);
    if (cost != 22 || groups != 2 || taken != 1 || memcmp(child, (int[]){0,1,4,2,3,5}, sizeof child)) return 1;
    m.arrivals = 0;
    donor = route_read(&m, b);
    cost = route_gfold(&m, a, &donor, out, child, &taken, &groups);
    if (cost != 40 || groups != 2 || taken) return 1;
    m.blocks.directed = 0;
    cost = route_gfold(&m, a, &donor, out, child, &taken, &groups);
    gf_free(&donor);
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
    subprocess.run(["cc", "-O0", "-DTEST_SCALAR", "-ffp-contract=off", "-I", Path(uhps.__file__).parent / "native",
                    "-x", "c", "-", "-lm", "-o", exe], input=probe, text=True, check=True)
    subprocess.run([exe], check=True)

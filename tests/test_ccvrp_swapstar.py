"""A SWAP* exchange can repair overload at the expense of later arrivals."""
from pathlib import Path
import subprocess
import tempfile

import uhps


probe = r"""
#include "uhps.c"

int main(void) {
    const double x[] = {0, -1, 1, 0}, y[4] = {0}, tw[12] = {0};
    const int dem[] = {2, 1, 1};
    LS_cc s;
    Ins3_cc a[2], b[1];
    ls_open_cc(&s, 3, 2, x, y, 0, dem, 2, 3, 0, NULL, NULL, NULL, tw, 1, NULL, 0);
    ls_insert_cc(&s.R[0], 0, (int[]){1, 2}, 2);
    ls_insert_cc(&s.R[1], 0, (int[]){3}, 1);
    ls_update_cc(&s, 0);
    ls_update_cc(&s, 1);
    int moved = ls_swapstar_pair_cc(&s, 0, 1, a, b);
    double arrival = s.R[0].warp + s.R[1].warp;
    double penalty = ls_pen_cc(&s, s.R[0].load) + ls_pen_cc(&s, s.R[1].load);
    printf("SWAP* moved %d, arrivals %g, penalty %g\n", moved, arrival, penalty);
    ls_close_cc(&s);
    return !moved || arrival != 4 || penalty != 0;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "probe"
    subprocess.run(["cc", "-O0", "-DTEST_SCALAR", "-ffp-contract=off", "-I", Path(uhps.__file__).parent / "native",
                    "-x", "c", "-", "-lm", "-o", exe], input=probe, text=True, check=True)
    subprocess.run([exe], check=True)

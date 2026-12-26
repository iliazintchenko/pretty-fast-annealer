"""Whole-route crossover respects slot count, ownership and aggregate limits."""
from pathlib import Path
import subprocess
import tempfile

import uhps


probe = r"""
#include "uhps.c"

static void check(RouteModel m, const int *a, const int *b, double price, int groups, int taken, const int *want) {
    int child[14], n, k;
    PopBlocks donor = route_read(&m, b);
    PopSlot out[6];
    double cost = route_gfold(&m, a, &donor, out, child, &k, &n);
    gf_free(&donor);
    printf("fleet cost %g, groups %d, taken %d\n", cost, n, k);
    if (cost != price || n != groups || k != taken) exit(1);
    if (want && memcmp(child, want, sizeof(int) * (m.blocks.n + m.blocks.m))) exit(1);
}

int main(void) {
    // Keep the more profitable split by joining the cheaper pair.
    const double x[] = {10, -10, 1, -1, 9, -9, 2, -2, 0}, y[10] = {0};
    const int a[] = {8,0,1, 9,2,3, 10,4, 11,5, 12,6, 13,7};
    const int b[] = {8,0, 9,1, 10,2, 11,3, 12,4,5, 13,6,7};
    check((RouteModel){{8,6,1,1u<<20}, x,y,.arrivals=1}, a,b, 50,4,2, (int[]){2,3,8, 4,9, 5,10, 0,11, 1,12, 6,7,13});

    // The two cheaper blocks both want slot zero. A spare must belong to its owner.
    const double z[] = {10,11,-10,-11,0,0,0,0}, service[] = {0,1,1,1,1};
    const int c[] = {4,0,1,5,6,2,7,3}, d[] = {4,2,3,5,6,0,7,1}, want[] = {4,0,1,5,2,3,6,7};
    int owner[] = {0,1,1,1};
    RouteModel m = {{4,4,.owner=owner}, z,y};
    check(m, c,d, 64,2,0, NULL);
    owner[1] = 0;
    check(m, c,d, 44,2,1, want);
    m.fee = (double[]){3,3,5,5}; m.rate = (double[]){1,1,2,2};
    check(m, c,d, 50,2,1, want);
    m.groups = 2; m.blocks.fits = route_fits;
    m.depot = owner; m.capacity = (int[]){3,3}; m.demand = (int[]){1,1,1,1};
    check(m, c,d, 119,2,0, NULL);
    m = (RouteModel){{4,4,.owner=owner,.begin=(int[]){0,2,4},.fits=route_fits}, z,y,
                     .groups=2,.service=service,.duration=47};
    check(m, c,d, 64,2,0, NULL);
    m.duration = 48;
    check(m, c,d, 44,2,1, want);

    // Moving the first conflicting block immediately would steal the next block's slot.
    const double line[] = {5,1,-1,10,-2,0,0,0,0,0};
    const int e[] = {6,0,7,1,2,8,3,4,9,5}, f[] = {6,1,3,7,2,4,8,5,9,0};
    m = (RouteModel){{6,4,.owner=(int[]){0,0,0,0}}, line,y};
    check(m, e,f, 34,1,1, (int[]){6,0,9,5,8,1,3,7,2,4});
    m.blocks.begin = (int[]){0,4};
    check(m, e,f, 34,1,1, (int[]){6,0,7,1,3,8,2,4,9,5});
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "probe"
    subprocess.run(["cc", "-O0", "-DTEST_SCALAR", "-ffp-contract=off", "-I", Path(uhps.__file__).parent / "native",
                    "-x", "c", "-", "-lm", "-o", exe], input=probe, text=True, check=True)
    subprocess.run([exe], check=True)

"""A child with an unfinished LP has no cutoff proof, even with a negative incumbent."""
from native import run_c


probe = r"""
#include <stdio.h>
#include "uhps.c"

int main(void) {
    int rb[] = {0, 2}, rc[] = {0, 1};
    double a[] = {1, 1}, b[] = {.5}, c[] = {-2, -1}, lo[] = {0, 0}, up[] = {1, 1}, inc[] = {0, .5};
    uint8_t integer[] = {1, 0};
    Mtree *t = mt_new(2, 1, rb, rc, a, b, b, c, lo, up, integer, -.5, inc, 1e-6, 0, 0, MT_TREE);
    Mt *l = t->L;
    double z, capped[2], failed[2];
    if (mt_lp(t, 0, &z)) return 1;
    MtSave s = {(int32_t[1]){0}, (int32_t[3]){0}, (uint8_t[3]){0}, (double[1]){0}, (double[3]){0}, (double[1]){0}};
    ms_take(l, &s);
    if (mt_sb(t, &s, 0, .5, z, 1, 0, capped)) return 2;
    l->cv[1] = 1.01;   // force a disagreement between the pivot row and the entering column
    if (mt_sb(t, &s, 0, .5, z, 10, 0, failed)) return 3;
    mt_del(t);
    printf("probe gains (down, up) capped %g %g, failed %g %g\n", capped[0], capped[1], failed[0], failed[1]);
    return capped[0] != -1 || failed[0] != -1 || !isinf(capped[1]) || !isinf(failed[1]);
}
"""
run_c(probe, "-O0", "-DTEST_SCALAR")

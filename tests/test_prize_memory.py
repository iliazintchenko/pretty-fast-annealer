"""Measure prize workspace separately from the shared route kernel on a fleet of singleton routes."""
from pathlib import Path
import subprocess
import tempfile

import uhps


probe = r"""
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static size_t largest;
static size_t count_bytes(const char *file, size_t n) {
    if (strstr(file, "route_prize.c") && n > largest) largest = n;
    return n;
}
#define UHPS_NO_HUGE
#define malloc(n) malloc(count_bytes(__FILE__, n))
#define calloc(k,n) calloc(1, count_bytes(__FILE__, (size_t)(k) * (n)))
#include "uhps.c"

int main(void) {
    enum { nc = 129, m = 151, n = nc + m + 2 };
    double x[nc+1] = {0}, tw[3*(nc+1)] = {0}, prize[nc+1] = {0}, D[(nc+1)*(nc+1)] = {0};
    double par[9] = {0}, st[4] = {2}, ist[4] = {0,0,0,INFINITY}, cost = INFINITY;
    int nn[nc+1] = {0}, cur[n] = {-1}, pool[n], child[n], cnt[2] = {0};
    tw[1] = 1;
    for (int i = 0; i < nc; i++) {
        tw[3*i + 4] = tw[3*i + 5] = prize[i] = 1;   // one service fills a route
        nn[i] = (i + 1) % nc;
    }
    uhps_top_loop(nc,m,x,x,1,nn,nn,1,1,0,1,pool,&cost,cnt,D,NULL,tw,prize,par,st,prize,child);
    size_t split = largest; largest = 0;
    uhps_top_ils(nc,m,x,x,1,nn,5,1,1,cur,1,pool,&cost,cnt,D,tw,prize,par,st,ist);
    size_t ils = largest; largest = 0;
    double c = uhps_top_cross(nc,m,x,x,1,nn,D,tw,prize,par,st,cur,pool,1,1,pool,&cost,cnt,child);
    printf("Largest prize allocations in bytes: split %zu, ILS %zu, crossover %zu\n", split, ils, largest);
    return cost != 0 || ist[3] != 0 || c != 0 || split > 64*n || ils > 64*n || largest > 64*n;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "probe"
    subprocess.run(["cc", "-O0", "-DTEST_SCALAR", "-ffp-contract=off", "-I", Path(uhps.__file__).parent / "native",
                    "-x", "c", "-", "-lm", "-o", exe], input=probe, text=True, check=True)
    subprocess.run([exe], check=True)

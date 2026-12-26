"""Ties, identity and eligibility across the shared population policies."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import uhps
from uhps._anneal.loop import _Elite


# A duplicate stays out even with vacancies or a better reported cost. In a full
# pool an offer must beat the worst, but can replace a nearer member on a tie.
for dtype in (np.uint8, np.int32):
    pool = _Elite(3, np.random.default_rng(55))
    a, b, c, x = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=dtype)
    assert pool.parent() is None
    pool.offer(1, a)
    pool.offer(0, a.copy())
    pool.offer(3, b)
    assert pool.pair(4) is None and len(pool.members) == 2
    pool.offer(4, c)
    parents = pool.pair(4)
    assert parents[0][0] != parents[1][0]
    pool.offer(4, x)
    assert pool.members[1][1] is b
    pool.offer(3, x)
    assert pool.members[1][1] is x and pool.members[2][1] is c
    assert all(state is not x for _, state in parents)

probe = r"""
#include <stdlib.h>
#include <assert.h>
#include "population.c"

int main(void) {
    // A payload follows the winner of an exact tie. Equal starts in different modes survive.
    long v = (1L << 54);
    for (int first = 0; first <= 2; first += 2) {
        long cost[] = {v + 1, v, v, v};
        int start[] = {0, 1, 1, 1}, mode[] = {0, 0, 0, 1}, tag[] = {0, 1, 2, 3};
        PopColumn fields[] = {{start, sizeof(int)}, {mode, sizeof(int)}, {tag, sizeof(int)}};
        int n = pop_survive(4, 4, first, (PopColumn){cost, sizeof(long)}, fields, 2, 3);
        assert(n == 3 && cost[2] == v + 1 && tag[0] == (first ? 2 : 1) && tag[1] == 3 && tag[2] == 0);
    }
    // Missing parents consume no draws. Sampling with replacement keeps both draws.
    uint64_t s = 5, ref = s;
    PopPair p = pop_parents(&s, 0, rng_mod, 1, NULL);
    assert(p.a == -1 && p.b == -1 && s == ref);
    p = pop_parents(&s, 1, rng_mod, 0, NULL);
    rng_next(&ref); rng_next(&ref);
    assert(p.a == 0 && p.b == 0 && s == ref);
    p = pop_parents(&s, 1, rng_mod, 1, (double[]){1});
    rng_next(&ref); rng_next(&ref);
    assert(p.a == 0 && p.b == -1 && s == ref);

    // In a cost-only pool a tie on cost alone is not a duplicate. Evict the first worst.
    unsigned char x[] = {7, 8, 9}, rows[2];
    double costs[] = {INFINITY, INFINITY};
    Population pool = {.cap=2, .width=1, .rows=rows, .cost=costs};
    pop_offer(&pool, x, 5); pop_offer(&pool, x, 5);
    assert(pool.held == 1);
    pop_offer(&pool, x + 1, 5); pop_offer(&pool, x + 2, 5);
    assert(pool.held == 2 && rows[0] == 7 && rows[1] == 8);
    pop_offer(&pool, x + 2, 4);
    assert(rows[0] == 9 && rows[1] == 8);

    // A penalised member can join a tournament only after the first feasible arrival.
    int j, k, credit[4] = {0};
    double excess[] = {0, 3}, penalised[] = {INFINITY, 1};
    Population other = {.cap=2, .cost=penalised, .ex=excess};
    pool.cnt = credit; pool.used = malloc(2);
    pool.held = 0; costs[0] = costs[1] = INFINITY;
    assert(!pop_start(&pool, &other, 2, 0, &s, &j, &k) && j == -1 && k == -1 && s == ref);
    pop_offer(&pool, x, 8);
    assert(pop_start(&pool, &other, 2, 0, &s, &j, &k) == 1);
    assert(j != k && j + k == 3 && pool.score[3] == 7);
    pop_offer(&pool, x + 1, 6);
    assert(pop_finish(&pool, j, k) && credit[0] == 1 && credit[1] == 1);
    pop_close(&pool);

    // An unchanged mean counts even across intervening improvements.
    int still = 0;
    double mean = 0;
    long values[] = {2, 4};
    assert(!pop_renew(values, 2, &mean, &still, 1));
    assert(!pop_renew(values, 2, &mean, &still, 1));
    values[1] = 2;
    assert(!pop_renew(values, 2, &mean, &still, 1));
    assert(pop_renew(values, 2, &mean, &still, 1) && !still && mean == 2);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "population"
    subprocess.run(["cc", "-O2", "-ffp-contract=off", "-I", Path(uhps.__file__).parent / "native",
                    "-x", "c", "-", "-lm", "-o", exe], input=probe, text=True, check=True)
    subprocess.run([exe], check=True)
print("population ties, identity, parent eligibility and renewal passed")

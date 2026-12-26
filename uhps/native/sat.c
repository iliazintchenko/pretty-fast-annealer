// What the Max-SAT local search (maxsat.c), the conflict-driven search and its preprocessing (cd.c, cd_elim.c,
// cd_xor.c) and their loop (maxsat_loop.c) share: the process-CPU poll, a sort that polls it, the work clock both
// searches charge, an array's growth, and a literal's truth (a literal is 2v + negated).
#ifndef UHPS_SAT_C
#define UHPS_SAT_C
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

// whether the CPU deadline (0: none) has passed, read every 4096th step i
static inline int cpu_poll(double deadline, uint64_t i) {
    return deadline && !(i & 4095) && cpu_now() >= deadline;
}

// A large sort can consume the whole deadline. Sort short runs and poll while merging them. 0 when the deadline passed.
static int sort_polled(void *a, size_t n, size_t width, int (*cmp)(const void *, const void *), double deadline) {
    if (!deadline) { qsort(a, n, width, cmp); return 1; }
    size_t run = 4096;
    uint8_t *src = a;
    for (size_t i = 0; i < n; i += run) {
        if (cpu_now() >= deadline) return 0;
        qsort(src + i * width, n - i < run ? n - i : run, width, cmp);
    }
    if (n <= run) return 1;
    uint8_t *tmp = malloc(n * width), *dst = tmp;
    for (; run < n; run *= 2) {
        for (size_t base = 0; base < n; base += 2 * run) {
            size_t i = base, j = base + run, mid = j, end = j + run < n ? j + run : n;
            for (size_t k = base; k < end; k++) {
                if (cpu_poll(deadline, k)) { free(tmp); return 0; }
                size_t from = j >= end || (i < mid && cmp(src + i * width, src + j * width) <= 0) ? i++ : j++;
                memcpy(dst + k * width, src + from * width, width);
            }
        }
        uint8_t *swap = src; src = dst; dst = swap;
    }
    if (src != a) memcpy(a, src, n * width);
    free(tmp);
    return 1;
}

// Both searches charge the same clock. Their own counts still determine slice ends and the work breakdown.
typedef struct { WorkLimit limit; uint64_t work; } SatClock;
static inline void sat_charge(SatClock *clock, uint64_t *count, uint64_t cost) {
    if (clock) WORK_ADD(clock, cost);
    *count += cost;
}

// array p of capacity cap holds at least need elements: grown to 2 need + 2 when it does not
#define GROW(p, cap, need) do { if ((uint64_t)(need) > (uint64_t)(cap)) { (cap) = 2 * (need) + 2; \
    (p) = realloc((p), (size_t)(cap) * sizeof *(p)); assert(p); } } while (0)

// literal l (2v + negated) holds under the assignment x (0/1 per variable)
static inline int lit_true(const uint8_t *x, int32_t l) { return x[l >> 1] != (l & 1); }
#endif

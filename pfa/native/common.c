// The generator and the clock every class shares, once (included by each file that uses them).
#ifndef PFA_COMMON_C
#define PFA_COMMON_C
#include <stdint.h>
#include <time.h>

// xorshift64*: the state steps and the output is the state times the multiplier
static inline uint64_t rng_next(uint64_t *s) { *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27; return *s * 2685821657736338717ULL; }
static inline int rng_below(uint64_t *s, int n) { return (int)(((rng_next(s) >> 32) * (uint64_t)n) >> 32); }   // in [0, n)
static inline int rng_mod(uint64_t *s, int n) { return (int)((rng_next(s) >> 33) % (uint64_t)n); }   // in [0, n), by modulo
// splitmix64: the state steps by the golden gamma and the output is mixed
static inline uint64_t split_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double rng_unit(uint64_t *s) { return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }   // in [0, 1)
static inline void rng_shuffle(uint64_t *s, int *a, int n) { for (int i = n - 1; i > 0; i--) { int j = rng_below(s, i + 1), t = a[i]; a[i] = a[j]; a[j] = t; } }   // Fisher-Yates
static inline int uf_find(int *p, int x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }   // union-find root, path halving
// The work clocks' unit: memory traffic in sixteenths of a 64-byte line. A value read or written in the order of an
// array is its part of a line (MEM_SEQ for 4 bytes, MEM_SEQ8 for 8), a value at a computed index is a whole line
// (MEM_LINE).
#define MEM_SEQ 1ULL
#define MEM_SEQ8 2ULL
#define MEM_LINE 16ULL
static double wall_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }   // seconds
static inline double cpu_now(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }   // process CPU seconds
#endif

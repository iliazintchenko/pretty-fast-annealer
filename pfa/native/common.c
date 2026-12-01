// The generator and the clock every class shares, once (included by each file that uses them).
#ifndef PFA_COMMON_C
#define PFA_COMMON_C
#include <stdint.h>
#include <time.h>

// xorshift64*: the state steps and the output is the state times the multiplier
static inline uint64_t rng_next(uint64_t *s) { *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27; return *s * 2685821657736338717ULL; }
static inline int rng_below(uint64_t *s, int n) { return (int)(((rng_next(s) >> 32) * (uint64_t)n) >> 32); }   // in [0, n)
static double wall_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }   // seconds
#endif

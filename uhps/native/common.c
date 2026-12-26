// Shared generator, exact sums, incumbents and clocks, once (included by each file that uses them).
#ifndef UHPS_COMMON_C
#define UHPS_COMMON_C
#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// malloc, calloc and realloc that abort when the memory is not there (a request of zero bytes may return NULL)
static inline void *xmalloc(size_t n) { void *p = malloc(n); if (!p && n) abort(); return p; }
static inline void *xcalloc(size_t k, size_t n) { void *p = calloc(k, n); if (!p && k && n) abort(); return p; }
static inline void *xrealloc(void *q, size_t n) { void *p = realloc(q, n); if (!p && n) abort(); return p; }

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
// Locate a draw in a row of masses. Leave its offset within the winner for
// nested draws. Rounding past the total falls back to the last positive mass.
static inline int rng_interval(const double *w, int n, double *r) {
    int last = 0;
    for (int i = 0; i < n; i++) {
        if (w[i] > 0) last = i;
        if (*r < w[i]) return i;
        *r -= w[i];
    }
    *r = 0;
    return last;
}
static inline void rng_shuffle(uint64_t *s, int *a, int n) { for (int i = n - 1; i > 0; i--) { int j = rng_below(s, i + 1), t = a[i]; a[i] = a[j]; a[j] = t; } }   // Fisher-Yates
static inline int uf_find(int *p, int x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }   // union-find root, path halving
// The d-th of up to cap entries read from a list of n: a consecutive run from the drawn offset o when n <= cap, else an
// independent draw each time.
static inline int draw_at(const int *list, int n, int cap, int o, int d, uint64_t *rng) {
    return list[n <= cap ? (o + d) % n : (int)(split_next(rng) % (uint64_t)n)];
}

// Binary heaps. The ordering expression compares a with b. Track records the slot
// of each placed entry x. Charging a test separately from a shift lets a caller
// count failed comparisons or prepaid moves. The heapq policy prefers the right
// child on ties and always descends to a leaf before sifting back up.
enum { HEAP_LIFT, HEAP_STOP, HEAP_DESCEND, HEAP_SHIFT };
#define HEAP_FREE(ctx, event) ((void)0)
#define HEAP_SIFTS(P, T, I, C, Before, Track, Charge, Heapq) \
static inline int P##before(C ctx, T a, T b) { return (Before); } \
static inline void P##store(C ctx, T *h, I i, T x) { h[i] = x; Track; } \
static inline void P##rise(C ctx, T *h, I i, T x) { \
    while (i > 0) { \
        I p = (i - 1) / 2; \
        int lift = P##before(ctx, x, h[p]); \
        Charge(ctx, lift ? HEAP_LIFT : HEAP_STOP); \
        if (!lift) break; \
        P##store(ctx, h, i, h[p]); i = p; \
        Charge(ctx, HEAP_SHIFT); \
    } \
    P##store(ctx, h, i, x); \
} \
static inline void P##sift_down(C ctx, T *h, I n, I i, T x) { \
    while (i < n / 2) { \
        I c = 2 * i + 1; \
        Charge(ctx, HEAP_DESCEND); \
        if (c + 1 < n && (Heapq ? !P##before(ctx, h[c], h[c+1]) : P##before(ctx, h[c+1], h[c]))) c++; \
        if (!Heapq && !P##before(ctx, h[c], x)) break; \
        P##store(ctx, h, i, h[c]); i = c; \
        Charge(ctx, HEAP_SHIFT); \
    } \
    if (Heapq) P##rise(ctx, h, i, x); else P##store(ctx, h, i, x); \
} \
static inline T P##remove(C ctx, T *h, I *n) { \
    T top = h[0]; \
    if (--*n) P##sift_down(ctx, h, *n, 0, h[*n]); \
    return top; \
}

#define HEAP_FIXED(P, T, I, Before) \
HEAP_SIFTS(P, T, I, void *, Before, (void)0, HEAP_FREE, 0) \
static inline void P##push(T *h, I *n, T x) { P##rise(NULL, h, (*n)++, x); } \
static inline T P##pop(T *h, I *n) { return P##remove(NULL, h, n); }

#define HEAP_GROW(P, T, I, Before, Capacity, Heapq) \
HEAP_SIFTS(P, T, I, void *, Before, (void)0, HEAP_FREE, Heapq) \
static inline void P##push(T **h, I *n, I *cap, T x) { \
    if (*n == *cap) { *cap = (Capacity); *h = realloc(*h, sizeof(T) * *cap); if (!*h) abort(); } \
    P##rise(NULL, *h, (*n)++, x); \
} \
static inline T P##pop(T *h, I *n) { return P##remove(NULL, h, n); }

#define HEAP_INDEXED(P, T, I, C, Data, Size, Before, Track, Charge) \
HEAP_SIFTS(P, T, I, C, Before, Track, Charge, 0) \
static inline void P##up(C ctx, I i) { P##rise(ctx, Data, i, (Data)[i]); } \
static inline void P##down(C ctx, I i) { P##sift_down(ctx, Data, Size, i, (Data)[i]); }

// qsort comparators on a record's leading double, ascending and descending.
static int dbl_asc(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int dbl_desc(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x < y) - (x > y); }

// The transpose of a CSR matrix of `rows` rows over `cols` columns (off, idx, val): toff (cols + 1 offsets), tidx (each
// entry's row), tval (its value), src (each target entry's position in idx) and dst (each source entry's position in
// tidx). Filled row by row, so each target row lists its entries by ascending source row. Every output but toff, and
// val, may be NULL.
static void csr_transpose(int rows, int cols, const int *off, const int *idx, const double *val, int *toff, int *tidx,
                          double *tval, int *src, int *dst) {
    for (int c = 0; c <= cols; c++) toff[c] = 0;
    for (int q = off[0]; q < off[rows]; q++) toff[idx[q] + 1]++;
    for (int c = 0; c < cols; c++) toff[c + 1] += toff[c];
    int *fill = malloc(sizeof(int) * ((size_t)cols + 1));
    memcpy(fill, toff, sizeof(int) * (size_t)cols);
    for (int r = 0; r < rows; r++)
        for (int q = off[r]; q < off[r + 1]; q++) {
            int e = fill[idx[q]]++;
            if (tidx) tidx[e] = r;
            if (tval) tval[e] = val[q];
            if (src) src[e] = q;
            if (dst) dst[q] = e;
        }
    free(fill);
}

// Set the tie order before ranking, either by index or by a single shuffle.
static void order_init(int *a, int n, uint64_t *rng) {
    for (int i = 0; i < n; i++) a[i] = i;
    if (rng) rng_shuffle(rng, a, n);
}

// Join a pin to its row, keeping the first pin's root or the least root.
static inline void uf_pin(int *p, int row, int v, int least) {
    int a = uf_find(p, row), b = uf_find(p, v);
    if (least && b < a) p[a] = b; else p[b] = a;
}

// Flatten first. Negative labels at roots distinguish them from links until all columns have labels.
static int uf_number(int *p, int n) {
    int count = 0;
    for (int j = 0; j < n; j++) p[j] = uf_find(p, j);
    for (int j = 0; j < n; j++) if (p[j] == j) p[j] = ~(count++);
    for (int j = 0; j < n; j++) if (p[j] >= 0) p[j] = p[p[j]];
    for (int j = 0; j < n; j++) p[j] = ~p[j];
    return count;
}

// Rank by a long key or by one or two int keys, largest first unless ascending.
typedef struct { const long *key; const int *first, *second; int ascending; } OrderKeys;
static inline int order_before(OrderKeys k, int x, int y) {
    long a = k.key ? k.key[x] : k.first[x], b = k.key ? k.key[y] : k.first[y];
    if (a == b && k.second) { a = k.second[x]; b = k.second[y]; }
    return k.ascending ? a < b : a > b;
}

// Insert short runs in place. Merge larger ones stably by taking the left item on ties.
enum { ORDER_RUN = 16 };
static void order_sort(int *a, int n, OrderKeys k, int *tmp) {
    if (n <= ORDER_RUN) {
        for (int i = 1; i < n; i++) {
            int x = a[i], j = i;
            while (j && order_before(k, x, a[j - 1])) { a[j] = a[j - 1]; j--; }
            a[j] = x;
        }
        return;
    }
    int h = n / 2;
    order_sort(a, h, k, tmp); order_sort(a + h, n - h, k, tmp);
    if (!order_before(k, a[h], a[h - 1])) return;
    memcpy(tmp, a, sizeof(int) * h);
    int i = 0, j = h, p = 0;
    while (i < h) a[p++] = j < n && order_before(k, a[j], tmp[i]) ? a[j++] : tmp[i++];
}

static void order_rank(int *a, int n, OrderKeys k) {
    int *tmp = n > ORDER_RUN ? malloc(sizeof(int) * (n / 2)) : NULL;
    order_sort(a, n, k, tmp);
    free(tmp);
}

// qsort's comparison of two longs, ascending.
static int long_cmp(const void *a, const void *b) {
    long x = *(const long *)a, y = *(const long *)b;
    return (x > y) - (x < y);
}

// The next stamp of the counter *s whose stamps mark the n entries of a. Before the counter reaches INT_MAX the
// entries are cleared and it starts again at 1.
static inline int stamp_next(int *a, int *s, size_t n) {
    if (++*s == INT_MAX) { memset(a, 0, sizeof(int) * n); *s = 1; }
    return *s;
}

// Whether the process CPU time is at or past end (0: no deadline). The clock is read on every `every`-th call only
// (a power of two), the calls counted in *tick.
static inline double cpu_now(void);
static inline int cpu_late_every(double end, unsigned *tick, unsigned every) {
    return end > 0 && !(++*tick & (every - 1)) && cpu_now() >= end;
}

// The indices 0 .. n - 1 grouped by key (in 0 .. nkeys - 1; a negative key leaves its index out): off[c] .. off[c + 1]
// the place of key c's indices (off: nkeys + 1 entries) and, with items, those indices there in rising order.
static void bucket(int n, const int *key, int nkeys, int *off, int *items) {
    memset(off, 0, sizeof(int) * (nkeys + 1));
    for (int i = 0; i < n; i++) if (key[i] >= 0) off[key[i] + 1]++;
    for (int c = 0; c < nkeys; c++) off[c + 1] += off[c];
    if (!items) return;
    for (int i = 0; i < n; i++) if (key[i] >= 0) items[off[key[i]]++] = i;
    for (int c = nkeys; c > 0; c--) off[c] = off[c - 1];
    off[0] = 0;
}

// Sum binary64 terms exactly for a sign test. frexp's exponent is in [-1073,1024].
// Align the 53-bit signed significand to a bin of 40 exponents. Even 2^32 terms
// in one bin need at most 53 + 39 + 32 = 124 magnitude bits before carrying.
typedef __int128 ExactSum[53];
static void exact_add(ExactSum s, double a) {
    int e;
    double f = frexp(a, &e);
    e += 1073;
    s[e / 40] += (__int128)ldexp(f, 53) * (INT64_C(1) << (e % 40));
}

static int exact_negative(const ExactSum s) {
    // Arithmetic right shifts round down, preserving the sign even for a tiny negative gap.
    __int128 carry = 0;
    for (int i = 0; i < 53; i++) carry = (carry + s[i]) >> 40;
    return carry < 0;
}

// Minimise hard violations (zero feasible), then an exact objective. Supply the secondary
// preference on ties in its own units and precision, e.g. signed slack or travel with a tolerance.
typedef struct { long hard, primary; } Rank;
static inline int inc_compare(long hard, __int128 value, long best_hard, __int128 best, int wins_tie) {
    if (hard != best_hard) return hard < best_hard;
    return value != best ? value < best : wins_tie;
}
static inline int inc_better(Rank x, Rank best, int wins_tie) {
    return inc_compare(x.hard, x.primary, best.hard, best.primary, wins_tie);
}

// A pool evaluated in Python. Equal records retain the earlier member.
int uhps_inc_best(int n, const int *hard, const int64_t *primary, const double *secondary) {
    if (n <= 0) return -1;
    int b = 0;
    for (int i = 1; i < n; i++)
        if (inc_better((Rank){hard[i], primary[i]}, (Rank){hard[b], primary[b]}, secondary[i] < secondary[b])) b = i;
    return b;
}

// A feasible-only record with no secondary. The caller saves the state on a strict improvement.
static inline int inc_lower(int feasible, long value, long *best) {
    if (!inc_better((Rank){!feasible, value}, (Rank){0, *best}, 0)) return 0;
    *best = value;
    return 1;
}

// Steer each move penalty by its own feasible share and bounds, independently of the saved rank.
static inline double inc_steer(double price, double share, double target, double lo, double hi) {
    if (share < target - 0.05) return fmin(price * 1.2, hi);
    if (share > target + 0.05) return fmax(price * 0.85, lo);
    return price;
}

// Draw once for the whole repair. Recheck violations and any deadline before each higher price.
#define PENALTY_REPAIRS(f, extra, needed, admit) \
    for (double f = 10, f##_left = (extra); f##_left >= 0 && (needed) && (f > 10 || (admit)); --f##_left, f *= 10)

// The work clocks' unit: memory traffic in sixteenths of a 64-byte line. A value read or written in the order of an
// array is its part of a line (MEM_SEQ for 4 bytes, MEM_SEQ8 for 8), a value at a computed index is a whole line
// (MEM_LINE).
#define MEM_SEQ 1ULL
#define MEM_SEQ8 2ULL
#define MEM_LINE 16ULL
static double wall_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }   // seconds
static inline double cpu_now(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }   // process CPU seconds
// The enclosing solve's absolute process CPU limit, inherited by nested searches on this thread, and the current
// walk's or level's (uhps_swap_deadline); 0: none. cpu_end() is the earlier of the two, cpu_expired() whether it passed.
static _Thread_local double cpu_deadline, walk_deadline;
void uhps_cpu_deadline(double end) { cpu_deadline = end; }
void uhps_swap_deadline(double end) { walk_deadline = end; }
static inline double cpu_end(void) {
    return cpu_deadline > 0 && !(walk_deadline > 0 && walk_deadline < cpu_deadline) ? cpu_deadline : walk_deadline;
}
static inline int cpu_expired(void) { const double end = cpu_end(); return end > 0 && cpu_now() >= end; }
// A nominal slice can take longer than the time left. Check the clock at work boundaries inside it.
typedef struct { double end; uint64_t tick; } WorkClock;
static inline int work_late(WorkClock *clock, uint64_t work) {
    if (!clock->end || work < clock->tick) return 0;
    if (cpu_now() >= clock->end) return 1;
    clock->tick = work + 65536;
    return 0;
}

// The step of a linear beta ramp from b0 to b1 over n steps, b1 at the last; 0 for a call of one step (or none).
static inline double beta_step(double b0, double b1, long n) { return n > 1 ? (b1 - b0) / (double)(n - 1) : 0.0; }

// Soft tabu penalties expire in FIFO order for a fixed tenure. With tenure -c, draw
// c + 1 .. c + 10 independently of move selection. At most ten moves can expire together.
typedef struct { int n, var[10]; long step[10]; } Releases;
typedef struct {
    double *pen;
    long *last;
    int *fifo, size;
    Releases *wheel;
    uint64_t rng;
} SoftTabu;

static SoftTabu soft_tabu(int n, int tenure, uint64_t seed) {
    SoftTabu a = {.pen = calloc(n, sizeof(double)), .size = tenure < 0 ? 11 - tenure : tenure,
                  .rng = (seed ^ 0x9E3779B97F4A7C15ULL) | 1};
    if (tenure) a.last = malloc(sizeof(long) * n);
    if (tenure > 0) a.fifo = malloc(sizeof(int) * tenure);
    if (tenure < 0) a.wheel = calloc(a.size, sizeof(Releases));
    return a;
}

static void soft_free(SoftTabu *a) {
    free(a->pen); free(a->last); free(a->fifo); free(a->wheel);
}

// A move expires only if its variable has not moved again. Check before recording
// this step so a variable moved on its expiry step is refreshed in the same order.
static inline int soft_fifo(SoftTabu *a, long t, int i) {
    int at = t % a->size, j = t < a->size ? -1 : a->fifo[at];
    if (j >= 0 && a->last[j] != t - a->size) j = -1;
    a->fifo[at] = i; a->last[i] = t;
    return j;
}

// Only a binary variable stores its penalty in a field. Other values read it separately.
static inline void soft_release(SoftTabu *a, int j, int field, double *F, const float *s) {
    if (field >= 0) F[field] += s[field] * a->pen[j];
    a->pen[j] = 0.0;
}

// Keep the minimum of each half of an anneal. Delay saving a state during a descent.
// Sparse edits supply a list of changed positions so a save costs at most one copy per edit.
typedef struct {
    double low, *first;
    long steps, count;
    int n, width, *moved, pending;
    const unsigned char *state;
    unsigned char *saved, *late;
} Halves;

static inline Halves halves(long steps, int n, int width, const void *state, void *saved, void *late,
                            double *first, int *moved) {
    return (Halves){.low = *first, .first = first, .steps = steps, .n = n, .width = width,
                    .moved = moved, .state = state, .saved = saved, .late = late};
}

static inline void half_save(Halves *h) {
    if (!h->moved || h->count > h->n) memcpy(h->saved, h->state, (size_t)h->n * h->width);
    else for (long k = 0; k < h->count; k++) {
        size_t at = (size_t)h->moved[k] * h->width;
        memcpy(h->saved + at, h->state + at, h->width);
    }
    h->pending = h->count = 0;
}

static inline void half_mark(Halves *h, long step, double energy) {
    if (step != h->steps / 2) return;
    if (h->pending) half_save(h);
    *h->first = h->low;
    h->low = energy;
    h->saved = h->late;
    h->pending = 1;
    if (h->moved) { h->count = h->n + 1L; half_save(h); }   // base for incremental copies
}

static inline double half_move(Halves *h, double energy, double delta) {
    if (h->pending && delta >= 0) half_save(h);
    energy += delta;
    if (energy < h->low) { h->low = energy; h->pending = 1; }
    return energy;
}

static inline void half_changed(Halves *h, int i) {
    if (h->count < h->n) h->moved[h->count] = i;
    h->count++;
}

// Repeat the first minimum only for walks that can stop before marking the midpoint.
// A draw refused after that mark has already seeded the second half.
typedef enum { HALF_REPEAT, HALF_ABSENT } HalfEnd;
static inline double half_finish(Halves *h, long done, HalfEnd end) {
    if (h->pending) half_save(h);
    if (done < h->steps / 2 || (end == HALF_REPEAT && done == h->steps / 2)) {
        *h->first = h->low;
        if (end == HALF_ABSENT) return HUGE_VAL;
        if (h->late != h->saved) memcpy(h->late, h->saved, (size_t)h->n * h->width);
    }
    return h->low;
}

// The run's end in a loop's slice: what is left of the budget in counted work, set by uhps_cap before the slice (-1:
// none) and lowered by what each kernel call of the slice counts (cap_close). A kernel makes no step whose most work
// would pass it: cap_fits() is false then, the refusal is counted (uhps_cap_refused) and the call returns at once. While
// the run holds no state (bare), a walk's own first state is made whatever the end (cap_start_fits), as the run's first.
// Per thread: runs in two threads keep their own end, and a run's restore of its caller's end reaches no other run.
static _Thread_local long cap_left = -1, cap_refused = 0;
static _Thread_local int cap_bare = 0;
void uhps_cap(long left, int bare) { cap_left = left; cap_bare = bare; }
long uhps_cap_get(void) { return cap_left; }
int uhps_cap_bare(void) { return cap_bare; }
long uhps_cap_refused(void) { return cap_refused; }
static inline long cap_open(long work) { return cap_left < 0 || work > LONG_MAX - cap_left ? LONG_MAX : work + cap_left; }   // the count a call may reach
static inline void cap_close(long counted) { if (cap_left >= 0) cap_left = counted < cap_left ? cap_left - counted : 0; }
static inline int cap_fits(long work, long cost, long end) { if (cost <= end - work) return 1; cap_refused++; return 0; }   // `cost` more fits under end
// A refused part ends the attempt. Later checks in the same call cannot spend more work.
static inline int cap_try(long work, long cost, long end, int *capped) {
    if (!*capped && !cap_fits(work, cost, end)) *capped = 1;
    return !*capped;
}
// A deadline also ends the attempt, without counting a work refusal.
static inline int cap_try_clock(WorkClock *clock, uint64_t work, long cost, long end, int *capped) {
    if (!*capped && work_late(clock, work)) *capped = 1;
    return cap_try((long)work, cost, end, capped);
}
// A counted kernel call on a walk u with a long work count, an end field and a capped flag: CAP_OPEN sets the end the
// call may reach (LONG_MAX, no cap, while on is 0) and clears capped; CAP_CLOSE, in the same block, charges the cap
// what the call counted.
#define CAP_OPEN(u, field, on) long w0_ = (u)->work; (u)->field = (on) ? cap_open((u)->work) : LONG_MAX; (u)->capped = 0
#define CAP_CLOSE(u, field, on) do { if (on) cap_close((u)->work - w0_); (u)->field = LONG_MAX; (u)->capped = 0; } while (0)

static inline int cap_start_fits(long work, long cost, long end) { return cap_bare || cap_fits(work, cost, end); }   // a walk's first state
// the same for a move's work counted in Python (drive.py's _cap_fits, _cap_count)
int uhps_cap_fits(long cost) { return cap_fits(0, cost, cap_left < 0 ? LONG_MAX : cap_left); }
void uhps_cap_count(long counted) { cap_close(counted); }
void uhps_cap_refuse(void) { cap_refused++; }

// A variable-cost search can stop deep inside a move if its scratch space belongs to the walk and
// its saved solution stays intact. Only the last slice can jump. Discard the unfinished walk afterwards.
typedef struct { jmp_buf stop; uint64_t end; } WorkLimit;
static inline void work_check(WorkLimit *limit, uint64_t work, uint64_t cost) {
    if (limit->end && (work > limit->end || cost > limit->end - work)) longjmp(limit->stop, 1);
}

// Keep the jump target in the calling frame. On refusal, charge the work completed before the jump.
#define WORK_SLICE(walk, call) do { \
    const uint64_t before_ = (walk)->work; \
    (walk)->limit.end = cap_open((long)before_); \
    if (setjmp((walk)->limit.stop)) uhps_cap_refuse(); \
    else call; \
    cap_close((long)((walk)->work - before_)); \
} while (0)

#define WORK_ADD(walk, units) do { \
    uint64_t charge_ = (units); \
    work_check(&(walk)->limit, (walk)->work, charge_); \
    (walk)->work += charge_; \
} while (0)
#endif

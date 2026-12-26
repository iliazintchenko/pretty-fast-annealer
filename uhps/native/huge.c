// Large arrays on huge pages (Linux; nothing elsewhere). A search over a formula or a matrix larger than the cache
// reads its arrays at random, and with pages of 4 KiB most of those reads miss the translation cache as well as the
// data cache: the page walk is a second miss per read. Pages of 2 MiB cover 512 times the memory per entry. The
// kernel gives them to a range only when asked (transparent huge pages in their "madvise" setting, the usual one),
// so every allocation of UHPS_HUGE_MIN bytes or more is followed by that request for the aligned part of its range.
// Small allocations are not covered. Nothing that is computed changes. Included before the kernels, whose
// malloc, calloc and realloc then go through here; a kernel file compiled without it allocates as usual.
#include <stdint.h>
#include <stdlib.h>

#ifdef __linux__
#include <sys/mman.h>

#define UHPS_HUGE ((uintptr_t)1 << 21)        // the huge page
#define UHPS_HUGE_MIN ((size_t)1 << 22)       // the smallest allocation asked for: it holds one whole huge page at least

static inline void *uhps_huge(void *p, size_t n) {
    if (p && n >= UHPS_HUGE_MIN) {
        uintptr_t a = ((uintptr_t)p + UHPS_HUGE - 1) & ~(UHPS_HUGE - 1), b = ((uintptr_t)p + n) & ~(UHPS_HUGE - 1);
        madvise((void *)a, b - a, MADV_HUGEPAGE);
    }
    return p;
}
static inline void *uhps_malloc(size_t n) { return uhps_huge(malloc(n), n); }
static inline void *uhps_calloc(size_t k, size_t n) { return uhps_huge(calloc(k, n), k * n); }
static inline void *uhps_realloc(void *q, size_t n) { return uhps_huge(realloc(q, n), n); }

#ifndef UHPS_NO_HUGE   // defined: no huge pages
#define malloc(n) uhps_malloc(n)
#define calloc(k, n) uhps_calloc(k, n)
#define realloc(q, n) uhps_realloc(q, n)
#endif
#endif

// Large arrays on huge pages (Linux; nothing elsewhere). A search over a formula or a matrix larger than the cache
// reads its arrays at random, and with pages of 4 KiB most of those reads miss the translation cache as well as the
// data cache: the page walk is a second miss per read. Pages of 2 MiB cover 512 times the memory per entry. The
// kernel gives them to a range only when asked (transparent huge pages in their "madvise" setting, the usual one),
// so every allocation of PFA_HUGE_MIN bytes or more is followed by that request for the aligned part of its range.
// The many small allocations of a search (its watch lists) come from the allocator's heap and are not covered: asking
// for the heap as it grows was measured and gives nothing, since it grows in steps far smaller than a huge page.
// Nothing that is computed changes: the gain is wall time at the same work. Included before the kernels, whose
// malloc, calloc and realloc then go through here; a kernel file compiled without it allocates as before.
#include <stdint.h>
#include <stdlib.h>

#ifdef __linux__
#include <sys/mman.h>

#define PFA_HUGE ((uintptr_t)1 << 21)        // the huge page
#define PFA_HUGE_MIN ((size_t)1 << 22)       // the smallest allocation asked for: it holds one whole huge page at least

static inline void *pfa_huge(void *p, size_t n) {
    if (p && n >= PFA_HUGE_MIN) {
        uintptr_t a = ((uintptr_t)p + PFA_HUGE - 1) & ~(PFA_HUGE - 1), b = ((uintptr_t)p + n) & ~(PFA_HUGE - 1);
        madvise((void *)a, b - a, MADV_HUGEPAGE);
    }
    return p;
}
static inline void *pfa_malloc(size_t n) { return pfa_huge(malloc(n), n); }
static inline void *pfa_calloc(size_t k, size_t n) { return pfa_huge(calloc(k, n), k * n); }
static inline void *pfa_realloc(void *q, size_t n) { return pfa_huge(realloc(q, n), n); }

#ifndef PFA_NO_HUGE   // the timing arm without them
#define malloc(n) pfa_malloc(n)
#define calloc(k, n) pfa_calloc(k, n)
#define realloc(q, n) pfa_realloc(q, n)
#endif
#endif

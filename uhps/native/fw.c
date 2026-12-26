// The failure weights, once, for every kernel that keeps them. A class has items a state can leave unsatisfied: the
// edges a cover leaves uncovered, the hard clauses an assignment leaves false. Each item has a weight, and the kernel
// chooses its move by the weight left unsatisfied, not by the count: the items a walk keeps failing grow heavy until
// satisfying them pays. The rule, one function:
//   rise      every item still unsatisfied gains its increment: one number for all (a cover's one, the clause kernel's
//             fixed-point h_inc) or one per item; or every item of a class at once (the clause kernel's soft clauses,
//             each by its own weight's share, when every hard clause holds: soft against hard);
//   forget    with a limit, when the mean weight reaches it every weight is scaled by `keep`, rounded down and not
//             under `least`. The mean is NuMVC's counter (Cai, Su, Luo and Sattar 2013): it steps by one each time
//             the rises since its last step amount to one per item, and is the weights' sum over the items after a
//             scaling. Without a limit (0) nothing is counted and nothing is forgotten: the clause kernel's hard
//             clauses, whose weights only grow.
// The weights are 64-bit integers, the class's array, carried from call to call. A class calls fw_rise with the list
// of its items unsatisfied now (it has one: its moves are drawn from it) and, if any score it keeps reads those items'
// weights, a function told of each rise (`risen`). A scaling is reported and the class then rebuilds what it sums of
// the weights. When the class calls is its own: the cover kernel after every step, the clause kernel at a local
// minimum only.
#ifndef UHPS_FW_C
#define UHPS_FW_C
#include <stdint.h>

typedef struct {
    uint32_t n;            // items
    uint64_t *w;           // their weights
    uint64_t ave, dtot;    // the mean as NuMVC counts it; rises since it last stepped
    uint64_t limit;        // a scaling when the mean reaches it; 0: never, and nothing counted
    float keep;            // the scale
    uint64_t least;        // no weight under it after a scaling
    long forgets;          // scalings so far
} FW;

static inline void fw_open(FW *F, uint32_t n, uint64_t *w, uint64_t limit, float keep, uint64_t least) {
    uint64_t total = 0;
    if (limit) for (uint32_t i = 0; i < n; i++) total += w[i];
    F->n = n; F->w = w; F->ave = n ? total / n : 0; F->dtot = 0;
    F->limit = limit; F->keep = keep; F->least = least; F->forgets = 0;
}

// The items listed gain inc each, or incs[item] when incs is given; with items NULL the items are 0 to count - 1, all
// of them (the clause kernel's soft clauses, which rise together). risen, if given, is told of each rise after it is
// made. Returns 1 when the weights were scaled: the class then rebuilds what it sums of them.
static inline int fw_rise(FW *F, const uint32_t *items, uint32_t count, uint64_t inc, const uint64_t *incs,
                          void (*risen)(void *ctx, uint32_t item, uint64_t inc), void *ctx) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t it = items ? items[i] : i;
        uint64_t d = incs ? incs[it] : inc;
        F->w[it] += d; sum += d;
        if (risen) risen(ctx, it, d);
    }
    if (!F->limit) return 0;
    F->dtot += sum;
    while (F->dtot >= F->n) { F->ave++; F->dtot -= F->n; }
    if (F->ave < F->limit) return 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < F->n; i++) {
        F->w[i] = (uint64_t)(F->w[i] * F->keep);
        if (F->w[i] < F->least) F->w[i] = F->least;
        total += F->w[i];
    }
    F->ave = total / F->n;
    F->forgets++;
    return 1;
}
#endif

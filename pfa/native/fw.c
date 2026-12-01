// The failure weights, once, for every kernel that keeps them. A class has items a state can leave unsatisfied: the
// edges a cover leaves uncovered, the hard clauses an assignment leaves false, the vertices a partial colouring leaves
// uncoloured. Each item has a weight, and the kernel chooses its move by the weight left unsatisfied, not by the
// count: the items a walk keeps failing grow heavy until satisfying them pays. The rule, to its arithmetic:
//   rise      after a move every item still unsatisfied gains the increment (one, or the class's fixed-point one);
//   forget    with a limit set, when the mean weight reaches it every weight is scaled by `keep`, rounded down and not
//             under `least`. The mean is NuMVC's counter (Cai, Su, Luo and Sattar 2013): it steps by one each time
//             the rises since its last step amount to one per item, and is the weights' sum over the items after a
//             scaling. Without a limit there is no forgetting.
// A class calls one function per move with the list of its items unsatisfied now (it has one: its moves are drawn
// from it) and, if any score it keeps reads those items' weights, a function told of each rise (`risen`). A scaling
// is reported and the class then rebuilds what it sums of the weights. When the class calls is its own: the cover
// kernel after every step, the clause kernel at a local minimum only.
#ifndef PFA_FW_C
#define PFA_FW_C
#include <stdint.h>

typedef struct {
    int n;                 // items
    int *w;                // their weights (the class's array, carried from call to call)
    long ave, dtot;        // the mean as NuMVC counts it; rises since it last stepped
    long limit;            // a scaling when the mean reaches it; 0: never
    float keep;            // the scale
    int least;             // no weight under it after a scaling
    long forgets;          // scalings so far
} FW;

static inline void fw_open(FW *F, int n, int *w, long limit, float keep, int least) {
    long total = 0;
    for (int i = 0; i < n; i++) total += w[i];
    F->n = n; F->w = w; F->ave = n ? total / n : 0; F->dtot = 0;
    F->limit = limit; F->keep = keep; F->least = least; F->forgets = 0;
}

// The items listed gain one each. Returns 1 when the weights were scaled: the class then rebuilds what it sums of them.
static inline int fw_rise(FW *F, const int *items, int count, void (*risen)(void *ctx, int item), void *ctx) {
    for (int i = 0; i < count; i++) { F->w[items[i]]++; if (risen) risen(ctx, items[i]); }
    F->dtot += count;
    if (F->dtot >= F->n) { F->ave++; F->dtot -= F->n; }
    if (!F->limit || F->ave < F->limit) return 0;
    long total = 0;
    for (int i = 0; i < F->n; i++) {
        F->w[i] = (int)(F->w[i] * F->keep);
        if (F->w[i] < F->least) F->w[i] = F->least;
        total += F->w[i];
    }
    F->ave = total / F->n;
    F->forgets++;
    return 1;
}

// The same rise on fixed-point weights of 64 bits by a given increment, with no forgetting: the clause kernel's hard
// clauses, whose weights only grow.
static inline void fw_rise_by(uint64_t *w, uint64_t inc, const uint32_t *items, uint32_t count, void (*risen)(void *ctx, uint32_t item, uint64_t inc), void *ctx) {
    for (uint32_t i = 0; i < count; i++) { w[items[i]] += inc; if (risen) risen(ctx, items[i], inc); }
}
#endif

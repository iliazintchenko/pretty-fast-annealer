// A path between two states. The model holds the moving state and any descent in progress.
// Sample after 'left' steps, then every stride, excluding the last 'tail' units of distance.
// A blocked first leg can still supply a point. A blocked later leg ends the sampling.
#include <limits.h>
#include <stdint.h>
#include <string.h>

enum { LINK_STEP, LINK_SHORT, LINK_LONG };
typedef struct {
    long remaining, left, stride, tail, walked, best;
    void *saved;
    const void *candidate;
    size_t bytes;
    int phase;
} Relink;

// step updates the remaining distance and returns 1 if it moved, 0 if blocked, -1 on failure.
// begin starts a short descent from the point or a final one from saved (the model supplies
// the fallback for an empty path). descend returns 0 on suspension, 1 with a cost on completion.
// Without descend, begin collects each sample for later selection, including the terminal one.
static inline int relink_run(Relink *p, void *model, uint64_t until, int (*ready)(void *, uint64_t),
                             int (*step)(void *, long *), int (*begin)(void *, int),
                             int (*descend)(void *, uint64_t, long *)) {
    while (!ready || ready(model, until)) {
        if (p->phase == LINK_STEP) {
            if (p->left > 0) {
                int moved = step(model, &p->remaining);
                if (moved < 0) return -1;
                if (moved) { p->walked++; p->left--; }
                else p->left = descend && p->best == LONG_MAX ? 0 : -1;   // 0 samples here, -1 stops
                continue;
            }
            int final = p->remaining < p->tail || p->left < 0;
            if (!begin(model, final)) return -1;
            if (!descend) { if (final) return 1; p->left = p->stride; }
            else p->phase = final ? LINK_LONG : LINK_SHORT;
            continue;
        }
        long cost;
        int done = descend(model, until, &cost);
        if (done <= 0 || p->phase == LINK_LONG) return done;
        if (cost < p->best) { p->best = cost; memcpy(p->saved, p->candidate, p->bytes); }
        p->phase = LINK_STEP; p->left = p->stride;
    }
    return 0;
}

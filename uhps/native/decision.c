// Minimise by feasibility. A model tries the current target until it can report a state, a failed
// attempt (leave value alone), or a slice boundary (return 0). Its state, including failure weights,
// lives across calls. Only the model knows how to price a new target or reweight a failed attempt.
// Integer objectives are exact in double here. A maximiser supplies the negative rank.
#include <string.h>

typedef struct {
    double best, bound, step;
    int *saved, *candidate, n;
    long records;
} Decision;
typedef int (*DecisionTry)(void *model, double target, long until, double *value);
typedef void (*DecisionRebuild)(void *model, double target);

static inline double decision_target(const Decision *d) { return d->best - d->step; }

// Also used for starts and outside offers. Commit before repricing: the record survives even
// when the remaining budget cannot pay for the next violation summary.
static inline int decision_record(Decision *d, double value, const int *state) {
    if (value >= d->best) return 0;
    memcpy(d->saved, state, sizeof(int) * d->n);
    d->best = value;
    d->records++;
    return 1;
}

static long decision_best(const Decision *d, int *out) {
    if (d->n) memcpy(out, d->saved, sizeof(int) * d->n);
    return d->best;
}

// Rebuild only at a new record. Finish a whole attempt, including its penalty and work updates,
// before checking the bound again. A suspended attempt leaves the model in place for the next slice.
static inline double decision_search(Decision *d, void *model, long until, DecisionTry attempt,
                                     DecisionRebuild rebuild, void (*finish)(void *)) {
    while (d->best > d->bound) {
        double value = d->best;
        if (!attempt(model, decision_target(d), until, &value)) break;
        if (decision_record(d, value, d->candidate) && rebuild) rebuild(model, decision_target(d));
        if (finish) finish(model);
    }
    return d->best;
}

// A Python feasibility model rebuilds lazily on the first attempt at the new target.
double uhps_decision_search(double best, double bound, int *saved, int *candidate, int n, long until, DecisionTry attempt) {
    Decision d = {best, bound, 1, saved, candidate, n};
    return decision_search(&d, NULL, until, attempt, NULL, NULL);
}

// Integer failure weights. Halving rounds up, so a positive weight stays positive.
static long decision_reset(long *w, int n) {
    for (int i = 0; i < n; i++) w[i] = 1;
    return n;
}
static long decision_halve(long *w, int n) {
    long sum = 0;
    for (int i = 0; i < n; i++) { w[i] = (w[i] + 1) / 2; sum += w[i]; }
    return sum;
}

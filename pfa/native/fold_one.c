// The fold, once. Two states a and b of one problem differ on some variables. The cost is a sum of terms, each over a
// few variables (a clause, a coupling, a field, a route). Two differing variables are in one group when a term links
// them; a term then touches one group at most, or splits as a sum over its variables, so each group's change of cost
// is its own and the groups are decided one by one: a takes every group b has lower. Exact, and no move is made.
//
// A class supplies:
//   terms(ctx, v, F)            calls pfa_fold_term once for each term variable v is in (a term listed from several of
//                               its variables is charged once; a term constant over the two states need not be listed)
//   charge(ctx, term, root, u)  adds the term's change of cost to the sums it keeps at `root`: with u = -1 the term read
//                               with all its differing variables at b's values, minus the term at a's; with u >= 0 the
//                               term with only u at b's value, minus a's (asked only of a term that does not link, below).
//                               A term b may not have (a hard clause false in b) marks its root instead
//   joins(ctx, term, u, v)      optional: whether a term with exactly two differing variables u, v links them, that is
//                               whether its change with both moved differs from the sum of its changes with each moved
//                               alone (a coupling: its second difference is not 0). NULL: every term links its
//                               differing variables. A term of three or more differing variables always links them
// and the differing variables. The class keeps its own sums in its own number type and decides at each root (the
// float classes with the rounding guard of fold.c: a group is taken when its sum is below 0 by more than 2^-40 of the
// magnitudes summed).
// A class whose terms are long and listed from many of their variables (a clause of a million literals) stamps them:
// pfa_fold_term_once with a uint32_t the class keeps per term reads a term once per pass, a later listing costing one
// count; the class's stamps start at 0, and the epoch is never 0.
// pfa_fold() is the two passes in a row; a class that must join more than its terms say (the exchanges: a group must
// keep the counts of each value, so the cycles of the exchanges are joined) calls pfa_fold_groups, then pfa_fold_join
// as it needs, then pfa_fold_charge.
#ifndef PFA_FOLD_ONE_C   // included by every class that folds (tour_ipt.c, route_fold.c, maxsat.c, fold.c); once
#define PFA_FOLD_ONE_C
#include <stdint.h>
#include <stdlib.h>

#define PFA_FOLD_NONE UINT32_MAX

typedef struct PfaFold PfaFold;
typedef struct {
    void (*terms)(void *ctx, int32_t v, PfaFold *F);
    void (*charge)(void *ctx, int64_t term, int32_t root, int32_t u);
    int (*joins)(void *ctx, int64_t term, int32_t u, int32_t v);
} PfaFoldClass;
struct PfaFold {
    uint32_t *par;                 // per variable: PFA_FOLD_NONE where the states agree, the union-find's parent where they differ
    int32_t nv;
    const PfaFoldClass *K; void *ctx;
    int32_t cur; int charging;     // the variable whose terms are being read; the second pass
    uint32_t epoch;                // the pass, for the terms' stamps (pfa_fold_term_once); never 0
    uint64_t read;                 // work: the variables of the terms read, over both passes
};

static PfaFold *pfa_fold_new(int32_t nv) {
    PfaFold *F = calloc(1, sizeof *F);
    F->nv = nv; F->par = malloc((size_t)nv * sizeof *F->par);
    for (int32_t v = 0; v < nv; v++) F->par[v] = PFA_FOLD_NONE;
    return F;
}
static void pfa_fold_free(PfaFold *F) { free(F->par); free(F); }

static inline uint32_t pfa_fold_root(PfaFold *F, uint32_t v) {
    uint32_t r = v, *par = F->par;
    while (par[r] != r) r = par[r];
    while (par[v] != r) { uint32_t u = par[v]; par[v] = r; v = u; }
    return r;
}
static inline void pfa_fold_join(PfaFold *F, uint32_t u, uint32_t v) {
    uint32_t a = pfa_fold_root(F, u), b = pfa_fold_root(F, v);
    if (a != b) F->par[a] = b;
}

// One term of the variable being read: its variables are vars[i] >> shift (shift 1 for literals 2 v + sign), `term`
// the class's handle for it. First pass: the term's differing variables joined, unless it has two and the class says
// they do not interact. Second: the term charged if the variable being read is its lowest differing one, whole to its
// group, or, when its two differing variables are in two groups, each one's own change to its own group.
static inline void pfa_fold_term(PfaFold *F, const int32_t *vars, int nvars, int shift, int64_t term) {
    uint32_t cur = (uint32_t)F->cur, u0 = PFA_FOLD_NONE, u1 = PFA_FOLD_NONE; int nd = 0;
    F->read += (uint64_t)nvars;
    for (int i = 0; i < nvars; i++) {
        uint32_t u = (uint32_t)(vars[i] >> shift);
        if (F->par[u] == PFA_FOLD_NONE) continue;
        if (F->charging && u < cur) return;               // charged from a lower differing variable
        if (u == u0 || u == u1) continue;                 // a variable listed twice in one term
        nd++; if (nd == 1) u0 = u; else if (nd == 2) u1 = u;
    }
    if (!F->charging) {
        if (nd < 2 || (nd == 2 && F->K->joins && !F->K->joins(F->ctx, term, (int32_t)u0, (int32_t)u1))) return;
        for (int i = 0; i < nvars; i++) { uint32_t u = (uint32_t)(vars[i] >> shift); if (F->par[u] != PFA_FOLD_NONE && u != cur) pfa_fold_join(F, cur, u); }
        return;
    }
    uint32_t r0 = pfa_fold_root(F, u0);
    if (nd == 2 && pfa_fold_root(F, u1) != r0) {   // a term that does not link, its variables in two groups: split
        F->K->charge(F->ctx, term, (int32_t)r0, (int32_t)u0);
        F->K->charge(F->ctx, term, (int32_t)pfa_fold_root(F, u1), (int32_t)u1);
    } else F->K->charge(F->ctx, term, (int32_t)r0, -1);
}

// The term read once per pass (see above): at its first listing in the pass its differing variables are joined (pass 1)
// or it is charged (pass 2), at any later listing nothing is read. Charged at its first listing, which the ascending
// order of the differing variables makes its lowest differing variable's, as pfa_fold_term charges it.
static inline void pfa_fold_term_once(PfaFold *F, const int32_t *vars, int nvars, int shift, int64_t term, uint32_t *stamp) {
    if (*stamp == F->epoch) { F->read++; return; }
    *stamp = F->epoch;
    int charging = F->charging; uint32_t cur = (uint32_t)F->cur;
    if (charging) F->cur = 0;   // no differing variable is below 0: pfa_fold_term charges the term here
    pfa_fold_term(F, vars, nvars, shift, term);
    F->cur = (int32_t)cur; (void)charging;
}
static void pfa_fold_epoch(PfaFold *F) { if (++F->epoch == 0) abort(); }   // 2^32 passes: the stamps would be read wrong
static void pfa_fold_groups(PfaFold *F, const PfaFoldClass *K, void *ctx, const int32_t *dv, int32_t nd) {
    F->K = K; F->ctx = ctx; F->charging = 0;
    pfa_fold_epoch(F);
    for (int32_t i = 0; i < nd; i++) F->par[dv[i]] = (uint32_t)dv[i];
    for (int32_t i = 0; i < nd; i++) { F->cur = dv[i]; K->terms(ctx, dv[i], F); }
}
static void pfa_fold_charge(PfaFold *F, const int32_t *dv, int32_t nd) {
    F->charging = 1;
    pfa_fold_epoch(F);
    for (int32_t i = 0; i < nd; i++) { F->cur = dv[i]; F->K->terms(F->ctx, dv[i], F); }
}
// The groups of the differing variables dv[0 .. nd), each term charged to its group's root. The class has cleared its
// sums at the differing variables before the call and reads them at the roots after it; pfa_fold_end when it is done.
static void pfa_fold(PfaFold *F, const PfaFoldClass *K, void *ctx, const int32_t *dv, int32_t nd) {
    pfa_fold_groups(F, K, ctx, dv, nd);
    pfa_fold_charge(F, dv, nd);
}
static void pfa_fold_end(PfaFold *F, const int32_t *dv, int32_t nd) { for (int32_t i = 0; i < nd; i++) F->par[dv[i]] = PFA_FOLD_NONE; }

// The nested fold, for a class whose exchangeable parts are not the groups of a term graph but regions found level by
// level (the tours' transcription, tour_ipt.c: a block is a stretch both tours run between the same two cities, and an
// outer block exists only once the blocks inside it are resolved). The class gives:
//   regions(ctx, out, cap)  the regions of one level, at most cap, pairwise disjoint, each exchangeable alone, as handles
//                           of its own; 0 when none is left. The class decides each by its own sums (its two readings)
//   resolve(ctx, region)    the region decided and made the same in both states (the better reading copied into the
//                           other), so that its parts no longer differ: the class contracts it for the next level
// and the driver asks for levels until none is left. Returns the levels. A class that gives one region a level (cap 1)
// resolves them in the order it finds them; with more, disjoint regions of one level are resolved in their order.
typedef struct {
    int32_t (*regions)(void *ctx, int64_t *out, int32_t cap);
    void (*resolve)(void *ctx, int64_t region);
} PfaFoldNested;
static int32_t pfa_fold_nested(const PfaFoldNested *K, void *ctx, int64_t *buf, int32_t cap) {
    int32_t levels = 0;
    for (int32_t k; (k = K->regions(ctx, buf, cap)) > 0; levels++)
        for (int32_t i = 0; i < k; i++) K->resolve(ctx, buf[i]);
    return levels;
}
#endif

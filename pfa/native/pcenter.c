// The p-center as a sequence of decision versions, each a set cover at a fixed number of columns: at radius r a user is a row,
// a facility a column, and the column covers the row when their rank is at most r. setcover_swap.c's exchange (weighted rows,
// Root's joint pair move) runs on it with exactly p columns in C, a step that leaves as many rows uncovered bumping every
// uncovered row (setcover's bumps one); when no row is uncovered, the state's own radius is read, recorded, and r drops to one
// rank below it, the rows and columns rebuilt as prefixes of each one's list sorted by rank, every weight back to SCS_W0, the
// columns kept.
// The start is the farthest-first traversal (Gonzalez): from a random facility, the facility nearest to the user farthest from
// the open ones, p times. A walk ends at r below lb (the largest of the users' least ranks), which proves its best optimal. Work is counted in common.c's units (scs_* count their own), so a walk is a function of its seed and its budget.
// The exchange (scs_swap), row bumps and each part of a target change must fit before they start.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    Scs S;
    Decision goal;
    int r;
    const int *R;            // n x m ranks, facility-major
    const int *ordU;         // m x n: each user's facilities by rank
    const int *ordF;         // n x m: each facility's users by rank
    long cap;                // room in rcol and crow
    int *near;               // m: each user's least rank to C, then the new row lengths
    long covers;             // decision versions solved
    long end; int capped;    // work limit and refusal flag for this slice
} Pcen;
static int pc_prefix(const int *R, const int *ord, int len, long stride, long base, int r) {   // the entries of rank <= r
    int lo = 0, hi = len;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (R[(long)ord[mid] * stride + base] <= r) lo = mid + 1; else hi = mid; }
    return lo;
}

static int pc_radius(Pcen *P) {   // the largest of the users' least ranks to C
    Scs *S = &P->S; int m = S->m, obj = 0;
    for (int j = 0; j < m; j++) P->near[j] = INT32_MAX;
    for (int t = 0; t < S->nc; t++) {
        const int *row = P->R + (long)S->heap[t] * m;
        for (int j = 0; j < m; j++) if (row[j] < P->near[j]) P->near[j] = row[j];
    }
    for (int j = 0; j < m; j++) if (P->near[j] > obj) obj = P->near[j];
    S->work += (uint64_t)(S->nc + 2) * m * MEM_SEQ;
    return obj;
}

static void pc_rebuild(void *h, double target) {
    Pcen *P = h; Scs *S = &P->S;
    int n = S->n, m = S->m, lg = 1, r = target;
    if (r < P->goal.bound) { P->r = r; return; }
    // Preflight both the incidence and the scores before replacing the old radius.
    long nnz = 0, unc = 0, d = 0;
    for (int j = 0; j < m; j++) {
        unc += P->near[j] > r;
        P->near[j] = pc_prefix(P->R, P->ordU + (long)j * n, n, m, j, r);
        nnz += P->near[j];
    }
    while ((1 << lg) < n || (1 << lg) < m) lg++;
    while ((2L << d) <= S->nc) d++;
    long cost = (long)(m + n) * lg * MEM_LINE + nnz * 4 * MEM_SEQ + (long)m * (MEM_SEQ8 + 3 * MEM_SEQ) + unc * 2 * MEM_LINE
                + nnz * (MEM_SEQ + 2 * MEM_LINE) + (long)n * (MEM_SEQ8 + 2 * MEM_SEQ) + (long)(S->nc / 2) * d * 4 * MEM_LINE;
    if (!cap_try(S->work, cost, P->end, &P->capped)) return;
    P->r = r;
    S->roff[0] = 0; S->coff[0] = 0;
    for (int j = 0; j < m; j++) S->roff[j + 1] = S->roff[j] + P->near[j];
    for (int i = 0; i < n; i++) { S->coff[i + 1] = S->coff[i] + pc_prefix(P->R + (long)i * m, P->ordF + (long)i * m, m, 1, 0, P->r); }
    if (nnz > P->cap) {
        P->cap = nnz;
        S->rcol = realloc(S->rcol, nnz * sizeof(int)); S->crow = realloc(S->crow, nnz * sizeof(int));
    }
    for (int j = 0; j < m; j++) memcpy(S->rcol + S->roff[j], P->ordU + (long)j * n, (S->roff[j + 1] - S->roff[j]) * sizeof(int));
    for (int i = 0; i < n; i++) memcpy(S->crow + S->coff[i], P->ordF + (long)i * m, (S->coff[i + 1] - S->coff[i]) * sizeof(int));
    S->work += (uint64_t)(m + n) * lg * MEM_LINE + (uint64_t)nnz * (4 * MEM_SEQ);
    for (int j = 0; j < m; j++) S->w[j] = SCS_W0;
    scs_rescore(S);
}

static int pc_attempt(void *h, double target, long until, double *value) {
    Pcen *P = h; Scs *S = &P->S;
    if (P->capped || S->work >= (uint64_t)until) return 0;
    if (!S->nu) {
        if (!cap_fits(S->work, (long)(S->nc + 2) * S->m * MEM_SEQ, P->end)) return 0;
        *value = pc_radius(P);
        P->covers++;
        if (*value >= P->goal.best) { pc_rebuild(h, target); return 1; }   // retry a refused rebuild
        if (!cap_fits(S->work, (long)S->n * MEM_SEQ, P->end)) return 0;
        S->work += (uint64_t)S->n * MEM_SEQ;
    } else {
        int nu = S->nu;
        if (!scs_swap(S, P->end)) return 0;
        if (S->nu >= nu && !scs_bump_all(S, P->end)) return 0;
    }
    return 1;
}

void *pfa_pcen_new(int n, int m, const int *R, const int *ordU, const int *ordF, int p, int lb, uint64_t seed) {
    Pcen *P = calloc(1, sizeof(Pcen)); Scs *S = &P->S;
    P->R = R; P->ordU = ordU; P->ordF = ordF;
    S->m = m; S->n = n;
    S->roff = calloc(m + 1, sizeof(long)); S->coff = calloc(n + 1, sizeof(long));
    S->inc = calloc(n, sizeof(int)); S->cnt = calloc(m, sizeof(int));
    S->ulist = malloc(m * sizeof(int)); S->upos = malloc(m * sizeof(int));
    scs_workspace(S, n, seed);
    P->near = malloc(m * sizeof(int));
    P->goal = (Decision){INT32_MAX, lb, 1, malloc(n * sizeof(int)), S->inc, n};
    // farthest-first: the facility nearest to the farthest user, a random unopened one if that is open
    int c = (int)rng_below(&S->rng, n);
    for (int j = 0; j < m; j++) P->near[j] = INT32_MAX;
    for (int k = 0; k < p; k++) {
        S->inc[c] = 1;
        const int *row = R + (long)c * m;
        int far = 0;
        for (int j = 0; j < m; j++) { if (row[j] < P->near[j]) P->near[j] = row[j]; if (P->near[j] > P->near[far]) far = j; }
        S->work += (uint64_t)m * 2 * MEM_SEQ;
        if (k + 1 == p) break;
        c = ordU[(long)far * n];
        if (S->inc[c]) { do c = (int)rng_below(&S->rng, n); while (S->inc[c]); }
    }
    S->nc = p;   // pc_radius reads C from the heap
    { int t = 0; for (int i = 0; i < n; i++) if (S->inc[i]) S->heap[t++] = i; }
    P->end = LONG_MAX;
    decision_search(&P->goal, P, S->work + 1, pc_attempt, pc_rebuild, NULL);
    return P;
}

long pfa_pcen_slice(void *h, long left) {
    Pcen *P = h; long w0 = P->S.work;
    P->end = cap_open(w0); P->capped = 0;
    decision_search(&P->goal, P, w0 + left, pc_attempt, pc_rebuild, NULL);
    cap_close((long)P->S.work - w0);
    return P->goal.best;
}

long pfa_pcen_work(void *h) { return (long)((Pcen *)h)->S.work; }
long pfa_pcen_best(void *h, unsigned char *out) { Pcen *P = h; for (int i = 0; i < P->S.n; i++) out[i] = P->goal.saved[i]; return P->goal.best; }
void pfa_pcen_books(void *h, int64_t *out) {   // steps, covers, bumps, fallback steps, the radius in work, work
    Pcen *P = h; out[0] = P->S.walk.step; out[1] = P->covers; out[2] = P->S.bumps; out[3] = P->S.ccfall; out[4] = P->r; out[5] = (int64_t)P->S.work;
}
void pfa_pcen_free(void *h) {
    Pcen *P = h;
    scs_close(&P->S); free(P->near); free(P->goal.saved); free(P);
}

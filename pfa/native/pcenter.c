// The p-center as a sequence of decision versions, each a set cover at a fixed number of columns: at radius r a user is a row,
// a facility a column, and the column covers the row when their rank is at most r. setcover_swap.c's exchange (weighted rows,
// Root's joint pair move) runs on it with exactly p columns in C, a step that leaves as many rows uncovered bumping every
// uncovered row (setcover's bumps one); when no row is uncovered, the state's own radius is read, recorded, and r drops to one
// rank below it, the rows and columns rebuilt as prefixes of each one's list sorted by rank, every weight back to SCS_W0, the
// columns kept.
// The start is the farthest-first traversal (Gonzalez): from a random facility, the facility nearest to the user farthest from
// the open ones, p times. A walk ends at r below lb (the largest of the users' least ranks), which proves its best optimal. Work is counted in common.c's units (scs_* count their own), so a walk is a function of its seed and its budget.
// No step passes the run's end (common.c's cap): a slice makes each part of a step (the candidates, a relief, a pair's
// search, an add, a remove, an update, a row's bump, a cover's radius, its record and the rebuild) only if its most work
// fits (pc_fits; the step is setcover_swap.c's joint step, its parts called one by one, pc_joint), and once one is
// refused it makes none and returns.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    Scs S;
    int n, m, r, lb, best_r, done;
    const int *R;            // n x m ranks, facility-major
    const int *ordU;         // m x n: each user's facilities by rank
    const int *ordF;         // n x m: each facility's users by rank
    long cap;                // room in rcol and crow
    int *near;               // m: each user's least rank to C
    unsigned char *best;     // n: the best set
    long covers;             // decision versions solved
    long end; int capped;    // the count a slice may reach (LONG_MAX outside one), and a part refused there
} Pcen;
static inline int pc_fits(Pcen *P, long cost) { if (P->capped) return 0; if (cap_fits((long)P->S.work, cost, P->end)) return 1; P->capped = 1; return 0; }
static long pc_upd(const Scs *S) {   // scs_update's most work (and an insert's or a delete's heap moves): a level up and down
    long d = 0; while ((1L << d) <= S->nc + 2) d++;
    return MEM_LINE + 7 * MEM_LINE * d;
}
static long pc_add_most(const Scs *S, int j) {   // scs_add's most work
    long w = 6 * MEM_LINE + pc_upd(S);
    for (long p = S->coff[j]; p < S->coff[j + 1]; p++) {
        int i = S->crow[p], c = S->cnt[i]; w += MEM_SEQ + 5 * MEM_LINE;
        if (c == 0) w += 5 * MEM_LINE + (S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE);
        else if (c == 1) w += MEM_LINE + pc_upd(S);
    }
    return w;
}
static long pc_remove_most(const Scs *S, int j) {   // scs_remove's most work
    long w = 8 * MEM_LINE + pc_upd(S);
    for (long p = S->coff[j]; p < S->coff[j + 1]; p++) {
        int i = S->crow[p], c = S->cnt[i]; w += MEM_SEQ + 5 * MEM_LINE;
        if (c == 1) w += 2 * MEM_LINE + (S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE);
        else if (c == 2) w += MEM_LINE + pc_upd(S);
    }
    return w;
}
static long pc_choose_most(const Scs *S, int i) {   // scs_choose's most work for row i
    long len = S->roff[i + 1] - S->roff[i], w = 2 * MEM_LINE + len * (2 * MEM_SEQ + 3 * MEM_LINE);
    for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int k = S->rcol[q]; w += MEM_LINE + (S->coff[k + 1] - S->coff[k]) * (MEM_SEQ + MEM_LINE); }
    return w;
}

static int pc_prefix(const int *R, const int *ord, int len, long stride, long base, int r) {   // the entries of rank <= r
    int lo = 0, hi = len;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (R[(long)ord[mid] * stride + base] <= r) lo = mid + 1; else hi = mid; }
    return lo;
}

static void pc_build(Pcen *P) {   // the cover at radius r as CSR rows and CSC columns
    Scs *S = &P->S; int n = P->n, m = P->m, lg = 1;
    while ((1 << lg) < n || (1 << lg) < m) lg++;
    long nnz = 0;
    S->roff[0] = 0; S->coff[0] = 0;
    for (int j = 0; j < m; j++) { S->roff[j + 1] = S->roff[j] + pc_prefix(P->R, P->ordU + (long)j * n, n, m, j, P->r); }
    for (int i = 0; i < n; i++) { S->coff[i + 1] = S->coff[i] + pc_prefix(P->R + (long)i * m, P->ordF + (long)i * m, m, 1, 0, P->r); }
    nnz = S->roff[m];
    if (nnz > P->cap) {
        P->cap = nnz;
        S->rcol = realloc(S->rcol, nnz * sizeof(int)); S->crow = realloc(S->crow, nnz * sizeof(int));
    }
    for (int j = 0; j < m; j++) memcpy(S->rcol + S->roff[j], P->ordU + (long)j * n, (S->roff[j + 1] - S->roff[j]) * sizeof(int));
    for (int i = 0; i < n; i++) memcpy(S->crow + S->coff[i], P->ordF + (long)i * m, (S->coff[i + 1] - S->coff[i]) * sizeof(int));
    S->work += (uint64_t)(m + n) * lg * MEM_LINE + (uint64_t)nnz * (4 * MEM_SEQ);
}

static int pc_radius(Pcen *P) {   // the largest of the users' least ranks to C
    Scs *S = &P->S; int m = P->m, obj = 0;
    for (int j = 0; j < m; j++) P->near[j] = INT32_MAX;
    for (int t = 0; t < S->nc; t++) {
        const int *row = P->R + (long)S->heap[t] * m;
        for (int j = 0; j < m; j++) if (row[j] < P->near[j]) P->near[j] = row[j];
    }
    for (int j = 0; j < m; j++) if (P->near[j] > obj) obj = P->near[j];
    S->work += (uint64_t)(S->nc + 2) * m * MEM_SEQ;
    return obj;
}

static void pc_down(Pcen *P) {   // C covers at r: record it, one rank below its radius next (each part if it fits)
    Scs *S = &P->S; int n = P->n, m = P->m, lg = 1;
    if (!pc_fits(P, (long)(S->nc + 2) * m * MEM_SEQ)) return;
    int obj = pc_radius(P);
    P->covers++;
    if (obj < P->best_r) {
        if (!pc_fits(P, (long)n * MEM_SEQ)) return;
        P->best_r = obj; for (int i = 0; i < n; i++) P->best[i] = (unsigned char)S->inc[i]; S->work += (uint64_t)n * MEM_SEQ;
    }
    if (obj - 1 >= P->lb) {   // pc_build and scs_rescore at the next radius: its entries and its uncovered rows (near), as they count them
        long nnz = 0, unc = 0, d = 0;
        for (int j = 0; j < m; j++) { nnz += pc_prefix(P->R, P->ordU + (long)j * n, n, m, j, obj - 1); unc += P->near[j] > obj - 1; }
        while ((1 << lg) < n || (1 << lg) < m) lg++;
        while ((2L << d) <= S->nc) d++;   // the heap's levels below its root
        if (!pc_fits(P, (long)(m + n) * lg * MEM_LINE + nnz * 4 * MEM_SEQ + (long)m * (MEM_SEQ8 + 3 * MEM_SEQ) + unc * 2 * MEM_LINE
                        + nnz * (MEM_SEQ + 2 * MEM_LINE) + (long)n * (MEM_SEQ8 + 2 * MEM_SEQ) + (long)(S->nc / 2) * d * 4 * MEM_LINE)) return;
    }
    P->r = obj - 1;
    if (P->r < P->lb) { P->done = 1; return; }
    pc_build(P);
    for (int j = 0; j < P->m; j++) S->w[j] = SCS_W0;
    scs_rescore(S);
}

void *pfa_pcen_new(int n, int m, const int *R, const int *ordU, const int *ordF, int p, int lb, uint64_t seed) {
    Pcen *P = calloc(1, sizeof(Pcen)); Scs *S = &P->S;
    P->n = n; P->m = m; P->R = R; P->ordU = ordU; P->ordF = ordF; P->lb = lb;
    S->m = m; S->n = n;
    S->roff = calloc(m + 1, sizeof(long)); S->coff = calloc(n + 1, sizeof(long));
    S->inc = calloc(n, sizeof(int)); S->cnt = calloc(m, sizeof(int)); S->csum = calloc(m, sizeof(int64_t));
    S->sc = calloc(n, sizeof(int64_t)); S->w = malloc(m * sizeof(int64_t));
    for (int j = 0; j < m; j++) S->w[j] = SCS_W0;
    scs_conf_init(S);
    S->ts = calloc(n, sizeof(long)); S->ulist = malloc(m * sizeof(int)); S->upos = malloc(m * sizeof(int));
    S->heap = malloc(n * sizeof(int)); S->hpos = malloc(n * sizeof(int));
    S->rmark = calloc(n, sizeof(long)); S->ramt = calloc(n, sizeof(int64_t)); S->rlist = malloc(n * sizeof(int));
    S->cand = malloc(n * sizeof(int)); S->fr = malloc((2 * JSCAN + 2) * sizeof(int));
    S->tabu = -1; S->tabu_add = -1;
    S->rng = (seed << 1) | 1;
    P->near = malloc(m * sizeof(int)); P->best = calloc(n, 1);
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
    P->best_r = INT32_MAX;
    P->r = INT32_MAX;
    P->end = LONG_MAX; pc_down(P);
    return P;
}

// setcover_swap.c's scs_joint_step, each part made only if its most work fits: 0, -1 when no pair exists, -2 refused
static int pc_joint(Pcen *P) {
    Scs *S = &P->S;
    int r = S->ulist[rng_below(&S->rng, S->nu)];
    long ra = S->roff[r], rb = S->roff[r + 1];
    int nca = 0;
    if (!pc_fits(P, 2 * MEM_LINE + (rb - ra) * (MEM_SEQ + MEM_LINE))) return -2;
    S->work += 2 * MEM_LINE + (uint64_t)(rb - ra) * (MEM_SEQ + MEM_LINE);
    for (long q = ra; q < rb; q++) { int k = S->rcol[q]; if (k != S->tabu_add || rb - ra == 1) S->cand[nca++] = k; }
    if (nca == 0) for (long q = ra; q < rb; q++) S->cand[nca++] = S->rcol[q];
    if (rng_below(&S->rng, 20) == 0) { S->cand[0] = S->cand[rng_below(&S->rng, nca)]; nca = 1; }
    int ba = -1, bb = -1; int64_t bv = 0;
    for (int t = 0; t < nca; t++) {
        int a = S->cand[t];
        long most = 2 * MEM_LINE + (S->coff[a + 1] - S->coff[a]) * (MEM_SEQ + 2 * MEM_LINE);   // the relief: each row, and a lone coverer's
        for (long p = S->coff[a]; p < S->coff[a + 1]; p++) if (S->cnt[S->crow[p]] == 1) most += 3 * MEM_LINE;
        if (!pc_fits(P, most)) return -2;
        int nr = scs_relief(S, a);
        if (!pc_fits(P, (long)(nr + JSCAN) * 2 * MEM_LINE)) return -2;
        int64_t loss;
        int b = scs_best_pair_remove(S, a, nr, &loss);
        if (b < 0) continue;
        int64_t v = S->sc[a] - loss;
        if (ba < 0 || v > bv || (v == bv && scs_better(S, a, ba))) { ba = a; bb = b; bv = v; }
    }
    if (ba < 0) return -1;
    if (!pc_fits(P, pc_add_most(S, ba))) return -2;
    scs_add(S, ba);
    if (!pc_fits(P, pc_remove_most(S, bb))) return -2;
    scs_remove(S, bb);
    if (!pc_fits(P, 2 * MEM_LINE + pc_upd(S))) return -2;
    S->ts[ba] = S->ts[bb] = S->step; S->work += 2 * MEM_LINE; scs_update(S, ba);
    S->tabu = ba; S->tabu_add = bb;
    return 0;
}

// Exchange steps for `left` counted work, none past the run's end (common.c's cap); the walk's best radius.
long pfa_pcen_slice(void *h, long left) {
    Pcen *P = h; Scs *S = &P->S; long w0 = (long)S->work;
    P->end = cap_open(w0); P->capped = 0;
    uint64_t end = S->work + (uint64_t)left;
    while (!P->done && S->work < end && !P->capped) {
        if (S->nu == 0) { pc_down(P); continue; }
        int nu0 = S->nu, j = pc_joint(P);
        if (j == -2) break;
        if (j < 0) {   // no column may leave: the two-stage step
            S->ccfall++;
            int rv = scs_best_remove(S);
            if (!pc_fits(P, pc_remove_most(S, rv))) break;
            scs_remove(S, rv);
            int i = S->ulist[rng_below(&S->rng, S->nu)];
            if (!pc_fits(P, pc_choose_most(S, i))) break;
            int av = scs_choose(S, i);
            if (!pc_fits(P, pc_add_most(S, av) + pc_upd(S))) break;
            scs_add(S, av);
            S->ts[av] = S->ts[rv] = S->step; scs_update(S, av);
            S->tabu = av; S->tabu_add = rv;
        }
        S->step++;
        if (S->nu >= nu0) {   // every uncovered row's weight up by one; its columns are all outside C
            int t = 0;
            for (; t < S->nu; t++) {
                int i = S->ulist[t];
                if (!pc_fits(P, 3 * MEM_LINE + (S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE))) break;
                S->w[i] += 1;
                for (long q = S->roff[i]; q < S->roff[i + 1]; q++) S->sc[S->rcol[q]] += 1;
                S->work += 3 * MEM_LINE + (uint64_t)(S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE);
            }
            S->bumps += t;
        }
    }
    cap_close((long)S->work - w0); P->end = LONG_MAX; P->capped = 0;
    return P->best_r;
}

long pfa_pcen_work(void *h) { return (long)((Pcen *)h)->S.work; }
long pfa_pcen_best(void *h, unsigned char *out) { Pcen *P = h; memcpy(out, P->best, P->n); return P->best_r; }
void pfa_pcen_books(void *h, int64_t *out) {   // steps, covers, bumps, fallback steps, the radius in work, work
    Pcen *P = h; out[0] = P->S.step; out[1] = P->covers; out[2] = P->S.bumps; out[3] = P->S.ccfall; out[4] = P->r; out[5] = (int64_t)P->S.work;
}
void pfa_pcen_free(void *h) {
    Pcen *P = h; Scs *S = &P->S;
    free(S->roff); free(S->coff); free(S->rcol); free(S->crow); free(S->inc); free(S->cnt); free(S->csum); free(S->sc); free(S->w);
    free(S->rtouch); free(S->crem); free(S->ts); free(S->ulist); free(S->upos); free(S->heap); free(S->hpos);
    free(S->rmark); free(S->ramt); free(S->rlist); free(S->cand); free(S->fr); free(P->near); free(P->best); free(P);
}

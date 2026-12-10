// A depth-first search with bound propagation for small 0-1 programs (binary_program()'s BINARY_TREE). Rows lo <= a x <= hi
// over 0-1 variables, each row's terms by |a| descending; the last row is the objective, its upper end the best cost less
// delta once a point is known. A free variable is fixed when one of its values would take a row's least activity above hi
// or its greatest below lo (a row's terms scanned while |a| exceeds either gap). The branch: the row not yet sure to hold
// with the fewest free terms, its free term of largest |a|, the value that moves the row towards its ends first, the other
// on backtracking. A node whose every row is sure to hold is completed at the free variables' cheaper values.
// Counted work: terms touched and rows read by the branch.

#define TZ_EPS 1e-6

typedef struct {
    int m, *rb, *rc, *vb, *vr, *nfree, *queue, *inq, qh, nq, *trail, nt;
    const double *rv, *lo; double *va, *hi, *mn, *mx;
    signed char *x;
    uint64_t work;
} Tz;

static void tz_fix(Tz *t, int j, int v) {
    t->x[j] = (signed char)v; t->trail[t->nt++] = j;
    for (int k = t->vb[j]; k < t->vb[j + 1]; k++) {
        int r = t->vr[k]; double a = t->va[k];
        t->mn[r] += a * v - (a < 0 ? a : 0); t->mx[r] += a * v - (a > 0 ? a : 0); t->nfree[r]--;
        if (!t->inq[r]) { t->inq[r] = 1; t->queue[(t->qh + t->nq++) % (t->m + 1)] = r; }
    }
    t->work += (uint64_t)(t->vb[j + 1] - t->vb[j]);
}

static void tz_undo(Tz *t, int to) {
    while (t->nt > to) {
        int j = t->trail[--t->nt], v = t->x[j];
        for (int k = t->vb[j]; k < t->vb[j + 1]; k++) {
            int r = t->vr[k]; double a = t->va[k];
            t->mn[r] -= a * v - (a < 0 ? a : 0); t->mx[r] -= a * v - (a > 0 ? a : 0); t->nfree[r]++;
        }
        t->x[j] = -1; t->work += (uint64_t)(t->vb[j + 1] - t->vb[j]);
    }
}

static void tz_push(Tz *t, int r) { if (!t->inq[r]) { t->inq[r] = 1; t->queue[(t->qh + t->nq++) % (t->m + 1)] = r; } }

// the queued rows' implications to a fixed point; 0 when a row cannot hold (the queue emptied)
static int tz_propagate(Tz *t) {
    while (t->nq) {
        int r = t->queue[t->qh]; t->qh = (t->qh + 1) % (t->m + 1); t->nq--; t->inq[r] = 0;
        double up = t->hi[r] - t->mn[r], dn = t->mx[r] - t->lo[r];
        for (int k = t->rb[r]; up >= -TZ_EPS && dn >= -TZ_EPS && k < t->rb[r + 1]; k++) {
            double a = t->rv[k], b = fabs(a);
            t->work++;
            if (b <= up + TZ_EPS && b <= dn + TZ_EPS) break;
            int j = t->rc[k];
            if (t->x[j] >= 0) continue;
            tz_fix(t, j, b > up + TZ_EPS ? a < 0 : a > 0);   // above hi: the value of lesser activity; below lo: the greater
            up = t->hi[r] - t->mn[r]; dn = t->mx[r] - t->lo[r];
        }
        if (up < -TZ_EPS || dn < -TZ_EPS) {
            while (t->nq) { t->inq[t->queue[t->qh]] = 0; t->qh = (t->qh + 1) % (t->m + 1); t->nq--; }
            return 0;
        }
    }
    return 1;
}

// n variables, m rows and the objective (row m) in CSR (rb, rc, rv), ends lo, hi; cost the objective's dense costs. Runs
// until the search is exhausted (returns 2: *best is optimal, or inf when no point exists), or until `budget` counted
// work or the CPU clock past cpu_end (> 0) (returns 1). *best, x: the best point found (*best inf: none); *work spent.
int pfa_tree01(int n, int m, const int *rb, const int *rc, const double *rv, const double *lo, const double *hi_in,
               const double *cost, double delta, uint64_t budget, double cpu_end, double *best, double *x, uint64_t *work) {
    Tz t = {0};
    int R = m + 1;
    t.m = m; t.rb = (int *)rb; t.rc = (int *)rc; t.rv = rv; t.lo = lo;
    t.vb = calloc((size_t)n + 1, sizeof(int)); t.vr = malloc(sizeof(int) * (size_t)(rb[R] + 1)); t.va = malloc(sizeof(double) * (size_t)(rb[R] + 1));
    t.nfree = malloc(sizeof(int) * (size_t)R); t.queue = malloc(sizeof(int) * (size_t)R); t.inq = calloc((size_t)R, sizeof(int));
    t.trail = malloc(sizeof(int) * (size_t)n); t.hi = malloc(sizeof(double) * (size_t)R);
    t.mn = calloc((size_t)R, sizeof(double)); t.mx = calloc((size_t)R, sizeof(double)); t.x = malloc((size_t)n);
    int *dvar = malloc(sizeof(int) * (size_t)n), *dpos = malloc(sizeof(int) * (size_t)n), *fill = malloc(sizeof(int) * (size_t)n);
    signed char *dval = malloc((size_t)n), *dalt = malloc((size_t)n);
    for (int k = 0; k < rb[R]; k++) t.vb[rc[k] + 1]++;
    for (int j = 0; j < n; j++) t.vb[j + 1] += t.vb[j];
    memcpy(fill, t.vb, sizeof(int) * (size_t)n);
    for (int r = 0; r < R; r++) {
        t.nfree[r] = rb[r + 1] - rb[r]; t.hi[r] = hi_in[r];
        for (int k = rb[r]; k < rb[r + 1]; k++) {
            t.vr[fill[rc[k]]] = r; t.va[fill[rc[k]]++] = rv[k];
            t.mn[r] += rv[k] < 0 ? rv[k] : 0; t.mx[r] += rv[k] > 0 ? rv[k] : 0;
        }
        tz_push(&t, r);
    }
    memset(t.x, -1, (size_t)n);
    *best = INFINITY;
    int nd = 0, status = 2, nodes = 0, ok = tz_propagate(&t);
    for (;;) {
        if (ok) {
            if (t.work >= budget || (cpu_end > 0 && (++nodes & 63) == 0 && cpu_now() > cpu_end)) { status = 1; break; }
            int br = -1, bf = INT32_MAX;
            for (int r = 0; r < m; r++)
                if (t.nfree[r] && t.nfree[r] < bf && (t.mn[r] < lo[r] - TZ_EPS || t.mx[r] > t.hi[r] + TZ_EPS)) { br = r; bf = t.nfree[r]; }
            t.work += (uint64_t)m;
            if (br >= 0) {
                int k = rb[br];
                while (t.x[rc[k]] >= 0) k++;
                int v = t.mn[br] < lo[br] - TZ_EPS ? rv[k] > 0 : rv[k] < 0;   // the value that raises a row below lo, else lowers it
                dvar[nd] = rc[k]; dpos[nd] = t.nt; dval[nd] = (signed char)v; dalt[nd++] = 1;
                tz_fix(&t, rc[k], v); tz_push(&t, m);
                ok = tz_propagate(&t);
                continue;
            }
            *best = t.mn[m];   // every row holds: the free variables at their cheaper values
            for (int j = 0; j < n; j++) x[j] = t.x[j] >= 0 ? t.x[j] : cost[j] < 0;
            t.hi[m] = *best - delta;
        }
        while (nd && !dalt[nd - 1]) tz_undo(&t, dpos[--nd]);
        if (!nd) break;
        tz_undo(&t, dpos[nd - 1]); dalt[nd - 1] = 0;
        tz_fix(&t, dvar[nd - 1], 1 - dval[nd - 1]); tz_push(&t, m);
        ok = tz_propagate(&t);
    }
    *work = t.work;
    free(t.vb); free(t.vr); free(t.va); free(t.nfree); free(t.queue); free(t.inq); free(t.trail); free(t.hi); free(t.mn); free(t.mx);
    free(t.x); free(dvar); free(dpos); free(fill); free(dval); free(dalt);
    return status;
}

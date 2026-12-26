// The quadratic knapsack in mip01.c's 0-1 programs (included by uhps.c after mip01.c, on its handle MpS; the hx_* calls
// in uhps_mip01_new, uhps_mip01_first and mp_iterate).
// Hyperplane exploration (a quadratic objective of some coupling on packing structure of one row that holds every variable):
// iterated, in place of mip01.c's walk. The start: a greedy randomized
// construction (each step one of the 20 densest items that fit, density its gain over its weight, rank r drawn with
// weight e^-r) and a descent (ADD and SWAP in turn, first improvement in random order). Each iteration: an item added at
// random to the local best (the hyperplane k + 1); the n_f densest selected items fixed (n_f = k_LB + (k - k_LB)(1 -
// 1 / (0.008 n)), k_LB the most of the heaviest items that fit); a tabu search over swaps of the free items among points
// of objective below the local best, least excess first, then lowest objective. Each infeasible swap must touch an
// item unmoved since the last feasible improvement. Repeat from each better local best, then remove
// s = min(3, t) of the t = min(10, k - n_f) least dense selected items, ban them for 1..s iterations and restart
// the construction and descent. Each new best is the run's best. The tabu search keeps a dense row of couplings per
// free selected item (a swap replaces one), so a swap is priced in O(1).
typedef struct { unsigned char *x; double *g, f, W; size_t k; } HxS;   // a point, its field (cost plus couplings to the items at 1), objective, weight, size
typedef struct { double d; size_t v; } HxK;
struct MpHx {
    size_t n, kLB, it, *ban, *l0, *l1, n0, n1, cap1; double *wt, cap, *row, *buf;
    HxS xp, xb, bk, y; int64_t *stamp; HxK *key;
};
#define HX_RCL 20
#define HX_RUN 150   // maximum swaps without a feasible improvement
static void hx_new(MpHx *H, HxS *a) { a->x = calloc(H->n, 1); a->g = malloc(H->n * sizeof(double)); }
static void hx_copy(MpS *s, HxS *d, const HxS *a) {
    memcpy(d->x, a->x, s->nv); memcpy(d->g, a->g, s->nv * sizeof(double)); d->f = a->f; d->W = a->W; d->k = a->k; s->work += s->nv;
}
static int hx_best(MpS *s, const HxS *a);
static void hx_flip(MpS *s, HxS *a, size_t v) {
    double d = a->x[v] ? -1.0 : 1.0;
    a->f += d * a->g[v]; a->W += d * s->hx->wt[v]; a->x[v] ^= 1; if (d > 0) a->k++; else a->k--;
    for (size_t q = s->qb[v]; q < s->qb[v + 1]; q++) a->g[s->qc[q]] += d * s->qv[q];
    s->work += s->qb[v + 1] - s->qb[v] + 1;
    // Keep feasible prefixes even when the next addition rounds down to the capacity.
    if (!s->exact && a->W <= s->hx->cap && !hx_best(s, a)) s->done = 1;
}
static int hx_fits(const MpHx *H, const HxS *a, size_t v) { return a->W + H->wt[v] <= H->cap; }
static double hx_dens(const MpHx *H, const HxS *a, size_t v) { return -a->g[v] / H->wt[v]; }
static int hx_kcmp(const void *p, const void *q) {   // by density, highest first; ties by index
    const HxK *a = p, *b = q; return a->d != b->d ? (a->d < b->d) - (a->d > b->d) : (a->v > b->v) - (a->v < b->v);
}
static void hx_shuffle(MpS *s, size_t *l, size_t m) { for (size_t i = m; i > 1; i--) { size_t j = mp_below(&s->rng, i - 1), t = l[i - 1]; l[i - 1] = l[j]; l[j] = t; } }
static size_t hx_nfix(const MpHx *H, size_t k1) {
    double a = ((double)k1 - (double)H->kLB) * (1.0 - 1.0 / (0.008 * (double)H->n));
    size_t f = H->kLB + (a > 0 ? (size_t)a : 0);
    return f < k1 ? f : k1;
}
static size_t hx_sorted(MpS *s, const HxS *a) {   // the selected items by density, highest first, in key[]; their count
    MpHx *H = s->hx; size_t m = 0;
    for (size_t v = 0; v < H->n; v++) if (a->x[v]) { H->key[m].d = hx_dens(H, a, v); H->key[m++].v = v; }
    qsort(H->key, m, sizeof *H->key, hx_kcmp);
    s->work += H->n + m;
    return m;
}
static void hx_construct(MpS *s, HxS *a) {
    MpHx *H = s->hx; size_t top[HX_RCL]; double td[HX_RCL];
    while (!mp_late(s, 64)) {
        size_t m = 0;
        for (size_t v = 0; v < H->n; v++) {
            if (a->x[v] || H->ban[v] > H->it || !hx_fits(H, a, v)) continue;
            double d = hx_dens(H, a, v);
            if (m == HX_RCL && d <= td[HX_RCL - 1]) continue;
            size_t i = m < HX_RCL ? m++ : HX_RCL - 1;
            while (i > 0 && td[i - 1] < d) { top[i] = top[i - 1]; td[i] = td[i - 1]; i--; }
            top[i] = v; td[i] = d;
        }
        s->work += H->n;
        if (!m) return;
        double tot = 0, e = 1.0; for (size_t r = 0; r < m; r++) { e *= 0.36787944117144233; tot += e; }
        double u = (double)mp_next(&s->rng) / 4294967296.0 * tot; size_t r = 0; e = 1.0;
        for (; r + 1 < m; r++) { e *= 0.36787944117144233; if ((u -= e) <= 0) break; }
        hx_flip(s, a, top[r]);
    }
}
static void hx_descent(MpS *s, HxS *a) {
    MpHx *H = s->hx; int idle = 0, which = 0;
    while (idle < 2 && !mp_late(s, 16)) {
        int moved = 0; H->n0 = H->n1 = 0;
        for (size_t v = 0; v < H->n; v++) { if (a->x[v]) H->l1[H->n1++] = v; else H->l0[H->n0++] = v; }
        hx_shuffle(s, H->l0, H->n0); s->work += H->n;
        if (!which) {
            for (size_t p = 0; p < H->n0 && !moved; p++) { size_t i = H->l0[p];
                if (H->ban[i] <= H->it && hx_fits(H, a, i) && a->g[i] < -MP_OPT) { hx_flip(s, a, i); moved = 1; } }
        } else {
            hx_shuffle(s, H->l1, H->n1);
            for (size_t p = 0; p < H->n0 && !moved; p++) { size_t i = H->l0[p], j = SIZE_MAX;
                if (!(p & 31) && mp_past(s)) return;
                if (H->ban[i] > H->it) continue;
                for (size_t q = s->qb[i]; q < s->qb[i + 1]; q++) H->buf[s->qc[q]] = s->qv[q];
                for (size_t r = 0; r < H->n1; r++) { size_t u = H->l1[r];
                    if (a->W - H->wt[u] + H->wt[i] > H->cap) continue;
                    if (a->g[i] - a->g[u] - H->buf[u] < -MP_OPT) { j = u; s->work += r; break; } }
                for (size_t q = s->qb[i]; q < s->qb[i + 1]; q++) H->buf[s->qc[q]] = 0;
                s->work += 2 * (s->qb[i + 1] - s->qb[i]) + (j == SIZE_MAX ? H->n1 : 0);
                if (j != SIZE_MAX) { hx_flip(s, a, j); hx_flip(s, a, i); moved = 1; }
            }
        }
        idle = moved ? 0 : idle + 1; which ^= 1;
    }
}
static void hx_row(MpS *s, size_t slot, size_t v, double sc) {   // v's couplings into slot's row (sc 1), or out of it (sc 0)
    double *r = s->hx->row + slot * s->nv;
    for (size_t q = s->qb[v]; q < s->qb[v + 1]; q++) r[s->qc[q]] = sc * s->qv[q];
    s->work += s->qb[v + 1] - s->qb[v];
}
// Search swaps of xp's free items (initial stamp 0) below bk's objective. Keep every feasible improvement.
static void hx_tabu(MpS *s, HxS *a, HxS *bk) {
    MpHx *H = s->hx; size_t n = H->n; double fmin = bk->f;
    H->n0 = H->n1 = 0;
    for (size_t v = 0; v < n; v++) { if (!a->x[v]) H->l0[H->n0++] = v; else if (!H->stamp[v]) H->l1[H->n1++] = v; }
    if (H->n1 > H->cap1) { H->cap1 = H->n1; H->row = realloc(H->row, H->n1 * n * sizeof(double)); }
    memset(H->row, 0, H->n1 * n * sizeof(double)); s->work += n + H->n1 * n;
    for (size_t r = 0; r < H->n1; r++) {
        if (!(r & 31) && mp_past(s)) return;
        hx_row(s, r, H->l1[r], 1.0);
    }
    TabuWalk walk = {H->stamp, 1};
    int left = HX_RUN;
    while (left && !mp_late(s, 16)) {
        TabuMove move = TABU_EMPTY;
        for (size_t r = 0; r < H->n1; r++) {
            if (!(r & 31) && mp_past(s)) { s->work += r * H->n0; return; }
            size_t j = H->l1[r]; const double *rj = H->row + r * n; double base = a->f - a->g[j], wb = a->W - H->wt[j];
            for (size_t p = 0; p < H->n0; p++) {
                size_t i = H->l0[p]; double fr = base + a->g[i] - rj[i];
                if (fr >= fmin - MP_OPT) continue;
                double v = wb + H->wt[i] - H->cap; int64_t key = 0;
                if (v > 0) memcpy(&key, &v, sizeof key);   // positive binary64 bits preserve fractional excess order
                int blocked = tabu_active(&walk, j, 0) && tabu_active(&walk, i, 0);
                tabu_offer(&move, p, r, 0, (TabuPrice){key, fr, blocked, !key}, NULL, NULL);
            }
        }
        s->work += H->n0 * H->n1 + 1;
        if (move.a < 0) return;
        size_t bi = move.a, bj = move.b;
        size_t i = H->l0[bi], j = H->l1[bj];
        hx_flip(s, a, j); hx_flip(s, a, i);
        H->l0[bi] = j; H->l1[bj] = i; hx_row(s, bj, j, 0.0); hx_row(s, bj, i, 1.0);
        if (move.best.record) {
            fmin = a->f; hx_copy(s, bk, a);
            walk.step += left; left = HX_RUN;   // all stamps expire at the same step
        } else {
            walk = tabu_commit(walk, i, j, left, left);
            // Limit failed swaps to one per free position so small hyperplanes get more starts.
            if (HX_RUN - --left >= H->n1) return;
        }
    }
}
static int hx_best(MpS *s, const HxS *a) {   // keep only feasible improvements, even at a rounded tie
    if (s->found && a->f >= s->best_obj) return 1;
    if (!s->exact) {
        ExactSum slack = {0};
        exact_add(slack, s->hx->cap);
        for (size_t v = 0; v < s->nv; v++) if (a->x[v]) exact_add(slack, -s->hx->wt[v]);
        s->work += s->nv;
        if (exact_negative(slack)) return 1;
    }
    double f = 0;
    for (size_t v = 0; v < s->nv; v++) if (a->x[v]) f += (s->c0[v] + a->g[v]) / 2;
    if (s->found && f >= s->best_obj) return 1;
    for (size_t v = 0; v < s->nv; v++) s->bx[v] = a->x[v];
    s->work += s->nv; s->bxl = 0; s->nbx = 0; s->found = 1; s->best_obj = f; s->last_improve = s->step;
    return f > s->stop_at;
}
// At a new best, exchange up to three items on each side of the density cutoff together. Even an exchange
// that preserves weight can have no improving first swap. Keep the chain and its perturbation on their own point.
#define HX_CORE 16
#define HX_SETS (HX_CORE + HX_CORE * (HX_CORE - 1) / 2 + HX_CORE * (HX_CORE - 1) * (HX_CORE - 2) / 6)
typedef struct { double w, f; int a[3]; } HxSet;
static int hx_repack(MpS *s, HxS *y) {
    MpHx *H = s->hx; size_t m = y->k;
    // The selected items are already sorted for the perturbation. Keep the densest unselected ones beside them.
    for (size_t v = 0; v < H->n; v++) if (!y->x[v]) H->key[m++] = (HxK){hx_dens(H, y, v), v};
    qsort(H->key + y->k, m - y->k, sizeof *H->key, hx_kcmp); s->work += m + m - y->k;
    enum { N = 2 * HX_CORE + 1 };   // index zero pads a single or pair to a triple
    size_t v[N]; double w[N] = {0}, f[N] = {0}, q[N][N] = {{0}};
    for (int i = 1; i < N; i++) {
        v[i] = H->key[y->k - HX_CORE + i - 1].v;
        int d = i <= HX_CORE ? -1 : 1;
        w[i] = d * H->wt[v[i]]; f[i] = d * y->g[v[i]];
    }
    for (int i = 1; i < N; i++) {
        for (int p = s->qb[v[i]]; p < s->qb[v[i] + 1]; p++) H->buf[s->qc[p]] = s->qv[p];
        for (int j = 1; j < N; j++) q[i][j] = H->buf[v[j]];
        for (int p = s->qb[v[i]]; p < s->qb[v[i] + 1]; p++) H->buf[s->qc[p]] = 0;
        s->work += 2 * (s->qb[v[i] + 1] - s->qb[v[i]]) + N;
    }
    HxSet sets[2][HX_SETS];
    for (int side = 0; side < 2; side++) {
        int n = 0, first = 1 + side * HX_CORE;
        for (int i = first; i < first + HX_CORE; i++)
            for (int j = 0; j < i; j = j ? j + 1 : first)
                for (int k = 0; !k || k < j; k = k ? k + 1 : first)
                    sets[side][n++] = (HxSet){w[i] + w[j] + w[k], f[i] + f[j] + f[k] + q[i][j] + q[i][k] + q[j][k], {i, j, k}};
        s->work += n;
    }
    // A pair flipped on the same side adds its coupling, one across sides subtracts it. The latter
    // corrections are nonnegative, so only check them for promising pairs of sets.
    double best = -MP_OPT, room = H->cap - y->W; HxSet *out = NULL, *in = NULL;
    for (HxSet *a = sets[0]; a < sets[0] + HX_SETS; a++) {
        if (s->work >= s->end || (!((a - sets[0]) & 31) && mp_past(s))) break;
        s->work += HX_SETS;
        for (HxSet *b = sets[1]; b < sets[1] + HX_SETS; b++) {
            double df = a->f + b->f;
            if (df >= best || a->w + b->w > room) continue;
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) df -= q[a->a[i]][b->a[j]];
            if (df < best) { best = df; out = a; in = b; }
        }
    }
    if (!out) return 1;
    for (int i = 0; i < 3; i++) if (out->a[i]) hx_flip(s, y, v[out->a[i]]);
    for (int i = 0; i < 3; i++) if (in->a[i]) hx_flip(s, y, v[in->a[i]]);
    return hx_best(s, y);
}
static void hx_build(MpS *s) {
    MpHx *H = s->hx = calloc(1, sizeof(MpHx)); size_t n = s->nv;
    H->n = n; H->cap = s->cst[1]; H->wt = malloc(n * sizeof(double));
    for (size_t q = s->cb[1]; q < s->cb[2]; q++) H->wt[s->cv[q]] = s->cc[q];
    double *ws = malloc(n * sizeof(double)); memcpy(ws, H->wt, n * sizeof(double)); qsort(ws, n, sizeof(double), dbl_asc);
    double t = 0; for (size_t i = n; i-- > 0 && t + ws[i] <= H->cap;) { t += ws[i]; H->kLB++; }
    free(ws);
    hx_new(H, &H->xp); hx_new(H, &H->xb); hx_new(H, &H->bk); hx_new(H, &H->y);
    H->ban = calloc(n, sizeof(size_t)); H->l0 = malloc(n * sizeof(size_t)); H->l1 = malloc(n * sizeof(size_t));
    H->stamp = malloc(n * sizeof(*H->stamp));
    H->buf = calloc(n, sizeof(double)); H->key = malloc(n * sizeof(HxK));
}
static void hx_free(MpS *s) {
    MpHx *H = s->hx; if (!H) return;
    HxS *p[] = {&H->xp, &H->xb, &H->bk, &H->y}; for (int i = 0; i < 4; i++) { free(p[i]->x); free(p[i]->g); }
    void *q[] = {H->wt, H->ban, H->l0, H->l1, H->stamp, H->buf, H->key, H->row};
    for (size_t i = 0; i < sizeof q / sizeof *q; i++) free(q[i]);
    free(H);
}
static void hx_start(MpS *s) {   // the construction from zero and the descent: the first local best
    MpHx *H = s->hx; HxS *a = &H->xp;
    memset(a->x, 0, H->n); memcpy(a->g, s->c0, H->n * sizeof(double)); a->f = a->W = 0; a->k = 0; s->work += H->n;
    hx_construct(s, a); hx_descent(s, a); hx_copy(s, &H->xb, a);
    hx_best(s, a);
}
static int hx_iterate(MpS *s) {   // one iteration (cut at the deadline); 0 once the stop is reached
    MpHx *H = s->hx;
    for (;;) {
        size_t m = hx_sorted(s, &H->xp), nf = hx_nfix(H, m);
        memset(H->stamp, 0, H->n * sizeof(*H->stamp));
        for (size_t r = 0; r < nf; r++) H->stamp[H->key[r].v] = INT64_MAX;
        s->work += H->n;
        hx_copy(s, &H->bk, &H->xb);
        hx_tabu(s, &H->xp, &H->bk);
        if (H->bk.f < H->xb.f - MP_OPT) {
            HxS t = H->xb; H->xb = H->bk; H->bk = t;
            if (!hx_best(s, &H->xb)) return 0;
            hx_copy(s, &H->xp, &H->xb);
            if (H->xp.k == H->n) break;
            size_t u = mp_below(&s->rng, H->n - H->xp.k - 1);
            for (size_t v = 0; v < H->n; v++) if (!H->xp.x[v] && !u--) { hx_flip(s, &H->xp, v); break; }
            s->work += H->n;
        } else break;
        if (s->late) return 1;
    }
    if (s->late) return 1;
    HxS *y = &H->y; hx_copy(s, y, &H->xb);   // the perturbation
    size_t m = hx_sorted(s, y), nf = hx_nfix(H, m), t = m - nf < 10 ? m - nf : 10;
    if (s->step == s->last_improve && m >= HX_CORE && H->n - m >= HX_CORE) {
        if (!hx_repack(s, y)) return 0;
        if (s->late) return 1;
        hx_copy(s, y, &H->xb);
    }
    if (t < 1) t = m < 1 ? m : 1;
    size_t sr = t < 3 ? t : 3, cur = H->it + 1;
    for (size_t r = 0; r < t; r++) H->l1[r] = H->key[m - 1 - r].v;   // the t least dense
    hx_shuffle(s, H->l1, t);
    for (size_t r = 0; r < sr; r++) { size_t v = H->l1[r]; hx_flip(s, y, v); H->ban[v] = cur + 1 + mp_below(&s->rng, sr - 1); }
    H->it = cur;
    hx_construct(s, y); hx_descent(s, y);
    HxS sw = H->xb; H->xb = *y; *y = sw;
    hx_copy(s, &H->xp, &H->xb);
    s->step++;
    return hx_best(s, &H->xb);
}

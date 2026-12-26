// A primal-dual interior point method (Mehrotra's predictor-corrector) for the restricted masters of column
// generation: min c x subject to A x = b, 0 <= x <= u (u infinite allowed), columns appended between solves. The
// normal equations A Theta A^T dy = r are formed dense and factored by a dense Cholesky (masters of hundreds of rows);
// a pivot below IP_TINY of its row's diagonal drops that row's direction. A solve stops once the relative gap and the
// primal and dual residuals fall below its tolerance. The next starts from the iterate the last one passed through at
// IP_WS times its tolerance (better centred than its end), a column appended there entering at z = its reduced cost
// at that iterate's duals (at least sqrt(mu)) and x = mu / z (Gondzio's primal-dual column generation: the duals of a
// well-centred, loosely converged iterate price the columns). ip_basis starts a crossover to a simplex basis.
#define IP_STEP 0.995
#define IP_TINY 1e-14
#define IP_WS 10

typedef struct {
    int m, n, cap, nzcap;
    int *cb, *ci; double *cv;            // A by columns
    double *c, *u, *b;
    double *x, *w, *z, *v, *y;           // w = u - x and its dual v (0 for an unbounded column)
    double *M, *th, *rc, *ru, *rx, *rw, *rh, *dx, *dz, *dw, *dv, *ax, *az, *aw, *av, *rb, *dy;
    double mu, pobj, smu, *sx, *sz, *sw, *sv, *sy;   // the stored iterate (sn columns then)
    int sn;
    int64_t work, normal;                // work forming the normal matrix once
} Ip;

#define IP_ARRAYS 20

// the per-column arrays (cap entries each), allocated, grown and freed together
static void ip_arrays(Ip *P, double **out[IP_ARRAYS]) {
    double **a[IP_ARRAYS] = {&P->c, &P->u, &P->x, &P->w, &P->z, &P->v, &P->th, &P->rc, &P->ru, &P->rx, &P->rw, &P->rh,
                             &P->dx, &P->dz, &P->dw, &P->dv, &P->ax, &P->az, &P->aw, &P->av};
    memcpy(out, a, sizeof(a));
}

static Ip *ip_new(int m, const double *b) {
    Ip *P = calloc(1, sizeof(Ip));
    P->m = m; P->cap = 64; P->nzcap = 1024;
    P->b = malloc(sizeof(double) * m); memcpy(P->b, b, sizeof(double) * m);
    P->y = calloc(m, sizeof(double)); P->rb = malloc(sizeof(double) * m); P->dy = malloc(sizeof(double) * m);
    P->M = malloc(sizeof(double) * (size_t)m * m);
    P->cb = malloc(sizeof(int) * (P->cap + 1)); P->cb[0] = 0;
    P->ci = malloc(sizeof(int) * P->nzcap); P->cv = malloc(sizeof(double) * P->nzcap);
    double **a[IP_ARRAYS];
    ip_arrays(P, a);
    for (int i = 0; i < IP_ARRAYS; i++) *a[i] = malloc(sizeof(double) * P->cap);
    return P;
}

static void ip_free(Ip *P) {
    double **a[IP_ARRAYS];
    ip_arrays(P, a);
    for (int i = 0; i < IP_ARRAYS; i++) free(*a[i]);
    free(P->sx); free(P->sz); free(P->sw); free(P->sv); free(P->sy);
    free(P->b); free(P->y); free(P->rb); free(P->dy); free(P->M); free(P->cb); free(P->ci); free(P->cv); free(P);
}

// appends a column: cost c, upper bound u, its nz entries (rows, values)
static void ip_col(Ip *P, double c, double u, int nz, const int *rows, const double *vals) {
    if (P->n == P->cap) {
        P->cap *= 2;
        P->cb = realloc(P->cb, sizeof(int) * (P->cap + 1));
        double **a[IP_ARRAYS];
        ip_arrays(P, a);
        for (int i = 0; i < IP_ARRAYS; i++) *a[i] = realloc(*a[i], sizeof(double) * P->cap);
    }
    int j = P->n++, q0 = P->cb[j];
    while (q0 + nz > P->nzcap) { P->nzcap *= 2; P->ci = realloc(P->ci, sizeof(int) * P->nzcap); P->cv = realloc(P->cv, sizeof(double) * P->nzcap); }
    memcpy(P->ci + q0, rows, sizeof(int) * nz); memcpy(P->cv + q0, vals, sizeof(double) * nz);
    P->cb[j + 1] = q0 + nz;
    P->normal += (int64_t)nz * nz;
    P->c[j] = c; P->u[j] = u;
    if (P->mu > 0) {   // into the last iterate: z its reduced cost at least sqrt(mu), x = mu / z
        double d = c, s = sqrt(P->mu);
        for (int q = q0; q < q0 + nz; q++) d -= vals[q - q0] * P->y[rows[q - q0]];
        P->z[j] = d > s ? d : s;
        P->x[j] = P->mu / P->z[j];
        if (isfinite(u) && P->x[j] > u / 2) P->x[j] = u / 2;
    } else {           // a cold start: x mid-range (1 when unbounded), z and v dual feasible at y = 0
        P->x[j] = isfinite(u) ? u / 2 : 1;
        P->z[j] = fmax(c, 0) + 1;
    }
    if (isfinite(u)) { P->w[j] = u - P->x[j]; P->v[j] = P->mu > 0 ? P->mu / P->w[j] : fmax(-c, 0) + 1; }
    else P->w[j] = P->v[j] = 0;
}

// the dense Cholesky of M (column-major, lower), in place; work in flops
static int ip_chol(Ip *P) {
    int m = P->m;
    double *M = P->M;
    for (int j = 0; j < m; j++) {
        if (!(j & 15) && cpu_expired()) return 0;
        double *cj = M + (size_t)j * m, d0 = cj[j];
        for (int k = 0; k < j; k++) {
            double l = M[(size_t)k * m + j];
            if (l == 0) continue;
            const double *ck = M + (size_t)k * m;
            for (int i = j; i < m; i++) cj[i] -= l * ck[i];
            P->work += m - j;
        }
        if (cj[j] <= IP_TINY * (d0 > 1 ? d0 : 1)) { cj[j] = 1e64; for (int i = j + 1; i < m; i++) cj[i] = 0; continue; }
        double s = sqrt(cj[j]);
        cj[j] = s;
        for (int i = j + 1; i < m; i++) cj[i] /= s;
    }
    return 1;
}

static void ip_back(const Ip *P, double *r) {   // r = M^-1 r by the factor
    int m = P->m;
    const double *M = P->M;
    for (int j = 0; j < m; j++) {
        const double *cj = M + (size_t)j * m;
        double t = r[j] /= cj[j];
        if (t != 0) for (int i = j + 1; i < m; i++) r[i] -= t * cj[i];
    }
    for (int j = m - 1; j >= 0; j--) {
        const double *cj = M + (size_t)j * m;
        double t = r[j];
        for (int i = j + 1; i < m; i++) t -= cj[i] * r[i];
        r[j] = t / cj[j];
    }
}

// the direction for the complementarity targets rx (x z) and rw (w v): into dx, dz, dw, dv and dy
static void ip_dir(Ip *P) {
    int m = P->m, n = P->n;
    memcpy(P->dy, P->rb, sizeof(double) * m);
    for (int j = 0; j < n; j++) {
        double h = P->rc[j] - P->rx[j] / P->x[j];
        if (isfinite(P->u[j])) h += (P->rw[j] - P->v[j] * P->ru[j]) / P->w[j];
        P->rh[j] = h;
        double t = P->th[j] * h;
        for (int q = P->cb[j]; q < P->cb[j + 1]; q++) P->dy[P->ci[q]] += P->cv[q] * t;
    }
    ip_back(P, P->dy);
    for (int j = 0; j < n; j++) {
        double s = -P->rh[j];
        for (int q = P->cb[j]; q < P->cb[j + 1]; q++) s += P->cv[q] * P->dy[P->ci[q]];
        double dx = P->dx[j] = P->th[j] * s;
        P->dz[j] = (P->rx[j] - P->z[j] * dx) / P->x[j];
        if (isfinite(P->u[j])) { P->dw[j] = P->ru[j] - dx; P->dv[j] = (P->rw[j] - P->v[j] * P->dw[j]) / P->w[j]; }
        else P->dw[j] = P->dv[j] = 0;
    }
    P->work += 4 * (int64_t)(P->cb[n] + n) + 2L * m * m;
}

static void ip_steps(const Ip *P, double *ap, double *ad) {
    double a = 1, b = 1;
    for (int j = 0; j < P->n; j++) {
        if (P->dx[j] < 0 && -P->x[j] / P->dx[j] < a) a = -P->x[j] / P->dx[j];
        if (P->dw[j] < 0 && -P->w[j] / P->dw[j] < a) a = -P->w[j] / P->dw[j];
        if (P->dz[j] < 0 && -P->z[j] / P->dz[j] < b) b = -P->z[j] / P->dz[j];
        if (P->dv[j] < 0 && -P->v[j] / P->dv[j] < b) b = -P->v[j] / P->dv[j];
    }
    *ap = a; *ad = b;
}

#define IP_WORK 3   // interior point operations per simplex work unit

// Reserve a complete iteration, including a dense Cholesky and both directions.
static int ip_solve(Ip *P, double eps, int itmax, int64_t left) {
    int m = P->m, n = P->n, it = 0;
    int64_t start = P->work, most = P->normal + 10L * (P->cb[n] + n) + 4L*m*m + (int64_t)m*(m-1)*(m+1)/6;
    P->sn = -1;
    for (;; it++) {
        if ((P->work - start + most) / IP_WORK > left) return -1;
        if (cpu_expired()) return it;
        double nb = 0, nc = 0, pb = 0, pc = 0, pobj = 0, dobj = 0, xz = 0;
        int cnt = 0;
        for (int i = 0; i < m; i++) { P->rb[i] = P->b[i]; nb = fmax(nb, fabs(P->b[i])); dobj += P->b[i] * P->y[i]; }
        for (int j = 0; j < n; j++) {
            double s = P->c[j] - P->z[j] + P->v[j];
            for (int q = P->cb[j]; q < P->cb[j + 1]; q++) { P->rb[P->ci[q]] -= P->cv[q] * P->x[j]; s -= P->cv[q] * P->y[P->ci[q]]; }
            P->rc[j] = s; pc = fmax(pc, fabs(s)); nc = fmax(nc, fabs(P->c[j]));
            pobj += P->c[j] * P->x[j]; xz += P->x[j] * P->z[j]; cnt++;
            if (isfinite(P->u[j])) { P->ru[j] = P->u[j] - P->x[j] - P->w[j]; dobj -= P->u[j] * P->v[j]; xz += P->w[j] * P->v[j]; cnt++; }
            else P->ru[j] = 0;
        }
        for (int i = 0; i < m; i++) pb = fmax(pb, fabs(P->rb[i]));
        P->mu = xz / cnt; P->pobj = pobj;
        P->work += 2 * (int64_t)(P->cb[n] + n);
        if (P->sn < 0 && fabs(pobj - dobj) < IP_WS * eps * (1 + fabs(pobj))) {
            P->sn = n; P->smu = P->mu;
            P->sx = realloc(P->sx, sizeof(double) * n); P->sz = realloc(P->sz, sizeof(double) * n);
            P->sw = realloc(P->sw, sizeof(double) * n); P->sv = realloc(P->sv, sizeof(double) * n); P->sy = realloc(P->sy, sizeof(double) * m);
            memcpy(P->sx, P->x, sizeof(double) * n); memcpy(P->sz, P->z, sizeof(double) * n);
            memcpy(P->sw, P->w, sizeof(double) * n); memcpy(P->sv, P->v, sizeof(double) * n); memcpy(P->sy, P->y, sizeof(double) * m);
        }
        if ((fabs(pobj - dobj) < eps * (1 + fabs(pobj)) && pb < eps * (1 + nb) && pc < eps * (1 + nc)) || it >= itmax) return it;
        double *M = P->M;
        memset(M, 0, sizeof(double) * (size_t)m * m);
        for (int j = 0; j < n; j++) {
            double t = P->th[j] = 1 / (P->z[j] / P->x[j] + (isfinite(P->u[j]) ? P->v[j] / P->w[j] : 0));
            for (int q = P->cb[j]; q < P->cb[j + 1]; q++) for (int s = P->cb[j]; s < P->cb[j + 1]; s++) {
                int r = P->ci[q], c = P->ci[s];
                if (r >= c) M[(size_t)c * m + r] += t * P->cv[q] * P->cv[s];
            }
        }
        P->work += P->normal;
        if (!ip_chol(P)) return it;
        for (int j = 0; j < n; j++) { P->rx[j] = -P->x[j] * P->z[j]; P->rw[j] = -P->w[j] * P->v[j]; }   // the predictor
        ip_dir(P);
        double ap, ad, ma = 0;
        ip_steps(P, &ap, &ad);
        for (int j = 0; j < n; j++) {
            ma += (P->x[j] + ap * P->dx[j]) * (P->z[j] + ad * P->dz[j]);
            if (isfinite(P->u[j])) ma += (P->w[j] + ap * P->dw[j]) * (P->v[j] + ad * P->dv[j]);
        }
        double sg = ma / cnt / P->mu, sm = sg * sg * sg * P->mu;
        memcpy(P->ax, P->dx, sizeof(double) * n); memcpy(P->az, P->dz, sizeof(double) * n);
        memcpy(P->aw, P->dw, sizeof(double) * n); memcpy(P->av, P->dv, sizeof(double) * n);
        for (int j = 0; j < n; j++) {   // the corrector
            P->rx[j] = sm - P->x[j] * P->z[j] - P->ax[j] * P->az[j];
            P->rw[j] = isfinite(P->u[j]) ? sm - P->w[j] * P->v[j] - P->aw[j] * P->av[j] : 0;
        }
        ip_dir(P);
        ip_steps(P, &ap, &ad);
        ap = ap * IP_STEP; ad = ad * IP_STEP;
        for (int j = 0; j < n; j++) {
            P->x[j] += ap * P->dx[j]; P->z[j] += ad * P->dz[j];
            if (isfinite(P->u[j])) { P->w[j] += ap * P->dw[j]; P->v[j] += ad * P->dv[j]; }
        }
        for (int i = 0; i < m; i++) P->y[i] += ad * P->dy[i];
    }
}

// a crossover's start: the columns in order of x / z (w / v nearer the upper bound), largest first, kept while
// linearly independent (dense elimination), into bs (at most m); rows[i] = 1 for each row they pivot on. Returns
// their count; a basis is completed by the logicals of the other rows.
typedef struct { double s; int j; } IpRank;

static int ip_rcmp(const void *p, const void *q) { double a = ((const IpRank *)p)->s, b = ((const IpRank *)q)->s; return (a < b) - (a > b); }

static int ip_basis(Ip *P, int *bs, uint8_t *rows) {
    int m = P->m, n = P->n, k = 0, *pr = malloc(sizeof(int) * m);
    double *U = malloc(sizeof(double) * (size_t)m * m), *a = malloc(sizeof(double) * m);
    IpRank *ord = malloc(sizeof(IpRank) * n);
    for (int j = 0; j < n; j++) {
        int up = isfinite(P->u[j]) && P->w[j] < P->x[j];
        ord[j].s = up ? P->w[j] / P->v[j] : P->x[j] / P->z[j]; ord[j].j = j;
    }
    qsort(ord, n, sizeof(IpRank), ip_rcmp);
    memset(rows, 0, m);
    for (int t = 0; t < n && k < m; t++) {
        int j = ord[t].j;
        memset(a, 0, sizeof(double) * m);
        for (int q = P->cb[j]; q < P->cb[j + 1]; q++) a[P->ci[q]] = P->cv[q];
        for (int l = 0; l < k; l++) {
            double f = a[pr[l]];
            if (f == 0) continue;
            const double *u = U + (size_t)l * m;
            for (int i = 0; i < m; i++) a[i] -= f * u[i];
        }
        int p = -1; double big = 1e-7;
        for (int i = 0; i < m; i++) if (!rows[i] && fabs(a[i]) > big) { big = fabs(a[i]); p = i; }
        P->work += (int64_t)(k + 1) * m;
        if (p < 0) continue;
        double s = 1 / a[p];
        for (int i = 0; i < m; i++) U[(size_t)k * m + i] = a[i] * s;
        pr[k] = p; rows[p] = 1; bs[k++] = j;
    }
    free(U); free(a); free(ord); free(pr);
    return k;
}

static void ip_restore(Ip *P) {   // back to the iterate stored in the last solve
    if (P->sn <= 0) return;
    int n = P->sn;
    memcpy(P->x, P->sx, sizeof(double) * n); memcpy(P->z, P->sz, sizeof(double) * n);
    memcpy(P->w, P->sw, sizeof(double) * n); memcpy(P->v, P->sv, sizeof(double) * n); memcpy(P->y, P->sy, sizeof(double) * P->m);
    P->mu = P->smu;
}

// The bounded master has singleton shortfall columns followed by groups
// with sum one. For an interior solve add a surplus to each covering row.
// Its open group columns need no upper bound beyond the group equality.
static void ip_append(Ip *P, MtColumns p, int first) {
    int rows[p.width];
    double unit[p.width];
    for (int i = 0; i < p.width; i++) unit[i] = 1;
    for (int j = first; j < p.n; j++) if (p.open(p.ctx, j)) {
        int k = p.rows(p.ctx, j, rows);
        ip_col(P, p.cost[j], INFINITY, k, rows, unit);
    }
}

static Ip *ip_master(const Mt *L, MtColumns p, int cover, int *map, int *ns) {
    Ip *P = ip_new(L->m, L->lb + L->n);
    double one = 1, neg = -1;
    for (int r = 0; r < cover; r++) {
        for (int i = L->rb[r]; i < L->rb[r+1] && L->rc[i] < p.offset; i++) {
            int j = L->rc[i];
            if (!L->bup[j]) continue;
            map[P->n] = j;
            ip_col(P, L->cost[j], L->bup[j], 1, &r, &one);
        }
        map[P->n] = -1 - r;
        ip_col(P, 0, INFINITY, 1, &r, &neg);
    }
    *ns = P->n;
    ip_append(P, p, 0);
    return P;
}

// Crossover at an unrestricted root. The surplus variables become logicals.
static MtBasis ip_cross(Ip *P, MtColumns p, int ns, const int *map) {
    MtBasis b = {.n = p.offset + p.n, .head = malloc(sizeof(int32_t) * P->m)};
    uint8_t *rows = malloc(P->m);
    int k = ip_basis(P, b.head, rows);
    for (int i = 0; i < k; i++) {
        int v = b.head[i];
        b.head[i] = v >= ns ? p.offset + v - ns : map[v] >= 0 ? map[v] : b.n - 1 - map[v];
    }
    for (int i = 0; i < P->m; i++) if (!rows[i]) b.head[k++] = b.n + i;
    free(rows);
    return b;
}

typedef struct {
    void *ctx;
    Mtree **tree;
    MtColumns (*pool)(void *);
    int64_t (*left)(void *);
    void (*resolve)(void *, int64_t);
    double (*price)(void *, const double *, const double *, int);
    double *y, *centre, mix;
} MtPricing;

#define IP_MIN 1e-6

// Price an implicit master. Only a complete oracle pass can improve the
// lower bound. When smoothing stalls, retry at the solver's own prices.
// An interior root takes both passes and tightens its gap as the bound rises.
static double mt_generate(MtPricing *g, Ip *ip, int root, int rounds, double cut, int64_t limit) {
    double eps = 0.1, bound = -INFINITY;
    MtColumns p = g->pool(g->ctx);
    for (int round = 0; *p.work + (*g->tree)->L->work < limit && g->left(g->ctx) > 0 && !cpu_expired(); round++) {
        Mt *L = (*g->tree)->L;
        int first = p.n;
        if (ip) {
            int64_t w = ip->work;
            int it = ip_solve(ip, eps, 300, g->left(g->ctx));
            *p.work += (ip->work - w) / IP_WORK;
            if (it < 0 || cpu_expired()) break;
        }
        double z = ip ? ip->pobj : mt_objective(L);
        const double *dual = ip ? ip->y : L->y;
        for (double a = root && bound > -INFINITY ? g->mix : 0;; a = 0) {
            for (int i = 0; i < L->m; i++) g->y[i] = a ? a * g->centre[i] + (1 - a) * dual[i] : dual[i];
            double v = g->price(g->ctx, g->y, dual, first);
            if (g->left(g->ctx) <= 0 || cpu_expired()) return bound;
            if (v > bound) {
                bound = v;
                if (root) memcpy(g->centre, g->y, sizeof(double) * L->m);
            }
            p = g->pool(g->ctx);   // the oracle may have grown the pool
            if (!a || (p.n > first && !ip)) break;
        }
        if (bound >= cut) break;
        if (p.n == first) {
            if (!ip || eps <= IP_MIN || z - bound < 1e-4 * fabs(z)) break;
            eps = fmax(IP_MIN, eps / 10);
            continue;
        }
        if (ip) {
            ip_restore(ip);
            ip_append(ip, p, first);
            eps = fmin(eps, fmax(IP_MIN, (z - bound) / (10 * fabs(z))));
        } else g->resolve(g->ctx, limit - *p.work);
        if (rounds ? round + 1 >= rounds : z - bound < 1e-4 * fabs(z)) break;
    }
    return bound;
}

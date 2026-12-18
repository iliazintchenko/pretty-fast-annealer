// Split-delivery routes over whole visits: a customer may be visited by several routes, each delivering part of its
// demand. Ruin a region of whole customers, recreate each by its cheapest cover of the demand, drop visits whose
// amount the customer's other routes absorb, 2-opt the routes touched; annealing on the clock. Between iterations,
// a region of routes (linked by the customers they share, or a sector around the depot) is re-solved by a walk of
// its own.
#include "common.c"
#include <math.h>
#include <string.h>

typedef struct {
    int N, M, Q, K;                  // nodes (0 the depot), route slots, capacity, neighbours a customer
    const double *D; const int *dem; const int *nn;
    int *len, *load; double *dist;   // per slot (len 0: free)
    int *cu, *am;                    // slot r's visits: cu[r * N + i], am[r * N + i]
    int *un;                         // amount not delivered, per customer
    int *stamp, it, *tl, nt, *bl, *bload, *bcu, *bam; double *bdist;   // slots touched this iteration, as they were
    int *tc, *ta, *pos;              // a tail in a 2-opt* move; per customer its position on a route (-1: none)
    double cost, deadline;
} Sd;

static inline int sd_expired(const Sd *s) { return s->deadline > 0 && cpu_now() >= s->deadline; }

#define SD_INTER 64   // at most this many moves between routes an iteration
#define SD_REGION_ITERS 50   // a region walk's iterations a visit of the region
#define SD_WEDGE 0.5   // the share of regions taken as a sector around the depot
#define SDD(s, a, b) ((s)->D[(size_t)(a) * (s)->N + (b)])

static void sd_touch(Sd *s, int r) {
    if (s->stamp[r] == s->it) return;
    s->stamp[r] = s->it;
    int t = s->nt++; size_t o = (size_t)t * s->N, p = (size_t)r * s->N;
    s->tl[t] = r; s->bl[t] = s->len[r]; s->bload[t] = s->load[r]; s->bdist[t] = s->dist[r];
    memcpy(s->bcu + o, s->cu + p, s->len[r] * sizeof(int)); memcpy(s->bam + o, s->am + p, s->len[r] * sizeof(int));
}

static void sd_undo(Sd *s) {
    for (int t = 0; t < s->nt; t++) {
        int r = s->tl[t]; size_t o = (size_t)t * s->N, p = (size_t)r * s->N;
        s->len[r] = s->bl[t]; s->load[r] = s->bload[t]; s->dist[r] = s->bdist[t];
        memcpy(s->cu + p, s->bcu + o, s->len[r] * sizeof(int)); memcpy(s->am + p, s->bam + o, s->len[r] * sizeof(int));
    }
    s->nt = 0;
}

static inline int sd_at(const Sd *s, int r, int i) { return (i < 0 || i >= s->len[r]) ? 0 : s->cu[(size_t)r * s->N + i]; }

static void sd_remove(Sd *s, int r, int i) {   // visit i of route r out; its amount back to the customer
    sd_touch(s, r);
    int *c = s->cu + (size_t)r * s->N, *a = s->am + (size_t)r * s->N, v = c[i];
    int p = sd_at(s, r, i - 1), q = sd_at(s, r, i + 1);
    double dl = SDD(s, p, q) - SDD(s, p, v) - SDD(s, v, q);
    s->dist[r] += dl; s->cost += dl; s->load[r] -= a[i]; s->un[v] += a[i];
    memmove(c + i, c + i + 1, (s->len[r] - i - 1) * sizeof(int));
    memmove(a + i, a + i + 1, (s->len[r] - i - 1) * sizeof(int));
    if (--s->len[r] == 0) { s->cost -= s->dist[r]; s->dist[r] = 0.0; }
}

static void sd_insert(Sd *s, int r, int i, int v, int x) {   // v at position i of route r, delivering x
    sd_touch(s, r);
    int *c = s->cu + (size_t)r * s->N, *a = s->am + (size_t)r * s->N, p = sd_at(s, r, i - 1), q = sd_at(s, r, i);
    double dl = SDD(s, p, v) + SDD(s, v, q) - SDD(s, p, q);
    s->dist[r] += dl; s->cost += dl; s->load[r] += x; s->un[v] -= x;
    memmove(c + i + 1, c + i, (s->len[r] - i) * sizeof(int)); memmove(a + i + 1, a + i, (s->len[r] - i) * sizeof(int));
    c[i] = v; a[i] = x; s->len[r]++;
}

static int sd_find(const Sd *s, int r, int v) {
    const int *c = s->cu + (size_t)r * s->N;
    for (int i = 0; i < s->len[r]; i++) if (c[i] == v) return i;
    return -1;
}

static void sd_give(Sd *s, int r, int i, int x) {   // visit i of route r delivers x more (x < 0: less)
    sd_touch(s, r);
    int v = s->cu[(size_t)r * s->N + i];
    s->am[(size_t)r * s->N + i] += x; s->load[r] += x; s->un[v] -= x;
}

static double sd_place(const Sd *s, int r, int v, int *pos) {   // cheapest insertion of v in route r (0 if on it)
    const int *c = s->cu + (size_t)r * s->N;
    double best = INFINITY; int bp = 0, p = 0;
    for (int i = 0; i <= s->len[r]; i++) {
        int q = i < s->len[r] ? c[i] : 0;
        if (q == v) { *pos = -1 - i; return 0.0; }
        double dl = SDD(s, p, v) + SDD(s, v, q) - SDD(s, p, q);
        if (dl < best) { best = dl; bp = i; }
        p = q;
    }
    *pos = bp;
    return best;
}

// v's undelivered amount placed: the cheaper of the cheapest single route that takes it all and the greedy cover by
// cost per unit (a fresh route always offered: 2 d(0, v) for up to Q); a route already visiting v adds at no distance.
static void sd_recreate(Sd *s, int v, double *ca, int *sp, int *ps, int *pick) {
    int R = 0, free_slot = -1;
    for (int r = 0; r < s->M; r++) {
        if (s->len[r] == 0) { if (free_slot < 0) free_slot = r; continue; }
        if (s->load[r] >= s->Q) continue;
        ca[R] = sd_place(s, r, v, &ps[R]); sp[R] = s->Q - s->load[r]; pick[R] = r; R++;
    }
    double fresh = free_slot >= 0 ? 2.0 * SDD(s, 0, v) : INFINITY;
    int rem = s->un[v];
    // single route
    double one = rem <= s->Q ? fresh : INFINITY; int oi = rem <= s->Q && free_slot >= 0 ? -1 : -2;
    for (int k = 0; k < R; k++) if (sp[k] >= rem && ca[k] < one) { one = ca[k]; oi = k; }
    // greedy cover, simulated on a copy of the spares (a used route leaves the list)
    double tot = 0.0; int left = rem, used[64], nu = 0;
    for (int k = 0; k < R; k++) ps[R + k] = sp[k];
    while (left > 0) {
        double br = fresh / (left < s->Q ? left : s->Q); int bk = -1;
        for (int k = 0; k < R; k++) if (ps[R + k] > 0) {
            int t = ps[R + k] < left ? ps[R + k] : left;
            double q = ca[k] / t;
            if (q < br) { br = q; bk = k; }
        }
        if (bk < 0) { int t = left < s->Q ? left : s->Q; tot += fresh; left -= t; continue; }
        int t = ps[R + bk] < left ? ps[R + bk] : left;
        tot += ca[bk]; left -= t; ps[R + bk] = 0;
        if (nu == 64) { tot = INFINITY; break; }
        used[nu++] = bk;
    }
    if (oi != -2 && one <= tot) {
        if (oi == -1) { sd_insert(s, free_slot, 0, v, rem); return; }
        int r = pick[oi];
        if (ps[oi] < 0) sd_give(s, r, -1 - ps[oi], rem); else sd_insert(s, r, ps[oi], v, rem);
        return;
    }
    for (int u = 0; u < nu; u++) {   // the chosen routes in the greedy's order; insertions in different routes
        int k = used[u], r = pick[k], t = sp[k] < s->un[v] ? sp[k] : s->un[v];
        if (ps[k] < 0) sd_give(s, r, -1 - ps[k], t); else sd_insert(s, r, ps[k], v, t);
    }
    // No insertion frees an earlier slot. Any undelivered remainder makes the caller reject the move.
    if (free_slot >= 0)
        for (int r = free_slot; r < s->M && s->un[v] > 0; r++)
            if (!s->len[r]) sd_insert(s, r, 0, v, s->un[v] < s->Q ? s->un[v] : s->Q);
}

// Free up to x units of route r by moving amounts of its other split customers (not v) to their other routes' spare
// (a visit left empty leaves the route).
static int sd_free(Sd *s, int r, int v, int x) {
    int got = 0;
    for (int i = 0; i < s->len[r] && got < x; i++) {
        int c = s->cu[(size_t)r * s->N + i];
        if (c == v) continue;
        for (int q = 0; q < s->M && got < x; q++) {
            if (q == r || s->len[q] == 0 || s->load[q] >= s->Q) continue;
            int j = sd_find(s, q, c);
            if (j < 0) continue;
            int a = s->am[(size_t)r * s->N + i], t = s->Q - s->load[q];
            if (t > a) t = a;
            if (t > x - got) t = x - got;
            if (t <= 0) continue;
            sd_give(s, q, j, t); sd_give(s, r, i, -t); got += t;
            if (s->am[(size_t)r * s->N + i] == 0) { sd_remove(s, r, i); i--; break; }
        }
    }
    return got;
}

// Single visits at capacity have no room to receive a delivery or another customer to move out.
// The only nontrivial tail exchange would combine two such visits on one vehicle.
static int sd_full_singles(const Sd *s, const int *rs, int n) {
    for (int i = 0; i < n; i++) {
        int r = rs[i];
        if (s->len[r] && (s->len[r] != 1 || s->load[r] != s->Q)) return 0;
    }
    return 1;
}

// v's visits, largest detour first: a visit leaves when v's other routes absorb its amount, from their spare or
// spare freed by one move of another split customer's amount; else its amount shrinks by what they absorb.
static void sd_drop(Sd *s, int v, int *rs, double *sv) {
    int nv = 0;
    for (int r = 0; r < s->M; r++) if (s->len[r] && sd_find(s, r, v) >= 0) rs[nv++] = r;
    if (nv < 2 || sd_full_singles(s, rs, nv)) return;
    for (int k = 0; k < nv; k++) {
        int i = sd_find(s, rs[k], v);
        int p = sd_at(s, rs[k], i - 1), q = sd_at(s, rs[k], i + 1);
        sv[k] = SDD(s, p, v) + SDD(s, v, q) - SDD(s, p, q);
    }
    for (int a = 1; a < nv; a++) for (int b = a; b > 0 && sv[b] > sv[b - 1]; b--) {
        double t = sv[b]; sv[b] = sv[b - 1]; sv[b - 1] = t; int u = rs[b]; rs[b] = rs[b - 1]; rs[b - 1] = u;
    }
    for (int k = 0; k < nv; k++) {
        int r = rs[k];
        if (r < 0 || sv[k] <= 1e-9) continue;
        int i = sd_find(s, r, v), need = s->am[(size_t)r * s->N + i];
        for (int pass = 0; pass < 2 && need > 0; pass++)
            for (int u = 0; u < nv && need > 0; u++) {
                int q = rs[u];
                if (q < 0 || q == r) continue;
                if (pass) sd_free(s, q, v, need < s->Q ? need : s->Q);
                int t = s->Q - s->load[q];
                if (t > need) t = need;
                if (t <= 0) continue;
                sd_give(s, q, sd_find(s, q, v), t); sd_give(s, r, i, -t); need -= t;
            }
        if (need == 0) { sd_remove(s, r, i); rs[k] = -1; }
    }
}

static void sd_two_opt(Sd *s, int r) {   // first improvement until none
    int *c = s->cu + (size_t)r * s->N, *a = s->am + (size_t)r * s->N, n = s->len[r];
    for (int more = 1; more; ) {
        more = 0;
        for (int i = 0; i < n - 1; i++) {
            if (n >= 64 && !(i & 63) && sd_expired(s)) return;
            for (int j = i + 1; j < n; j++) {
                int p = i ? c[i - 1] : 0, q = j + 1 < n ? c[j + 1] : 0;
                double dl = SDD(s, p, c[j]) + SDD(s, c[i], q) - SDD(s, p, c[i]) - SDD(s, c[j], q);
                if (dl < -1e-9) {
                    sd_touch(s, r);
                    for (int x = i, y = j; x < y; x++, y--) { int t = c[x]; c[x] = c[y]; c[y] = t; t = a[x]; a[x] = a[y]; a[y] = t; }
                    s->dist[r] += dl; s->cost += dl; more = 1;
                }
            }
        }
    }
}

static void sd_redist(Sd *s, int r) {   // route r's length and load recomputed after a move between routes
    const int *c = s->cu + (size_t)r * s->N, *a = s->am + (size_t)r * s->N;
    double d = 0.0; int p = 0, l = 0;
    for (int i = 0; i < s->len[r]; i++) { d += SDD(s, p, c[i]); p = c[i]; l += a[i]; }
    if (s->len[r]) d += SDD(s, p, 0);
    s->cost += d - s->dist[r]; s->dist[r] = d; s->load[r] = l;
}

// One improving move between two of the routes rs[0..n): a visit relocated whole (into the other route's visit of
// the same customer at no distance, or at its cheapest place), or 2-opt* (tails exchanged), within capacity, no
// customer twice on a route. Returns 1 if a move was made.
static int sd_inter(Sd *s, const int *rs, int n) {
    int N = s->N, Q = s->Q, *pos = s->pos;
    if (sd_full_singles(s, rs, n)) return 0;
    for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) {
        if (n >= 64 && !y && sd_expired(s)) return 0;
        int r = rs[x], q = rs[y];
        if (r == q || !s->len[r] || !s->len[q]) continue;
        int *c = s->cu + (size_t)r * N, *a = s->am + (size_t)r * N, *e = s->cu + (size_t)q * N, *b = s->am + (size_t)q * N;
        int lr = s->len[r], lq = s->len[q];
        for (int j = 0; j < lq; j++) pos[e[j]] = j;
        for (int i = 0; i < lr; i++) {   // relocate visit i of r into q
            if (lr >= 64 && !(i & 63) && sd_expired(s)) break;
            int v = c[i], p = i ? c[i - 1] : 0, w = i + 1 < lr ? c[i + 1] : 0;
            double g = SDD(s, p, v) + SDD(s, v, w) - SDD(s, p, w);
            if (g <= 1e-9) continue;
            if (pos[v] >= 0) {
                if (Q - s->load[q] < a[i]) continue;
                b[pos[v]] += a[i]; a[i] = 0;
            } else {
                if (s->load[q] + a[i] > Q) continue;
                int ip; double ins = sd_place(s, q, v, &ip);
                if (ins >= g - 1e-9) continue;
                memmove(e + ip + 1, e + ip, (lq - ip) * sizeof(int)); memmove(b + ip + 1, b + ip, (lq - ip) * sizeof(int));
                e[ip] = v; b[ip] = a[i]; s->len[q]++;
            }
            memmove(c + i, c + i + 1, (lr - i - 1) * sizeof(int)); memmove(a + i, a + i + 1, (lr - i - 1) * sizeof(int));
            s->len[r]--;
            for (int j = 0; j < s->len[q]; j++) pos[e[j]] = -1;
            sd_redist(s, r); sd_redist(s, q);
            return 1;
        }
        if (x < y) {   // 2-opt*: r = c[..i] + e[j+1..], q = e[..j] + c[i+1..]
            int pr = 0;
            for (int i = -1; i < lr; i++) {
                if (lr >= 64 && !((i + 1) & 63) && sd_expired(s)) break;
                if (i >= 0) pr += a[i];
                int ci = i >= 0 ? c[i] : 0, cn = i + 1 < lr ? c[i + 1] : 0, pq = 0;
                for (int j = -1; j < lq; j++) {
                    if (j >= 0) pq += b[j];
                    if ((i < 0 && j < 0) || (i == lr - 1 && j == lq - 1)) continue;
                    int ej = j >= 0 ? e[j] : 0, en = j + 1 < lq ? e[j + 1] : 0;
                    double dl = SDD(s, ci, en) + SDD(s, ej, cn) - SDD(s, ci, cn) - SDD(s, ej, en);
                    if (dl >= -1e-9 || pr + s->load[q] - pq > Q || pq + s->load[r] - pr > Q) continue;
                    int dup = 0;
                    for (int k = 0; k < lr && !dup; k++) if (pos[c[k]] >= 0) dup = (k <= i) != (pos[c[k]] <= j);
                    if (dup) continue;
                    int *tc = s->tc, *ta = s->ta, tl = lr - i - 1;
                    memcpy(tc, c + i + 1, tl * sizeof(int)); memcpy(ta, a + i + 1, tl * sizeof(int));
                    memcpy(c + i + 1, e + j + 1, (lq - j - 1) * sizeof(int)); memcpy(a + i + 1, b + j + 1, (lq - j - 1) * sizeof(int));
                    memcpy(e + j + 1, tc, tl * sizeof(int)); memcpy(b + j + 1, ta, tl * sizeof(int));
                    s->len[r] = i + 1 + lq - j - 1; s->len[q] = j + 1 + tl;
                    for (int k = 0; k < s->len[q]; k++) pos[e[k]] = -1;
                    for (int k = 0; k < s->len[r]; k++) pos[c[k]] = -1;
                    sd_redist(s, r); sd_redist(s, q);
                    return 1;
                }
            }
        }
        for (int j = 0; j < lq; j++) pos[e[j]] = -1;
    }
    return 0;
}

int pfa_sdvrp_rr(int N, const double *D, const int *dem, int Q, int K, const int *nn, int M,
                 int R0, const int *rstart, const int *rcu, const int *ram, long iters, double cpu_end, double t0,
                 int ruin_max, double strings, int region, uint64_t seed, int *out_start, int *out_cu, int *out_am,
                 double *best, long *done);

typedef struct { double a; int v; } SdAng;
static int sd_ang_cmp(const void *x, const void *y) {
    double a = ((const SdAng *)x)->a, b = ((const SdAng *)y)->a;
    return a < b ? -1 : a > b ? 1 : ((const SdAng *)x)->v - ((const SdAng *)y)->v;
}

// A region of the routes re-solved: with wedge, every route through the customers in order of their angle at the
// depot from v0 (a sector around the depot); else the routes reached from v0 through the customers they share, then
// from v0's nearest in turn; until want visits. Their deliveries are a smaller instance, searched afresh by a walk of
// its own (first temperature t0 mean edges of the region, per_visit iterations a visit, room at most: none when room
// is not positive); the region's best replaces it when shorter. Returns the walk's iterations.
// The outer search's process-CPU deadline while a region's walk runs (0: none): the walk stops there, its own schedule
// still read on its iterations.
static _Thread_local double sd_end = 0.0;

static long sd_region(Sd *s, int v0, int want, int wedge, double t0, long per_visit, long room, int ruin_max,
                      double strings, uint64_t seed, int *rs, int *cs, int *loc, int *in) {
    int N = s->N, nr = 0, nv = 0, n = 0, h = 0;
    if (wedge) {
        SdAng *o = malloc((N - 1) * sizeof(SdAng));
        double a = SDD(s, 0, v0);
        for (int v = 1; v < N; v++) {
            double b = SDD(s, 0, v), c = SDD(s, v0, v);
            double x = a > 0 && b > 0 ? (a * a + b * b - c * c) / (2 * a * b) : 1.0;   // the angle's cosine
            o[v - 1].a = acos(x < -1.0 ? -1.0 : x > 1.0 ? 1.0 : x); o[v - 1].v = v;
        }
        qsort(o, N - 1, sizeof(SdAng), sd_ang_cmp);
        for (int k = 0; k < N - 1 && nv < want; k++)
            for (int r = 0; r < s->M && nv < want; r++)
                if (s->len[r] && !in[r] && sd_find(s, r, o[k].v) >= 0) { in[r] = 1; rs[nr++] = r; nv += s->len[r]; }
        free(o);
    }
    for (int k = -1; k < s->K && nv < want; k++) {
        int c = k < 0 ? v0 : s->nn[(size_t)v0 * s->K + k];
        if (!loc[c]) { cs[++n] = c; loc[c] = n; }
        while (h < n && nv < want) {
            int u = cs[++h];
            for (int r = 0; r < s->M && nv < want; r++) {
                if (!s->len[r] || in[r] || sd_find(s, r, u) < 0) continue;
                in[r] = 1; rs[nr++] = r; nv += s->len[r];
                for (int i = 0; i < s->len[r]; i++) {
                    int w = s->cu[(size_t)r * N + i];
                    if (!loc[w]) { cs[++n] = w; loc[w] = n; }
                }
            }
        }
    }
    for (int j = 1; j <= n; j++) loc[cs[j]] = 0;
    n = 0; double c0 = 0.0; int tot = 0;   // the region's customers: those its routes visit
    for (int k = 0; k < nr; k++) {
        int r = rs[k]; in[r] = 0; c0 += s->dist[r];
        for (int i = 0; i < s->len[r]; i++) {
            int w = s->cu[(size_t)r * N + i];
            if (!loc[w]) { cs[++n] = w; loc[w] = n; }
        }
    }
    long its = 0;
    const long walk = per_visit * nv < room ? per_visit * nv : room;   // the walk's iterations
    if (n >= 3 && walk > 0) {
        int n1 = n + 1, K = n - 1 < 40 ? n - 1 : 40;
        cs[0] = 0;
        double *D = malloc((size_t)n1 * n1 * sizeof(double));
        for (int a = 0; a < n1; a++) for (int b = 0; b < n1; b++) D[(size_t)a * n1 + b] = SDD(s, cs[a], cs[b]);
        int *dem = calloc(n1, sizeof(int)), *nn = malloc((size_t)n1 * K * sizeof(int));
        int *st = malloc((nr + 1) * sizeof(int));
        int *cu = malloc(nv * sizeof(int)), *am = malloc(nv * sizeof(int)), *ord = malloc(n * sizeof(int));
        st[0] = 0;
        for (int k = 0; k < nr; k++) {
            int r = rs[k];
            for (int i = 0; i < s->len[r]; i++) {
                int w = loc[s->cu[(size_t)r * N + i]], x = s->am[(size_t)r * N + i];
                cu[st[k] + i] = w; am[st[k] + i] = x; dem[w] += x; tot += x;
            }
            st[k + 1] = st[k] + s->len[r];
        }
        int complete = 1;
        for (int a = 0; a < n1; a++) {   // keep just the K nearest, in stable distance order
            if (!(a & 31) && sd_expired(s)) { complete = 0; break; }
            int m = 0;
            for (int b = 1; b < n1; b++) {
                if (b == a) continue;
                int j = m;
                for (; j > 0 && D[(size_t)a * n1 + ord[j - 1]] > D[(size_t)a * n1 + b]; j--) ord[j] = ord[j - 1];
                ord[j] = b;
                if (m < K) m++;
            }
            memcpy(nn + (size_t)a * K, ord, K * sizeof(int));
        }
        int M = nr + (tot + s->Q - 1) / s->Q + n1, *ost = malloc((M + 1) * sizeof(int));
        int *ocu = malloc((size_t)M * n1 * sizeof(int)), *oam = malloc((size_t)M * n1 * sizeof(int));
        double best;
        int m = complete ? pfa_sdvrp_rr(n1, D, dem, s->Q, K, nn, M, nr, st, cu, am, walk, 0.0, t0,
                                         ruin_max < n ? ruin_max : n, strings, 0, seed, ost, ocu, oam, &best, &its) : 0;
        if (m > 0 && best < c0 - 1e-9) {
            for (int k = 0; k < nr; k++) {
                int r = rs[k];
                s->cost -= s->dist[r]; s->len[r] = 0; s->dist[r] = 0.0; s->load[r] = 0;
            }
            for (int j = 0, f = 0; j < m; j++) {
                int r = j < nr ? rs[j] : -1;
                if (r < 0) { while (s->len[f]) f++; r = f; }
                s->len[r] = ost[j + 1] - ost[j];
                for (int i = 0; i < s->len[r]; i++) {
                    s->cu[(size_t)r * N + i] = cs[ocu[ost[j] + i]]; s->am[(size_t)r * N + i] = oam[ost[j] + i];
                }
                sd_redist(s, r);
            }
        }
        free(D); free(dem); free(nn); free(st); free(cu); free(am); free(ord); free(ost); free(ocu); free(oam);
    }
    for (int j = 1; j <= n; j++) loc[cs[j]] = 0;
    return its;
}

// The search from the routes given (CSR: start, customers, amounts; none: everything recreated). D: N x N with the
// depot 0; nn: per node its K nearest customers. Ends after iters iterations or at cpu_end (process CPU seconds, 0:
// none). Temperature from t0 mean edges of the start to a hundredth of it, geometric in the budget's share spent.
// region > 0: as many iterations again go to region re-solves of about region visits (sd_region). Writes the best
// (out_start of size M + 1, out_cu / out_am of size M * N), returns its route count; *best its length.
int pfa_sdvrp_rr(int N, const double *D, const int *dem, int Q, int K, const int *nn, int M,
                 int R0, const int *rstart, const int *rcu, const int *ram, long iters, double cpu_end, double t0,
                 int ruin_max, double strings, int region, uint64_t seed, int *out_start, int *out_cu, int *out_am,
                 double *best, long *done) {
    Sd s = {0};
    s.N = N; s.M = M; s.Q = Q; s.K = K; s.D = D; s.dem = dem; s.nn = nn;
    s.deadline = cpu_end > 0 ? cpu_end : sd_end;
    size_t MN = (size_t)M * N;
    s.len = calloc(M, sizeof(int)); s.load = calloc(M, sizeof(int)); s.dist = calloc(M, sizeof(double));
    s.cu = malloc(MN * sizeof(int)); s.am = malloc(MN * sizeof(int)); s.un = calloc(N, sizeof(int));
    s.stamp = calloc(M, sizeof(int)); s.tl = malloc(M * sizeof(int)); s.bl = malloc(M * sizeof(int));
    s.bload = malloc(M * sizeof(int)); s.bdist = malloc(M * sizeof(double));
    s.bcu = malloc(MN * sizeof(int)); s.bam = malloc(MN * sizeof(int));
    s.tc = malloc(N * sizeof(int)); s.ta = malloc(N * sizeof(int)); s.pos = malloc(N * sizeof(int));
    for (int v = 0; v < N; v++) s.pos[v] = -1;
    double *ca = malloc(2 * M * sizeof(double)); int *sp = malloc(2 * M * sizeof(int)), *ps = malloc(2 * M * sizeof(int));
    int *pick = malloc(M * sizeof(int)), *U = malloc(N * sizeof(int)), *inU = calloc(N, sizeof(int));
    int *rs = malloc(M * sizeof(int)); double *sv = malloc(M * sizeof(double)), *key = malloc(N * sizeof(double));
    uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 1;
    s.it = 1;
    for (int v = 1; v < N; v++) s.un[v] = dem[v];
    for (int r = 0; r < R0; r++) for (int k = rstart[r]; k < rstart[r + 1]; k++) sd_insert(&s, r, s.len[r], rcu[k], ram[k]);
    for (int v = 1; v < N; v++) if (s.un[v] > 0) sd_recreate(&s, v, ca, sp, ps, pick);
    for (int r = 0; r < M; r++) if (s.len[r]) sd_two_opt(&s, r);
    s.nt = 0;
    int ok = 1;
    for (int v = 1; v < N; v++) if (s.un[v]) ok = 0;
    int edges = 0;
    for (int r = 0; r < M; r++) if (s.len[r]) edges += s.len[r] + 1;
    double t0r = t0;
    t0 *= s.cost / (edges ? edges : 1);   // in mean distance of an edge of the start
    double bestc = ok ? s.cost : INFINITY, tf = t0 / 100.0;
    double cpu0 = cpu_now(), frac = 0.0;
    int nr = 0;
    #define SD_SAVE() do { nr = 0; out_start[0] = 0; \
        for (int r = 0; r < M; r++) if (s.len[r]) { \
            memcpy(out_cu + out_start[nr], s.cu + (size_t)r * N, s.len[r] * sizeof(int)); \
            memcpy(out_am + out_start[nr], s.am + (size_t)r * N, s.len[r] * sizeof(int)); \
            out_start[nr + 1] = out_start[nr] + s.len[r]; nr++; } } while (0)
    if (ok) SD_SAVE();
    long it = 0, rit = 0;
    int *inR = calloc(M, sizeof(int));
    for (; it + rit < iters; it++) {
        if ((it & 15) == 0) {
            double now = cpu_now();
            if (s.deadline > 0.0 && now >= s.deadline) break;
            frac = cpu_end > 0.0 ? (now - cpu0) / (cpu_end - cpu0) : (double)(it + rit) / iters;
            if (region && ok && rit < it) {
                int v = 1 + rng_below(&rng, N - 1), wedge = rng_unit(&rng) < SD_WEDGE;
                double outer = sd_end;
                if (cpu_end > 0.0) sd_end = cpu_end;
                // within the budget, this iteration's own kept
                rit += sd_region(&s, v, region, wedge, t0r, SD_REGION_ITERS, iters - (it + rit) - 1, ruin_max, strings,
                                 rng_next(&rng), rs, U, inU, inR);
                sd_end = outer;
                if (s.cost < bestc - 1e-9) { bestc = s.cost; SD_SAVE(); }
            }
        }
        if (N >= 128 && sd_expired(&s)) break;
        double T = t0 * pow(tf / t0, frac), c0 = s.cost;
        s.it++; s.nt = 0;
        int v0 = 1 + rng_below(&rng, N - 1), m = 1 + rng_below(&rng, ruin_max), nu = 0;
        if (rng_unit(&rng) >= strings) {   // ruin: a seed customer and its nearest, every visit of each
            U[nu++] = v0; inU[v0] = 1;
            for (int k = 0; k < K && nu < m; k++) { int v = nn[(size_t)v0 * K + k]; if (!inU[v]) { U[nu++] = v; inU[v] = 1; } }
            for (int r = 0; r < M; r++)
                for (int i = s.len[r] - 1; i >= 0; i--) if (inU[s.cu[(size_t)r * N + i]]) sd_remove(&s, r, i);
        } else {   // ruin: strings of visits through the seed and its nearest, on routes not yet cut, m visits in all
            int cut = 0;
            for (int k = -1; k < K && cut < m; k++) {
                int v = k < 0 ? v0 : nn[(size_t)v0 * K + k];
                for (int r = 0; r < M && cut < m; r++) {
                    if (s.len[r] == 0 || s.stamp[r] == s.it) continue;
                    int i = sd_find(&s, r, v);
                    if (i < 0) continue;
                    int l = 1 + rng_below(&rng, s.len[r] < m - cut ? s.len[r] : m - cut), a = i - rng_below(&rng, l);
                    if (a < 0) a = 0;
                    if (a + l > s.len[r]) a = s.len[r] - l;
                    for (int j = a + l - 1; j >= a; j--) {
                        int c = s.cu[(size_t)r * N + j];
                        if (!inU[c]) { U[nu++] = c; inU[c] = 1; }
                        sd_remove(&s, r, j);
                    }
                    cut += l;
                }
            }
        }
        // recreate in one of four orders: random, demand, far from the depot, near it
        int rule = rng_below(&rng, 4);
        for (int k = 0; k < nu; k++) {
            int v = U[k];
            key[v] = rule == 0 ? rng_unit(&rng) : rule == 1 ? -dem[v] : rule == 2 ? -SDD(&s, 0, v) : SDD(&s, 0, v);
        }
        for (int a = 1; a < nu; a++) for (int b = a; b > 0 && key[U[b]] < key[U[b - 1]]; b--) { int t = U[b]; U[b] = U[b - 1]; U[b - 1] = t; }
        for (int k = 0; k < nu; k++) sd_recreate(&s, U[k], ca, sp, ps, pick);
        for (int k = 0; k < nu; k++) sd_drop(&s, U[k], rs, sv);
        int nt = s.nt;
        for (int t = 0; t < nt; t++) if (s.len[s.tl[t]]) sd_two_opt(&s, s.tl[t]);
        int moved = 0;
        while (moved < SD_INTER && sd_inter(&s, s.tl, nt)) moved++;
        if (moved) for (int t = 0; t < nt; t++) if (s.len[s.tl[t]]) sd_two_opt(&s, s.tl[t]);
        int left = 0;
        for (int k = 0; k < nu; k++) { left += s.un[U[k]]; inU[U[k]] = 0; }
        if (left || s.cost > c0 - T * log(1.0 - rng_unit(&rng))) {
            sd_undo(&s); s.cost = c0;
            for (int k = 0; k < nu; k++) s.un[U[k]] = 0;
            continue;
        }
        if (s.cost < bestc - 1e-9) { bestc = s.cost; SD_SAVE(); }
    }
    #undef SD_SAVE
    *best = bestc; *done = it + rit;
    free(inR);
    free(s.len); free(s.load); free(s.dist); free(s.cu); free(s.am); free(s.un); free(s.stamp); free(s.tl); free(s.bl);
    free(s.bload); free(s.bdist); free(s.bcu); free(s.bam); free(s.tc); free(s.ta); free(s.pos); free(ca); free(sp); free(ps); free(pick); free(U); free(inU);
    free(rs); free(sv); free(key);
    return nr;
}

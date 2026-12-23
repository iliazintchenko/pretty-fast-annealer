// Split-delivery routes over whole visits: a customer may be visited by several routes, each delivering part of its
// demand. Ruin a region of whole customers, recreate each by its cheapest cover of the demand, drop visits whose
// amount the customer's other routes absorb, 2-opt the routes touched; annealing on the clock. Between iterations,
// a region of routes (linked by the customers they share, or a sector around the depot) is re-solved by a walk of
// its own.
#include "common.c"
#include <math.h>
#include <string.h>

typedef struct { int v, x; } SdVisit;   // customer, amount
typedef struct { SdVisit *a; size_t cap; } SdVisits;

typedef struct {
    int N, M, Q, K;                  // nodes (0 the depot), route slots, capacity, neighbours a customer
    int end;                         // slots at or above this index are empty
    const double *D; const int *nn;
    int *len, *load; double *dist;   // per slot (len 0: free)
    SdVisits *row, *saved;           // visits per slot and per touched slot
    int *un;                         // amount not delivered, per customer
    int *stamp, it, *tl, nt, *bl, *bload; double *bdist;   // slots touched this iteration, as they were
    SdVisit *tail; int *pos;         // a tail in a 2-opt* move; per customer its position on a route (-1: none)
    double cost, deadline;
    int oom;                        // discard the walk before saving or undoing an incomplete move
} Sd;

// Route slots, their undo copies and the packed result grow only as visits are stored.
static SdVisit *sd_room(Sd *s, SdVisits *row, size_t n) {
    if (n > row->cap) {
        size_t cap = n > 2 * row->cap ? n : 2 * row->cap;
        SdVisit *a = realloc(row->a, sizeof(SdVisit) * cap);
        if (!a) { s->oom = 1; return NULL; }
        row->a = a; row->cap = cap;
    }
    return row->a;
}

static inline int sd_expired(const Sd *s) { return s->deadline > 0 && cpu_now() >= s->deadline; }

#define SD_INTER 64   // at most this many moves between routes an iteration
#define SD_REGION_ITERS 50   // a region walk's iterations a visit of the region
#define SD_WEDGE 0.5   // the share of regions taken as a sector around the depot
#define SDD(s, a, b) ((s)->D[(size_t)(a) * (s)->N + (b)])

static void sd_touch(Sd *s, int r) {
    if (s->stamp[r] == s->it) return;
    s->stamp[r] = s->it;
    int t = s->nt++;
    s->tl[t] = r; s->bl[t] = s->len[r]; s->bload[t] = s->load[r]; s->bdist[t] = s->dist[r];
    if (s->len[r]) {
        SdVisit *a = sd_room(s, &s->saved[t], s->len[r]);
        if (a) memcpy(a, s->row[r].a, s->len[r] * sizeof(SdVisit));
    }
}

static void sd_undo(Sd *s) {
    for (int t = 0; t < s->nt; t++) {
        int r = s->tl[t];
        s->len[r] = s->bl[t]; s->load[r] = s->bload[t]; s->dist[r] = s->bdist[t];
        SdVisits tmp = s->row[r]; s->row[r] = s->saved[t]; s->saved[t] = tmp;
    }
    s->nt = 0;
}

static inline int sd_at(const Sd *s, int r, int i) { return (i < 0 || i >= s->len[r]) ? 0 : s->row[r].a[i].v; }

static void sd_remove(Sd *s, int r, int i) {   // visit i of route r out; its amount back to the customer
    sd_touch(s, r);
    SdVisit *c = s->row[r].a;
    int v = c[i].v, p = sd_at(s, r, i - 1), q = sd_at(s, r, i + 1);
    double dl = SDD(s, p, q) - SDD(s, p, v) - SDD(s, v, q);
    s->dist[r] += dl; s->cost += dl; s->load[r] -= c[i].x; s->un[v] += c[i].x;
    memmove(c + i, c + i + 1, (s->len[r] - i - 1) * sizeof(SdVisit));
    if (--s->len[r] == 0) { s->cost -= s->dist[r]; s->dist[r] = 0.0; }
}

static void sd_insert(Sd *s, int r, int i, int v, int x) {   // v at position i of route r, delivering x
    sd_touch(s, r);
    if (r >= s->end) s->end = r + 1;
    SdVisit *c = sd_room(s, &s->row[r], s->len[r] + 1);
    if (!c) return;
    int p = sd_at(s, r, i - 1), q = sd_at(s, r, i);
    double dl = SDD(s, p, v) + SDD(s, v, q) - SDD(s, p, q);
    s->dist[r] += dl; s->cost += dl; s->load[r] += x; s->un[v] -= x;
    memmove(c + i + 1, c + i, (s->len[r] - i) * sizeof(SdVisit));
    c[i] = (SdVisit){v, x}; s->len[r]++;
}

static int sd_find(const Sd *s, int r, int v) {
    const SdVisit *c = s->row[r].a;
    for (int i = 0; i < s->len[r]; i++) if (c[i].v == v) return i;
    return -1;
}

static void sd_give(Sd *s, int r, int i, int x) {   // visit i of route r delivers x more (x < 0: less)
    sd_touch(s, r);
    SdVisit *a = &s->row[r].a[i];
    a->x += x; s->load[r] += x; s->un[a->v] -= x;
}

static double sd_place(const Sd *s, int r, int v, int *pos) {   // cheapest insertion of v in route r (0 if on it)
    double best = INFINITY; int bp = 0, p = 0;
    for (int i = 0; i <= s->len[r]; i++) {
        int q = sd_at(s, r, i);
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
    int R = 0, free_slot = -1, savings = 0;
    for (int r = 0; r < s->end; r++) {
        if (s->len[r] == 0) { if (free_slot < 0) free_slot = r; continue; }
        if (s->load[r] >= s->Q) continue;
        ca[R] = sd_place(s, r, v, &ps[R]);
        savings += ca[R] < -1e-9;
        sp[R] = s->Q - s->load[r]; pick[R] = r; R++;
    }
    if (free_slot < 0 && s->end < s->M) free_slot = s->end;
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
            double q = ca[k] < -1e-9 ? ca[k] : ca[k] / t;
            if (q < br) { br = q; bk = k; }
        }
        if (bk < 0) { int t = left < s->Q ? left : s->Q; tot += fresh; left -= t; continue; }
        int t = ps[R + bk] < left ? ps[R + bk] : left;
        // Rounded distances can make insertions profitable. Reserve one unit for each remaining saving.
        if (ca[bk] < -1e-9 && (left - t < --savings)) t = left > savings ? left - savings : 1;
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
        if (s->un[v] - t < nu - u - 1) t = s->un[v] - (nu - u - 1);
        if (ps[k] < 0) sd_give(s, r, -1 - ps[k], t); else sd_insert(s, r, ps[k], v, t);
    }
    // No insertion frees an earlier slot. Any undelivered remainder makes the caller reject the move.
    if (free_slot >= 0)
        for (int r = free_slot; r < s->M && s->un[v] > 0; r++)
            if (!s->len[r]) sd_insert(s, r, 0, v, s->un[v] < s->Q ? s->un[v] : s->Q);
}

typedef struct { Sd *s; Ruin batch; int *seen; double *ca; int *sp, *ps, *pick; } SdRepair;

static int sd_row(void *model, int v, int *r, int *pos) {
    Sd *s = ((SdRepair *)model)->s;
    for (; *r < s->end; (*r)++)
        if (s->stamp[*r] != s->it && (*pos = sd_find(s, *r, v)) >= 0) return s->len[*r];
    return 0;
}

// Remove backwards, repairing a split customer just once, in first-seen order on ties.
static void sd_cut(void *model, int r, int start, int n) {
    SdRepair *a = model;
    for (int j = start + n - 1; j >= start; j--) {
        int v = sd_at(a->s, r, j);
        if (!a->seen[v]) { a->batch.item[a->batch.n++] = v; a->seen[v] = 1; }
        sd_remove(a->s, r, j);
    }
}
static int sd_put(void *model, int v, int site) {
    SdRepair *a = model;
    sd_recreate(a->s, v, a->ca, a->sp, a->ps, a->pick);
    return !a->s->oom;
}

// Free up to x units of route r by moving amounts of its other split customers (not v) to their other routes' spare
// (a visit left empty leaves the route).
static int sd_free(Sd *s, int r, int v, int x) {
    int got = 0;
    for (int i = 0; i < s->len[r] && got < x; i++) {
        int c = s->row[r].a[i].v;
        if (c == v) continue;
        for (int q = 0; q < s->end && got < x; q++) {
            if (q == r || s->len[q] == 0 || s->load[q] >= s->Q) continue;
            int j = sd_find(s, q, c);
            if (j < 0) continue;
            int a = s->row[r].a[i].x, t = s->Q - s->load[q];
            if (t > a) t = a;
            if (t > x - got) t = x - got;
            if (t <= 0) continue;
            sd_give(s, q, j, t); sd_give(s, r, i, -t); got += t;
            if (s->row[r].a[i].x == 0) { sd_remove(s, r, i); i--; break; }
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
    for (int r = 0; r < s->end; r++) if (s->len[r] && sd_find(s, r, v) >= 0) rs[nv++] = r;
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
        int i = sd_find(s, r, v), need = s->row[r].a[i].x;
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
    SdVisit *c = s->row[r].a;
    int n = s->len[r];
    for (int more = 1; more; ) {
        more = 0;
        for (int i = 0; i < n - 1; i++) {
            if (n >= 64 && !(i & 63) && sd_expired(s)) return;
            for (int j = i + 1; j < n; j++) {
                if (!i && j == n - 1) continue;   // reversing a whole route preserves every undirected edge
                int p = i ? c[i - 1].v : 0, q = j + 1 < n ? c[j + 1].v : 0;
                const double edge[] = {SDD(s, p, c[j].v), SDD(s, c[i].v, q), -SDD(s, p, c[i].v), -SDD(s, c[j].v, q)};
                double dl = edge[0] + edge[1] + edge[2] + edge[3];
                if (dl < -1e-9 && seg_gain(dl, edge, 4)) {
                    sd_touch(s, r);
                    for (int x = i, y = j; x < y; x++, y--) { SdVisit t = c[x]; c[x] = c[y]; c[y] = t; }
                    s->dist[r] += dl; s->cost += dl; more = 1;
                }
            }
        }
    }
}

static void sd_redist(Sd *s, int r) {   // route r's length and load recomputed after a move between routes
    const SdVisit *c = s->row[r].a;
    double d = 0.0; int p = 0, l = 0;
    for (int i = 0; i < s->len[r]; i++) { d += SDD(s, p, c[i].v); p = c[i].v; l += c[i].x; }
    if (s->len[r]) d += SDD(s, p, 0);
    s->cost += d - s->dist[r]; s->dist[r] = d; s->load[r] = l;
}

// One improving move between two of the routes rs[0..n): a visit relocated whole (into the other route's visit of
// the same customer at no distance, or at its cheapest place), or 2-opt* (tails exchanged), within capacity, no
// customer twice on a route. Returns 1 if a move was made.
static int sd_inter(Sd *s, const int *rs, int n, uint64_t *tried) {
    int Q = s->Q, *pos = s->pos;
    if (sd_full_singles(s, rs, n)) return 0;
    for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) {
        if (n >= 64 && !y && sd_expired(s)) return 0;
        int r = rs[x], q = rs[y];
        if (r == q || !s->len[r] || !s->len[q] || (x > y && s->load[q] == Q)) continue;
        if (n <= 64 && (tried[x] >> y & 1)) continue;
        SdVisit *c = s->row[r].a, *e = s->row[q].a;
        int lr = s->len[r], lq = s->len[q];
        for (int j = 0; j < lq; j++) pos[e[j].v] = j;
        for (int i = 0; s->load[q] < Q && i < lr; i++) {   // relocate visit i of r into q
            if (lr >= 64 && !(i & 63) && sd_expired(s)) break;
            if (Q - s->load[q] < c[i].x) continue;
            int v = c[i].v, p = i ? c[i - 1].v : 0, w = i + 1 < lr ? c[i + 1].v : 0;
            double g = SDD(s, p, v) + SDD(s, v, w) - SDD(s, p, w);
            if (g <= 1e-9) continue;
            int ip = 0;
            double ins = pos[v] < 0 ? sd_place(s, q, v, &ip) : 0.0;
            if (ins >= g - 1e-9) continue;
            int a = sd_at(s, q, ip - 1), b = sd_at(s, q, ip);
            const double edge[] = {SDD(s, p, w), -SDD(s, p, v), -SDD(s, v, w),
                                   SDD(s, a, v), SDD(s, v, b), -SDD(s, a, b)};
            if (!seg_gain(ins - g, edge, pos[v] < 0 ? 6 : 3)) continue;
            if (pos[v] >= 0) {
                e[pos[v]].x += c[i].x;
            } else {
                e = sd_room(s, &s->row[q], lq + 1);
                if (!e) return 0;
                memmove(e + ip + 1, e + ip, (lq - ip) * sizeof(SdVisit));
                e[ip] = c[i]; s->len[q]++;
            }
            memmove(c + i, c + i + 1, (lr - i - 1) * sizeof(SdVisit));
            s->len[r]--;
            goto moved;
        }
        if (x < y) {   // 2-opt*: r = c[..i] + e[j+1..], q = e[..j] + c[i+1..]
            // The feasible interval for q's prefix slides forward as r's prefix grows.
            int pr = 0, lo = -1, low = 0;
            for (int i = -1; i < lr; i++) {
                if (lr >= 64 && !((i + 1) & 63) && sd_expired(s)) break;
                if (i >= 0) pr += c[i].x;
                while (pr - low > Q - s->load[q]) low += e[++lo].x;
                int ci = i >= 0 ? c[i].v : 0, cn = i + 1 < lr ? c[i + 1].v : 0, pq = low;
                for (int j = lo; j < lq; j++) {
                    if (j > lo) pq += e[j].x;
                    if (pq - pr > Q - s->load[r]) break;
                    if ((i < 0 && j < 0) || (i == lr - 1 && j == lq - 1)) continue;
                    int ej = j >= 0 ? e[j].v : 0, en = j + 1 < lq ? e[j + 1].v : 0;
                    const double edge[] = {SDD(s, ci, en), SDD(s, ej, cn), -SDD(s, ci, cn), -SDD(s, ej, en)};
                    double dl = edge[0] + edge[1] + edge[2] + edge[3];
                    if (dl >= -1e-9 || !seg_gain(dl, edge, 4)) continue;
                    int dup = 0;
                    for (int k = 0; k < lr && !dup; k++) if (pos[c[k].v] >= 0) dup = (k <= i) != (pos[c[k].v] <= j);
                    if (dup) continue;
                    int tr = lr - i - 1, tq = lq - j - 1;
                    c = sd_room(s, &s->row[r], i + 1 + tq);
                    e = sd_room(s, &s->row[q], j + 1 + tr);
                    if (!c || !e) return 0;
                    s->len[r] = i + 1 + tq; s->len[q] = j + 1 + tr;
                    memcpy(s->tail, c + (i + 1), tr * sizeof(SdVisit));
                    memcpy(c + (i + 1), e + (j + 1), tq * sizeof(SdVisit));
                    memcpy(e + (j + 1), s->tail, tr * sizeof(SdVisit));
                    for (int k = 0; k < s->len[r]; k++) pos[c[k].v] = -1;
                    goto moved;
                }
            }
        }
        for (int j = 0; j < lq; j++) pos[e[j].v] = -1;
        if (n <= 64) tried[x] |= UINT64_C(1) << y;
        continue;
moved:
        for (int j = 0; j < s->len[q]; j++) pos[e[j].v] = -1;
        sd_redist(s, r); sd_redist(s, q);
        // An unsuccessful pair stays exhausted until either route changes.
        if (n <= 64) {
            uint64_t mask = (UINT64_C(1) << x) | (UINT64_C(1) << y);
            tried[x] = tried[y] = 0;
            for (int k = 0; k < n; k++) tried[k] &= ~mask;
        }
        return 1;
    }
    return 0;
}

int pfa_sdvrp_rr(int N, const double *D, const int *dem, int Q, int K, const int *nn, int M,
                 int R0, const int *rstart, const int *rcu, const int *ram, long iters, double cpu_end, double t0,
                 int ruin_max, double strings, int region, uint64_t seed, int *out_start, SdVisit **out,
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
        if (!o) { s->oom = 1; return 0; }
        double a = SDD(s, 0, v0);
        for (int v = 1; v < N; v++) {
            double b = SDD(s, 0, v), c = SDD(s, v0, v);
            double x = a > 0 && b > 0 ? (a * a + b * b - c * c) / (2 * a * b) : 1.0;   // the angle's cosine
            o[v - 1].a = acos(x < -1.0 ? -1.0 : x > 1.0 ? 1.0 : x); o[v - 1].v = v;
        }
        qsort(o, N - 1, sizeof(SdAng), sd_ang_cmp);
        for (int k = 0; k < N - 1 && nv < want; k++)
            for (int r = 0; r < s->end && nv < want; r++)
                if (s->len[r] && !in[r] && sd_find(s, r, o[k].v) >= 0) { in[r] = 1; rs[nr++] = r; nv += s->len[r]; }
        free(o);
    }
    for (int k = -1; k < s->K && nv < want; k++) {
        int c = k < 0 ? v0 : s->nn[(size_t)v0 * s->K + k];
        if (!loc[c]) { cs[++n] = c; loc[c] = n; }
        while (h < n && nv < want) {
            int u = cs[++h];
            for (int r = 0; r < s->end && nv < want; r++) {
                if (!s->len[r] || in[r] || sd_find(s, r, u) < 0) continue;
                in[r] = 1; rs[nr++] = r; nv += s->len[r];
                for (int i = 0; i < s->len[r]; i++) {
                    int w = s->row[r].a[i].v;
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
            int w = s->row[r].a[i].v;
            if (!loc[w]) { cs[++n] = w; loc[w] = n; }
        }
    }
    long its = 0;
    const long walk = per_visit * nv < room ? per_visit * nv : room;   // the walk's iterations
    if (n >= 3 && walk > 0) {
        int n1 = n + 1, K = n - 1 < 40 ? n - 1 : 40;
        cs[0] = 0;
        double *D = malloc((size_t)n1 * n1 * sizeof(double));
        int *dem = calloc(n1, sizeof(int)), *nn = malloc((size_t)n1 * K * sizeof(int));
        int *st = malloc((nr + 1) * sizeof(int)), *ost = NULL;
        int *cu = malloc(nv * sizeof(int)), *am = malloc(nv * sizeof(int)), *ord = malloc(n * sizeof(int));
        SdVisit *out = NULL;
        if (!D || !dem || !nn || !st || !cu || !am || !ord) { s->oom = 1; goto done_region; }
        for (int a = 0; a < n1; a++) for (int b = 0; b < n1; b++) D[(size_t)a * n1 + b] = SDD(s, cs[a], cs[b]);
        st[0] = 0;
        for (int k = 0; k < nr; k++) {
            int r = rs[k];
            for (int i = 0; i < s->len[r]; i++) {
                int w = loc[s->row[r].a[i].v], x = s->row[r].a[i].x;
                cu[st[k] + i] = w; am[st[k] + i] = x; dem[w] += x; tot += x;
            }
            st[k + 1] = st[k] + s->len[r];
        }
        for (int a = 0; a < n1; a++) {   // keep just the K nearest, in stable distance order
            if (!(a & 31) && sd_expired(s)) goto done_region;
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
        int M = nr + (tot - 1) / s->Q + 1 + n1;
        ost = malloc((M + 1) * sizeof(int));
        if (!ost) { s->oom = 1; goto done_region; }
        double best;
        int m = pfa_sdvrp_rr(n1, D, dem, s->Q, K, nn, M, nr, st, cu, am, walk, 0.0, t0,
                             ruin_max < n ? ruin_max : n, strings, 0, seed, ost, &out, &best, &its);
        if (m < 0) s->oom = 1;
        if (m > 0 && best < c0 - 1e-9) {
            for (int k = 0; k < nr; k++) {
                int r = rs[k];
                s->cost -= s->dist[r]; s->len[r] = 0; s->dist[r] = 0.0; s->load[r] = 0;
            }
            for (int j = 0, f = 0; j < m; j++) {
                int r = j < nr ? rs[j] : -1;
                if (r < 0) { while (s->len[f]) f++; r = f; }
                if (r >= s->end) s->end = r + 1;
                SdVisit *row = sd_room(s, &s->row[r], ost[j + 1] - ost[j]);
                if (!row) break;
                s->len[r] = ost[j + 1] - ost[j];
                for (int i = 0; i < s->len[r]; i++) {
                    SdVisit v = out[ost[j] + i];
                    row[i] = (SdVisit){cs[v.v], v.x};
                }
                sd_redist(s, r);
            }
        }
done_region:
        free(D); free(dem); free(nn); free(st); free(cu); free(am); free(ord); free(ost); free(out);
    }
    for (int j = 1; j <= n; j++) loc[cs[j]] = 0;
    return its;
}

static int sd_save(Sd *s, int *start, SdVisits *best) {
    int nr = 0;
    start[0] = 0;
    for (int r = 0; r < s->end; r++) if (s->len[r]) {
        int end = start[nr] + s->len[r];
        SdVisit *a = sd_room(s, best, end);
        if (!a) return -1;
        memcpy(a + start[nr], s->row[r].a, s->len[r] * sizeof(SdVisit));
        start[++nr] = end;
    }
    return nr;
}

void pfa_sdvrp_free(SdVisit *out) { free(out); }

// The search from the routes given (CSR: start, customers, amounts; none: everything recreated). D: N x N with the
// depot 0; nn: per node its K nearest customers. Ends after iters iterations or at cpu_end (process CPU seconds, 0:
// none). Each cooling pass ends at a hundredth of the initial temperature (t0 mean edges of the start).
// region > 0: as many iterations again go to region re-solves of about region visits (sd_region). Writes the best
// (out_start of size M + 1, *out packed visits released with pfa_sdvrp_free), returns its route count or -1 on
// allocation failure; *best its length.
int pfa_sdvrp_rr(int N, const double *D, const int *dem, int Q, int K, const int *nn, int M,
                 int R0, const int *rstart, const int *rcu, const int *ram, long iters, double cpu_end, double t0,
                 int ruin_max, double strings, int region, uint64_t seed, int *out_start, SdVisit **out,
                 double *best, long *done) {
    Sd s = {0};
    s.N = N; s.M = M; s.Q = Q; s.K = K; s.D = D; s.nn = nn;
    s.deadline = cpu_end > 0 ? cpu_end : sd_end;
    *out = NULL;
    s.row = calloc(2 * (size_t)M, sizeof(SdVisits));
    if (!s.row) return -1;
    s.saved = s.row + M;
    SdVisits packed = {0};
    int nr = 0;
    long it = 0, rit = 0;
    double bestc = INFINITY;
    s.len = calloc(M, sizeof(int)); s.load = calloc(M, sizeof(int)); s.dist = calloc(M, sizeof(double));
    s.un = calloc(N, sizeof(int));
    s.stamp = calloc(M, sizeof(int)); s.tl = malloc(M * sizeof(int)); s.bl = malloc(M * sizeof(int));
    s.bload = malloc(M * sizeof(int)); s.bdist = malloc(M * sizeof(double));
    s.tail = malloc(N * sizeof(SdVisit)); s.pos = malloc(N * sizeof(int));
    double *ca = malloc(M * sizeof(double)); int *sp = malloc(M * sizeof(int)), *ps = malloc(2L * M * sizeof(int));
    int *pick = malloc(M * sizeof(int)), *U = malloc(N * sizeof(int)), *inU = calloc(N, sizeof(int));
    int *rs = malloc(M * sizeof(int)); double *sv = malloc(M * sizeof(double)), *key = malloc(N * sizeof(double));
    int *inR = calloc(M, sizeof(int));
    if (!s.len || !s.load || !s.dist || !s.un || !s.stamp || !s.tl || !s.bl || !s.bload || !s.bdist ||
        !s.tail || !s.pos || !ca || !sp || !ps || !pick || !U || !inU || !rs || !sv || !key || !inR) {
        s.oom = 1;
        goto done_search;
    }
    for (int v = 0; v < N; v++) s.pos[v] = -1;
    uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 1;
    s.it = 1;
    for (int v = 1; v < N; v++) s.un[v] = dem[v];
    for (int r = 0; r < R0; r++) for (int k = rstart[r]; k < rstart[r + 1]; k++) sd_insert(&s, r, s.len[r], rcu[k], ram[k]);
    if (s.oom) goto done_search;
    for (int v = 1; v < N; v++) if (s.un[v] > 0) sd_recreate(&s, v, ca, sp, ps, pick);
    if (s.oom) goto done_search;
    for (int r = 0; r < s.end; r++) if (s.len[r]) sd_two_opt(&s, r);
    s.nt = 0;
    int ok = 1;
    for (int v = 1; v < N; v++) if (s.un[v]) ok = 0;
    int edges = 0;
    for (int r = 0; r < s.end; r++) if (s.len[r]) edges += s.len[r] + 1;
    double t0r = t0;
    t0 *= s.cost / (edges ? edges : 1);   // in mean distance of an edge of the start
    if (ok) bestc = s.cost;
    double cpu0 = cpu_now(), frac = 0.0;
    if (ok) nr = sd_save(&s, out_start, &packed);
    for (; !s.oom && it + rit < iters; it++) {
        if ((it & 15) == 0) {
            double now = cpu_now();
            if (s.deadline > 0.0 && now >= s.deadline) break;
            frac = cpu_end > 0.0 ? (now - cpu0) / (cpu_end - cpu0) : (double)(it + rit) / iters;
            // Reheat the outer walk to escape cold plateaus. Skip the hottest quarter on later passes.
            if (region) {
                frac *= 4;
                if (frac >= 1) frac = 0.25 + 0.75 * (frac - (int)frac);
            }
            if (region && ok && rit < it) {
                int v = 1 + rng_below(&rng, N - 1), wedge = rng_unit(&rng) < SD_WEDGE;
                double outer = sd_end;
                if (cpu_end > 0.0) sd_end = cpu_end;
                // On long routes, give a region room for several route boundaries to move together.
                int want = nr ? 5 * out_start[nr] / nr : 0;
                if (want < region) want = region;
                rit += sd_region(&s, v, want, wedge, t0r, SD_REGION_ITERS, iters - (it + rit) - 1, ruin_max, strings,
                                 rng_next(&rng), rs, U, inU, inR);
                sd_end = outer;
                if (s.oom) break;
                if (s.cost < bestc - 1e-9) { bestc = s.cost; nr = sd_save(&s, out_start, &packed); }
                if (s.oom) break;
            }
        }
        if (N >= 128 && sd_expired(&s)) break;
        double T = t0 * pow(0.01, frac), c0 = s.cost;
        s.it++; s.nt = 0;
        while (s.end && !s.len[s.end - 1]) s.end--;
        // Large repairs rarely survive cold acceptance. Shorten the cuts as the walk cools.
        int limit = ruin_max - (int)(0.4 * frac * ruin_max);
        int v0 = 1 + rng_below(&rng, N - 1), m = 1 + rng_below(&rng, limit);
        SdRepair a = {&s, {U}, inU, ca, sp, ps, pick};
        if (rng_unit(&rng) >= strings) {   // remove every visit of the selected customers
            a.batch = ruin_near(U, inU, v0, m, nn + K, K, 0);
            for (int r = 0; r < s.end; r++)
                for (int i = s.len[r] - 1; i >= 0; i--) if (inU[s.row[r].a[i].v]) sd_remove(&s, r, i);
        } else ruin_strings(v0, nn + (size_t)v0 * K, K, m, 0, &rng, rng_below, &a, sd_row, sd_cut);
        int nu = a.batch.n;
        // recreate in one of four orders: random, demand, far from the depot, near it
        int rule = rng_below(&rng, 4);
        for (int k = 0; k < nu; k++) {
            int v = U[k];
            key[k] = rule == 0 ? rng_unit(&rng) : rule == 1 ? -dem[v] : rule == 2 ? -SDD(&s, 0, v) : SDD(&s, 0, v);
        }
        ruin_rank(U, key, nu, nu, 1);
        if (!ruin_rebuild(a.batch, &a, sd_put, NULL)) break;
        for (int k = 0; k < nu; k++) sd_drop(&s, U[k], rs, sv);
        int nt = s.nt;
        for (int t = 0; t < nt; t++) if (s.len[s.tl[t]]) sd_two_opt(&s, s.tl[t]);
        int moved = 0;
        uint64_t tried[64] = {0};
        while (moved < SD_INTER && sd_inter(&s, s.tl, nt, tried)) moved++;
        if (s.oom) break;
        if (moved) for (int t = 0; t < nt; t++) if (s.len[s.tl[t]]) sd_two_opt(&s, s.tl[t]);
        int left = 0;
        for (int k = 0; k < nu; k++) { left += s.un[U[k]]; inU[U[k]] = 0; }
        if (left || s.cost > c0 - T * log(1.0 - rng_unit(&rng))) {
            sd_undo(&s); s.cost = c0;
            for (int k = 0; k < nu; k++) s.un[U[k]] = 0;
            continue;
        }
        if (s.cost < bestc - 1e-9) { bestc = s.cost; nr = sd_save(&s, out_start, &packed); }
    }
done_search:
    if (s.oom) { free(packed.a); nr = -1; }
    else { *out = packed.a; *best = bestc; *done = it + rit; }
    free(inR);
    for (size_t r = 0; r < 2 * (size_t)M; r++) free(s.row[r].a);
    free(s.row); free(s.len); free(s.load); free(s.dist); free(s.un); free(s.stamp); free(s.tl); free(s.bl);
    free(s.bload); free(s.bdist); free(s.tail); free(s.pos); free(ca); free(sp); free(ps); free(pick); free(U); free(inU);
    free(rs); free(sv); free(key);
    return nr;
}

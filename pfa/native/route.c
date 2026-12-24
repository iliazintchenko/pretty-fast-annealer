// The route kernel (included by pfa.c after tour_chain.c): the local search over a set of vehicle routes with the
// moves native to routes, each evaluated in O(1) with the loads first, at zero temperature. Customers are 1 .. nc,
// the depot 0; a route is an array of customers, read as depot, customers, depot. The objective is length plus
// lambda per unit of a route's load over Q.
//
// The moves, for a customer u and a candidate v (one of u's K nearest, or the start of a route): relocate u after v;
// relocate the pair (u, next u) after v, as is or reversed; swap u and v; swap (u, next u) with v; swap (u, next u)
// with (v, next v); within a route, reverse the path after u up to v (2-opt); across routes, exchange the tails after
// u and v, as they are or reversed (2-opt*). A customer is tested against its candidates until no move improves; a
// route's change re-activates the tests of the customers whose candidates it holds (time stamps, as HGS), and a test
// already made since both its routes last changed is not made again (it can only fail again).
//
// With time windows (tw: per city its ready time, due time and service time; travel times are the distances) a route
// is also summarised by Vidal's segments (duration, time warp, earliest and latest start; concatenated in O(1)):
// fw[i] the depot and seq[0 .. i - 1], bw[i] seq[i ..] and the depot. A move's routes are read from the prefix and
// suffix it keeps and the few customers it moves (a reversed or moved stretch walked), and mu per unit of time warp is
// added to its change. Without tw nothing of this runs.
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// cum[i]: the load of seq[0 .. i - 1]; e[i]: the length of the edge into index i (e[0] from the depot, e[len] back to it)
#ifdef ROUTE_SP   // the copy for pickups (pfa.c): a segment also holds its deliveries, pickups and peak load (the load
// on board at its fullest, all its deliveries loaded at its start)
typedef struct { double dur, warp, e, l; int a, b, dl, pk, pl; } Seg;
#elif defined(ROUTE_MT)   // the copy for trips: also the loads of its first and last trip (to its first and from
// its last reload), whether it holds a reload, and the excess of its closed trips (in warp too, priced in length);
// with charge: its first and last city's kind (sg_city's t), and z (1: holds a customer, 2: a hop priced a trip over)
typedef struct { double dur, warp, e, l, x, h, t; int a, b, r, f, g, z; } Seg;
#elif defined(ROUTE_CC)   // the copy for the cumulative objective: warp is the sum of the arrival times at its
// customers (n of them) from its start, the route's cost; no windows (e, l unread)
typedef struct { double dur, warp, e, l; int a, b, n; } Seg;
#else
typedef struct { double dur, warp, e, l; int a, b; } Seg;   // a segment: duration, time warp, earliest, latest start; first and last city
#endif
typedef struct { int *seq, *cum, len, load, stamp, dep, sa, sw, cap; double dist, *e, warp, *dc, du; Seg *fw, *bw; unsigned char kdc, ktw; } Route;   // dep: its depot's city (0 but with depots); dc: with rates, e's prefix sums (with vehicles, of e and service); sa, sw: its sector about the depot (start, width); du: with vehicles, its duration; cap: the customers its arrays hold (ls_room), kdc, ktw: it has dc, fw and bw
typedef struct { int p[3]; double c[3]; } Ins3;   // a customer's three best insertion points in a route, and their costs
#ifndef ROUTE_PAIRST   // (once: the same in every copy of the kernel)
#define ROUTE_PAIRST
// SWAP*'s stamps of the route pairs it has tested, kept only for pairs it has read (pairs near each other): an
// open-addressing table keyed by r1 m + r2 (linear probing, at most half full; an absent pair's stamp is 0)
typedef struct { long *key; int *val; long cap, n; } PairSt;
static PairSt *pst_new(void) {
    PairSt *P = malloc(sizeof(PairSt));
    P->cap = 1024; P->n = 0; P->key = malloc(sizeof(long) * P->cap); P->val = malloc(sizeof(int) * P->cap);
    for (long i = 0; i < P->cap; i++) P->key[i] = -1;
    return P;
}
static void pst_free(PairSt *P) { if (P) { free(P->key); free(P->val); free(P); } }
static inline long pst_hash(long k, long cap) {
    uint64_t h = (uint64_t)k * 0x9E3779B97F4A7C15ULL; h ^= h >> 29;
    return (long)(h & (uint64_t)(cap - 1));
}
static int *pst_at(PairSt *P, long k) {   // the stamp of pair k, inserted at 0 when absent
    if (2 * (P->n + 1) > P->cap) {
        long oc = P->cap, *ok = P->key; int *ov = P->val;
        P->cap *= 2; P->key = malloc(sizeof(long) * P->cap); P->val = malloc(sizeof(int) * P->cap);
        for (long i = 0; i < P->cap; i++) P->key[i] = -1;
        for (long i = 0; i < oc; i++) if (ok[i] >= 0) {
            long j = pst_hash(ok[i], P->cap);
            while (P->key[j] >= 0) j = (j + 1) & (P->cap - 1);
            P->key[j] = ok[i]; P->val[j] = ov[i];
        }
        free(ok); free(ov);
    }
    long j = pst_hash(k, P->cap);
    while (P->key[j] >= 0 && P->key[j] != k) j = (j + 1) & (P->cap - 1);
    if (P->key[j] < 0) { P->key[j] = k; P->val[j] = 0; P->n++; }
    return &P->val[j];
}
static int ls_icmp(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
// p reallocated to `bytes`; a failed allocation aborts with a message
static void *ls_grow(void *p, size_t bytes) {
    void *q = realloc(p, bytes);
    if (!q) { fprintf(stderr, "pfa route kernel: out of memory (a route's arrays at %zu bytes)\n", bytes); abort(); }
    return q;
}

// Exchange tails after prefixes a and b. Reserve both results first and supply scratch for the first tail.
static inline void route_swap_tails(void *u, int *nu, int a, void *v, int *nv, int b, size_t width, void *buf) {
    const int tu = *nu - a, tv = *nv - b;
    char *x = (char *)u + a * width, *y = (char *)v + b * width;
    memcpy(buf, x, tu * width);
    memcpy(x, y, tv * width);
    memcpy(y, buf, tu * width);
    *nu = a + tv; *nv = b + tu;
}
#endif

// Room in route R's arrays for `need` customers (seq; cum, e, dc, fw and bw by as many entries more as ls_update writes):
// each array grown to at least twice its room when short, so a route holds what it serves, not every customer.
#define ROUTE_ROOM0 8   // the room a route opens with
static void ls_room(Route *R, int need) {
    if (need <= R->cap) return;
    const int c = need > 2 * R->cap ? need : 2 * R->cap;
    R->seq = ls_grow(R->seq, sizeof(int) * ((size_t)c + 1)); R->cum = ls_grow(R->cum, sizeof(int) * ((size_t)c + 1));
    R->e = ls_grow(R->e, sizeof(double) * ((size_t)c + 2));
    if (R->kdc) R->dc = ls_grow(R->dc, sizeof(double) * ((size_t)c + 3));
    if (R->ktw) { R->fw = ls_grow(R->fw, sizeof(Seg) * ((size_t)c + 2)); R->bw = ls_grow(R->bw, sizeof(Seg) * ((size_t)c + 2)); }
    R->cap = c;
}

typedef struct {
    int nc, m, K, Q, round_mode;
    double lambda;
    const double *x, *y;   // nc + 1, the depot at 0
    const int *dem, *nn;   // dem: nc + 1; nn: nc x K candidate customers (1-based) per customer, row u - 1
    const double *Dm;      // the distance matrix (dn^2: (nc + 1)^2, with depots its own over the copies too), or NULL to
                           // compute from the coordinates
    int dn;                // its row length
    double *Dmd;           // with depots: that matrix when the kernel built it (ls_open; freed by ls_close), or NULL
    const short *D16;      // the same matrix in 16 bits when its distances are integers below 2^15 (exact), or NULL
    Route *R;
    int *rof, *pof;        // each customer's route and index
    int *tested, clock, pass;   // pass: the empty routes tried too (a second pass with them always follows the first)
    int *seen, *back;      // per candidate slot (u, k): the clock when u was last tried at nn[u][k]; the slot of u in that
                           // candidate's list, -1 if none
    long moves;
    int *buf;              // scratch, 2 * (nc + 1)
    int *dck, *drt;        // per candidate slot (u, k): the clock and the route of u's last test at that route's start
    int *ock, *ort, *eck;  // per customer: the clock and route of its last test at its own route's start; of its last
                           // test at an empty route (a test whose routes have not changed since fails again)
    int *ick;              // per (customer, route): the clock when its insertion points in the route were found, or NULL
    Ins3 *ins;             // those points
    double *sw;            // scratch, 2 * (nc + 1)
    const double *tw;      // nc + 1 rows of (ready, due, service), the depot at 0; NULL: no time windows
    double mu;             // the penalty per unit of time warp
    double eps;            // the least gain a move must make: 1e-9, with time windows at least 1e-11 mu times the
                           // depot's due time (time warp is read from sums of times, rounded at that scale), with
                           // vehicles mu times their duration
    int dup;               // set for the test of v against u's place that follows a failed test of u against v's on the
                           // same routes: the moves that test made the same (swaps of u and v, of the pairs after them,
                           // the 2-opt between them, the tails exchanged) are not made again (they fail again)
    int *ori;              // customers with two orientations (route_arcs.c): each customer's own, or NULL
    const double *DA;      // then the distances between oriented customers, 2 (nc + 1) square
    int md;                // depots: route r's depot is city nc + 1 + r (a copy, at its depot's coordinates); 0: city 0
    const double *pz;      // prizes (route_prize.c): per customer the cost of leaving it unvisited (rof -1), or NULL
    const int *rq;         // vehicle types (with depots): per route its capacity, or NULL (Q for every route)
    const double *rf;      // and its fixed cost, paid while it serves a customer
    const double *ra;      // and its cost per unit of length, or NULL (1): e and dist are then scaled by it
    unsigned char *prom;   // or NULL: the customers the descent tests (the iterated local search's; a move marks its ends)
    double flat;           // > 0: no window but the limit (ready times 0, every due time flat, no service): a route's time
                           // warp is then max(0, length - flat), a bound that rejects a move far from gaining unpriced
                           // (a move within the bound's margin priced by the segments: the moves made are the same)
    int *ang;              // per city its angle about the depot in 2^16 units, or NULL (depots, orientations): SWAP* then
                           // skips route pairs whose sectors do not overlap (Vidal's circle sectors; an import)
    const int *dd, *dk;    // depot capacities (with types), or NULL: per route its depot, per depot its capacity
    int *dl;               // and per depot the load of its routes, kept by ls_update
    int *ecl, *emk, etk;   // with depots: per route the first route of its class (one depot place, one type: its empty
                           // routes test alike); per class the scan that last tried one, and the scans' count (with
                           // vehicles a class is a vehicle)
    const int *vof, *vbeg; // vehicles (pfa_route_vehicles), or vof NULL: trip r on vehicle vof[r], its slots from vbeg
    int nv;
    double *vd, vT;        // vd per vehicle its trips' durations (kept by ls_update), over vT priced
    const double *vs;      // at mu per unit (as time warp) beside the length; vs per city its service
    int *vst, vlast, vre;  // per vehicle the clock when a trip move between vehicles (ls_retrip, vre set) last changed vd,
                           // and the latest such: a route's tests are made again after its vehicle's trips changed;
                           // a customer move stamps its two routes alone (the multi-trip memetic algorithm's touchVehicle)
    int nd;                // with depot capacities: the depots (dl's length)
    uint64_t *ntr;         // the calling thread's route_tries (a thread-local read once per call, not once per test)
    PairSt *kpair;         // a kernel kept across descents (ls_solve): ls_run's pair stamps and scratch, or NULL
    int *kmark;
    Ins3 *kI1, *kI2;
    int plain;             // free fleet, symmetric costs and capacity alone
} LS;
// What the setters below set for the next calls is held per thread.
// vehicle types, set by pfa_route_types() for the next calls (with depots): per copy its capacity, fixed cost and cost per
// unit of length (NULL: 1), or NULL
static _Thread_local const int *hf_cq;
static _Thread_local const double *hf_cf, *hf_ca;
void pfa_route_types(const int *cq, const double *cf, const double *ca) { hf_cq = cq; hf_cf = cf; hf_ca = ca; }
// depot capacities, set by pfa_route_depots() for the next calls (with types): per copy its depot, per depot its capacity
// (nd depots), the demands; a depot's load over its capacity is penalised as a route's excess load, or NULL
static _Thread_local const int *dc_dep, *dc_cap, *dc_dem;
static _Thread_local int dc_nd;
void pfa_route_depots(const int *dep, const int *cap, int nd, const int *dem) { dc_dep = dep; dc_cap = cap; dc_nd = nd; dc_dem = dem; }
// vehicles running trips, set by pfa_route_vehicles() for the next calls (no windows, no depots): the routes are trips,
// vehicle v has slots [beg[v], beg[v+1]), of[r] owns slot r. Its duration is the trips' length plus service (s per city,
// the depot first), its overtime (over T) priced and counted as time warp (the loop's second penalty, mu); nv 0: none
static _Thread_local int vt_nv;
static _Thread_local const int *vt_beg, *vt_of;
static _Thread_local double vt_T;
static _Thread_local const double *vt_s;
void pfa_route_vehicles(int nv, const int *beg, const int *of, double T, const double *s) {
    vt_nv = nv; vt_beg = beg; vt_of = of; vt_T = T; vt_s = s;
}
static inline double arc_e(const LS *S, int a, int b);

#ifdef ROUTE_CC
static inline double ls_t(const LS *S, int i, int j) {   // the travel time (ls_d, the length, is 0)
    if (S->D16) return S->D16[(long)i * (S->nc + 1) + j];
    if (S->Dm) return S->Dm[(long)i * S->dn + j];
    return tour_dist(S->x, S->y, S->round_mode, i, j);
}
#define SG_D ls_t
#else
#define SG_D ls_d   // the segments' travel
#endif
static inline __attribute__((always_inline)) double ls_d(const LS *S, int i, int j) {   // (else a call per lookup)
#ifdef ROUTE_CC
    (void)S; (void)i; (void)j; return 0.0;   // no length: the cost is the segments' (warp at mu 1)
#endif
    if (S->D16) return S->D16[(long)i * (S->nc + 1) + j];
    if (S->Dm) return S->Dm[(long)i * S->dn + j];
    return tour_dist(S->x, S->y, S->round_mode, i, j);
}
// (a lookup is written from, to: the depot's row may differ from its column, from the start and to the end (prizes);
// the customers' distances are symmetric to the bit)
static inline double ls_pen(const LS *S, int load) { return load > S->Q ? S->lambda * (load - S->Q) : 0.0; }
// route r's penalty (its own capacity with vehicle types); the fixed cost's change when r goes from a to b customers
static inline double ls_penr(const LS *S, int r, int load) { if (!S->rq) return ls_pen(S, load); return load > S->rq[r] ? S->lambda * (load - S->rq[r]) : 0.0; }
static inline double ls_fx(const LS *S, int r, int a, int b) { return S->rf ? S->rf[r] * ((b > 0) - (a > 0)) : 0.0; }
// with rates: the unscaled length of route r's edges from index k to its end (e[k ..], e[len] back to the depot)
static inline double ls_tail(const LS *S, int r, int k) { const Route *R = &S->R[r]; return (R->dist - R->dc[k]) / S->ra[r]; }
static inline int ls_city(const Route *R, int i) { return i < 0 || i >= R->len ? R->dep : R->seq[i]; }
// two routes from the same depot (copies at one place)
static inline int ls_samedep(const LS *S, const Route *A, const Route *B) { return A->dep == B->dep || (S->x[A->dep] == S->x[B->dep] && S->y[A->dep] == S->y[B->dep]); }

#ifdef ROUTE_SP
// pickups, set by pfa_route_pickups() for the next calls: per city (the depot 0, customers 1 .. sp_n) its delivery and
// pickup; a whole route's peak load over the capacity is read as time warp (simultaneous pickup and delivery). A depot
// delivers and picks up SP_M, so a segment holding both ends (a whole route) peaks at 2 SP_M plus its load and any other
// at most SP_M plus its load: sp_top is 2 SP_M plus the capacity
#define SP_M (1 << 29)
static _Thread_local const int *sp_dl, *sp_pk;
static _Thread_local int sp_n, sp_top;
void pfa_route_pickups(int n, int q, const int *dl, const int *pk) { sp_n = n; sp_top = dl ? 2 * SP_M + q : q; sp_dl = dl; sp_pk = pk; }
static inline Seg sg_city(const double *tw, int c, int id) {
    // With separate backhauls the ordinary load counts deliveries. Store the pickup load
    // in dur and count customers of each kind to price pickup-before-delivery pairs.
    if (!sp_dl) {
        int customer = c > 0 && c <= sp_n, pick = customer ? sp_pk[c] : 0;
        return (Seg){.dur=pick, .a=id, .b=id, .dl=customer && !pick, .pk=pick > 0};
    }
    const double *w = tw + 3 * c;
    const int dep = c == 0 || c > sp_n, dl = dep ? SP_M : sp_dl[c], pk = dep ? SP_M : sp_pk[c];
    return (Seg){w[2], 0.0, w[0], w[1], id, id, dl, pk, dl > pk ? dl : pk};
}
static inline Seg sg_join(Seg A, Seg B, double d) {   // A then B, d the travel from A's last city to B's first
    if (!sp_dl) {
        Seg C = {.dur=A.dur + B.dur, .a=A.a, .b=B.b, .dl=A.dl + B.dl, .pk=A.pk + B.pk,
                 .pl=A.pl + B.pl + A.pk * B.dl};
        C.warp = fmax(0, C.dur - sp_top) + (double)sp_top * C.pl + (C.pk && !C.dl);
        return C;
    }
    const double delta = A.dur - A.warp + d, wait = fmax(B.e - delta - A.l, 0.0), warp = fmax(A.e + delta - B.l, 0.0);
    const int x = A.pl + B.dl, y = B.pl + A.pk, pl = x > y ? x : y;   // B's deliveries ride through A, A's pickups through B
    Seg C = {A.dur + B.dur + d + wait, A.warp + B.warp + warp, fmax(B.e - delta, A.e) - wait, fmin(B.l - delta, A.l) + warp, A.a, B.b, A.dl + B.dl, A.pk + B.pk, pl};
    if (pl > sp_top) C.warp += pl - sp_top;   // a whole route: its load over the capacity
    return C;
}
#elif defined(ROUTE_MT)
// trips, set by pfa_route_trips() for the next calls: customers 1 .. mt_n with their demands (the depot first), every
// city above them a reload; a trip's load over the capacity q is read as time warp at w per unit. With charge k > 0 a
// trip's load also gains k per unit of travel (the reloads charging stations, at distance zero from each other, so
// unused ones park in a route of their own): a hop between two reloads in a route holding a customer costs one trip
// q over; with s >= 0 the reloads up to s are stations, apart, those above s the depot's copies, at distance zero from
// the stations, and only a hop between a station and a depot's copy costs that
static _Thread_local const int *mt_dem;
static _Thread_local int mt_n, mt_s;
static _Thread_local double mt_q, mt_w, mt_k;
void pfa_route_trips(int n, double q, double w, const int *dem, double k, int s) {
    mt_n = n; mt_q = q; mt_w = w; mt_dem = dem; mt_k = k; mt_s = s;
}
static inline Seg sg_city(const double *tw, int c, int id) {
    const double *w = tw + 3 * c;
    const int r = c == 0 || c > mt_n, t = c > 0 && r ? mt_s < 0 ? 3 : 1 + (c > mt_s) : 0;   // t: 1 a station, 2 a depot's copy, 3 either
    const double h = r ? 0.0 : mt_dem[c];
    return (Seg){w[2], 0.0, w[0], w[1], 0.0, h, h, id, id, r, t, t, !r};
}
static inline Seg sg_join(Seg A, Seg B, double d) {   // A then B, d the travel from A's last city to B's first
    const double delta = A.dur - (A.warp - A.x) + d;   // A's time warp without its load excess
    const double wait = fmax(B.e - delta - A.l, 0.0), warp = fmax(A.e + delta - B.l, 0.0);
    const double l = A.t + B.h + mt_k * d;   // the trip that closes between them
    double x = A.r && B.r && l > mt_q ? mt_w * (l - mt_q) : 0.0;
    int z = A.z | B.z;
    if (mt_k > 0.0) { z |= (A.g && B.f && (A.g | B.f) == 3) << 1; if (z == 3 && A.z != 3 && B.z != 3) x += mt_w * mt_q; }
    return (Seg){A.dur + B.dur + d + wait, A.warp + B.warp + warp + x, fmax(B.e - delta, A.e) - wait,
                 fmin(B.l - delta, A.l) + warp, A.x + B.x + x, A.r ? A.h : l, B.r ? B.t : l, A.a, B.b,
                 A.r | B.r, A.f, B.g, z};
}
#elif defined(ROUTE_CC)
static inline Seg sg_city(const double *tw, int c, int id) {
    const double *w = tw + 3 * c;
    return (Seg){w[2], 0.0, w[0], w[1], id, id, c > 0};
}
static inline Seg sg_join(Seg A, Seg B, double d) {   // B's customers arrive A's duration and the travel later
    return (Seg){A.dur + B.dur + d, A.warp + B.warp + B.n * (A.dur + d), A.e, A.l, A.a, B.b, A.n + B.n};
}
static inline Seg cc_reverse(Seg A) {
    // Symmetric travel and zero service: arrival t becomes duration minus t.
    return (Seg){A.dur, A.n * A.dur - A.warp, A.e, A.l, A.b, A.a, A.n};
}
#else
static inline Seg sg_city(const double *tw, int c, int id) { const double *w = tw + 3 * c; return (Seg){w[2], 0.0, w[0], w[1], id, id}; }
static inline Seg sg_join(Seg A, Seg B, double d) {   // A then B, d the travel from A's last city to B's first
    const double delta = A.dur - A.warp + d, wait = fmax(B.e - delta - A.l, 0.0), warp = fmax(A.e + delta - B.l, 0.0);
    return (Seg){A.dur + B.dur + d + wait, A.warp + B.warp + warp, fmax(B.e - delta, A.e) - wait, fmin(B.l - delta, A.l) + warp, A.a, B.b};
}
#endif
static inline Seg sg_c(const LS *S, int c) { return sg_city(S->tw, c, c); }
static inline Seg sg_cat(const LS *S, Seg A, Seg B) { return sg_join(A, B, SG_D(S, A.b, B.a)); }
#undef SG_D
static inline Seg sg_add(const LS *S, Seg A, int c) { return sg_cat(S, A, sg_c(S, c)); }
// the time warp of the route R with positions lo .. hi read as mid[0 .. hi - lo] (a permutation within the route)
static double sg_mid(const LS *S, const Route *R, int lo, int hi, const int *mid) {
    Seg A = R->fw[lo];
    for (int q = 0; q <= hi - lo; q++) A = sg_add(S, A, mid[q]);
    return sg_cat(S, A, R->bw[hi + 1]).warp;
}
// the time warp of the route R without its index i (-1: none) and with c (0: none) after its index p (p != i)
static double sg_movein(const LS *S, const Route *R, int i, int p, int c) {
    if (!c) return sg_cat(S, R->fw[i], R->bw[i + 1]).warp;
    if (i < 0) return sg_cat(S, sg_add(S, R->fw[p + 1], c), R->bw[p + 1]).warp;
    Seg A;
    if (p < i) { A = sg_add(S, R->fw[p + 1], c); for (int q = p + 1; q < i; q++) A = sg_add(S, A, R->seq[q]); return sg_cat(S, A, R->bw[i + 1]).warp; }
    A = R->fw[i];
    for (int q = i + 1; q <= p; q++) A = sg_add(S, A, R->seq[q]);
    return sg_cat(S, sg_add(S, A, c), R->bw[p + 1]).warp;
}

static void ls_update(LS *S, int r) {
    Route *R = &S->R[r];
    int load = 0;
    if (S->dl) S->dl[S->dd[r]] -= R->load;
    double dist = 0.0;
    R->cum[0] = 0;
    for (int i = 0; i < R->len; i++) {
        int c = R->seq[i];
        S->rof[c] = r; S->pof[c] = i;
        load += S->dem[c]; R->cum[i + 1] = load;
        R->e[i] = S->ori ? arc_e(S, i == 0 ? 0 : R->seq[i - 1], c) : ls_d(S, i == 0 ? R->dep : R->seq[i - 1], c);
        dist += R->e[i];
    }
    R->e[R->len] = S->ori ? arc_e(S, R->len ? R->seq[R->len - 1] : 0, 0) : ls_d(S, R->len ? R->seq[R->len - 1] : R->dep, R->dep);
    dist += R->len ? R->e[R->len] : 0.0;
    if (S->ra) {   // rates: the edges scaled by the route's, and their prefix sums
        const double a = S->ra[r];
        dist = 0.0; R->dc[0] = 0.0;
        for (int i = 0; i <= R->len; i++) { R->e[i] *= a; if (i < R->len || R->len) dist += R->e[i]; R->dc[i + 1] = dist; }
    }
    if (S->vof) {   // vehicles: the duration's prefix sums (dc[i] to seq[i - 1], its service done), the route's, its vehicle's
        R->dc[0] = 0.0;
        for (int i = 0; i < R->len; i++) R->dc[i + 1] = R->dc[i] + R->e[i] + S->vs[R->seq[i]];
        R->du = R->len ? R->dc[R->len] + R->e[R->len] : 0.0;
        const int v = S->vof[r];
        double s = 0.0;
        for (int q = S->vbeg[v]; q < S->vbeg[v + 1]; q++) s += S->R[q].du;
        if (s != S->vd[v] && S->vre) S->vst[v] = S->vlast = S->clock + 1;   // (the route's own stamp, below)
        S->vd[v] = s;
    }
    R->load = load; R->dist = dist; R->stamp = ++S->clock;
    if (S->dl) S->dl[S->dd[r]] += load;
    if (S->ang && R->len) {   // the least arc about the depot holding the route's customers, grown one at a time
        R->sa = S->ang[R->seq[0]]; R->sw = 0;
        for (int i = 1; i < R->len; i++) {
            const int a = S->ang[R->seq[i]], in = (a - R->sa) & 0xFFFF;
            if (in <= R->sw) continue;
            const int after = in - R->sw, before = (R->sa - a) & 0xFFFF;
            if (after <= before) R->sw = in; else { R->sa = a; R->sw += before; }
        }
    }
    if (S->tw) {
        R->fw[0] = R->bw[R->len] = sg_c(S, R->dep);
        for (int i = 0; i < R->len; i++) R->fw[i + 1] = sg_add(S, R->fw[i], R->seq[i]);
        for (int i = R->len - 1; i >= 0; i--) R->bw[i] = sg_cat(S, sg_c(S, R->seq[i]), R->bw[i + 1]);
        R->warp = sg_cat(S, R->fw[R->len], R->bw[R->len]).warp;
    }
}

// Removes the block seq[i .. i + cnt) from R; inserts block (cnt cities) into R before index j (the indices after a
// removal from the same route are the caller's to shift).
static void ls_remove(Route *R, int i, int cnt) { memmove(R->seq + i, R->seq + i + cnt, sizeof(int) * (R->len - i - cnt)); R->len -= cnt; }
static void ls_insert(Route *R, int j, const int *block, int cnt) { ls_room(R, R->len + cnt); memmove(R->seq + j + cnt, R->seq + j, sizeof(int) * (R->len - j)); memcpy(R->seq + j, block, sizeof(int) * cnt); R->len += cnt; }

// Moves the block seq[i .. i + cnt) of route ru to sit after index j of route rv (j = -1: the route's start), the
// block reversed if asked.
static void ls_relocate(LS *S, int ru, int i, int cnt, int rv, int j, int reversed) {
    int block[2];
    for (int q = 0; q < cnt; q++) block[q] = S->R[ru].seq[reversed ? i + cnt - 1 - q : i + q];
    ls_remove(&S->R[ru], i, cnt);
    if (ru == rv && j > i) j -= cnt;
    ls_insert(&S->R[rv], j + 1, block, cnt);
    ls_update(S, ru);
    if (rv != ru) ls_update(S, rv);
    S->moves++;
}

// Swaps the block seq[i .. i + a) of route ru with seq[j .. j + b) of route rv (disjoint blocks).
static void ls_swap_blocks(LS *S, int ru, int i, int a, int rv, int j, int b) {
    int A[2], B[2];
    for (int q = 0; q < a; q++) A[q] = S->R[ru].seq[i + q];
    for (int q = 0; q < b; q++) B[q] = S->R[rv].seq[j + q];
    if (ru != rv) {
        ls_remove(&S->R[ru], i, a); ls_insert(&S->R[ru], i, B, b);
        ls_remove(&S->R[rv], j, b); ls_insert(&S->R[rv], j, A, a);
        ls_update(S, ru); ls_update(S, rv);
    } else {   // the later block first, so the earlier one's index stands
        if (i < j) { ls_remove(&S->R[ru], j, b); ls_insert(&S->R[ru], j, A, a); ls_remove(&S->R[ru], i, a); ls_insert(&S->R[ru], i, B, b); }
        else { ls_remove(&S->R[ru], i, a); ls_insert(&S->R[ru], i, B, b); ls_remove(&S->R[ru], j, b); ls_insert(&S->R[ru], j, A, a); }
        ls_update(S, ru);
    }
    S->moves++;
}

// A zero prefix cuts at the depot. Two zero prefixes exchange whole routes between vehicles.
static void ls_exchange(LS *S, int ru, int a, int rv, int b) {
    Route *U = &S->R[ru], *V = &S->R[rv];
    ls_room(U, a + (V->len - b)); ls_room(V, b + (U->len - a));
    route_swap_tails(U->seq, &U->len, a, V->seq, &V->len, b, sizeof(int), S->buf);
    ls_update(S, ru); ls_update(S, rv);
}

static inline void arc_flip(LS *S, const Route *R, int lo, int hi) { for (int q = lo; q <= hi; q++) S->ori[R->seq[q]] ^= 1; }

// Join the prefixes and the tails, flipping each reversed arc. Save U's tail before overwriting it with V's prefix.
static void ls_join(LS *S, int ru, int a, int rv, int b) {
    Route *U = &S->R[ru], *V = &S->R[rv];
    const int tu = U->len - a, tv = V->len - b;
    ls_room(U, a + b); ls_room(V, tu + tv);
    if (S->ori) { arc_flip(S, U, a, U->len - 1); arc_flip(S, V, 0, b - 1); }
    for (int q = 0; q < tu; q++) S->buf[q] = U->seq[U->len - 1 - q];
    for (int q = 0; q < b; q++) U->seq[a + q] = V->seq[b - 1 - q];
    memmove(V->seq + tu, V->seq + b, sizeof(int) * tv);
    memcpy(V->seq, S->buf, sizeof(int) * tu);
    U->len = a + b; V->len = tu + tv;
    ls_update(S, ru); ls_update(S, rv);
}

static inline double ls_dpen2(const LS *S, int la, int lb, int d) { return ls_pen(S, la - d) - ls_pen(S, la) + ls_pen(S, lb + d) - ls_pen(S, lb); }
static inline double ls_dk(const LS *S, int d, int load) { return load > S->dk[d] ? S->lambda * (load - S->dk[d]) : 0.0; }
// the depots' penalty change when load x leaves route ra's depot for route rb's
static inline double ls_ddep(const LS *S, int ra, int rb, int x) {
    if (!S->dl) return 0.0;
    const int a = S->dd[ra], b = S->dd[rb];
    if (a == b) return 0.0;
    return ls_dk(S, a, S->dl[a] - x) - ls_dk(S, a, S->dl[a]) + ls_dk(S, b, S->dl[b] + x) - ls_dk(S, b, S->dl[b]);
}
static inline double ls_dpen2r(const LS *S, int ra, int rb, int la, int lb, int d) { if (!S->rq) return ls_dpen2(S, la, lb, d); return ls_penr(S, ra, la - d) - ls_penr(S, ra, la) + ls_penr(S, rb, lb + d) - ls_penr(S, rb, lb) + ls_ddep(S, ra, rb, d); }
// a route's stamp for its tests: with vehicles also its vehicle's last change
static inline int ls_rst(const LS *S, int r) { const int s = S->R[r].stamp; if (!S->vof) return s; const int w = S->vst[S->vof[r]]; return w > s ? w : s; }
// vehicles: the penalty of a vehicle's duration d; its change when route ra's duration changes by da and rb's by db (ra
// == rb: one route, db 0)
static inline double ls_ot(const LS *S, double d) { return d > S->vT ? S->mu * (d - S->vT) : 0.0; }
static inline double ls_vt2(const LS *S, int ra, int rb, double da, double db) {
    const int a = S->vof[ra], b = S->vof[rb];
    const double A = S->vd[a];
    if (a == b) return ls_ot(S, A + da + db) - ls_ot(S, A);
    const double B = S->vd[b];
    return ls_ot(S, A + da) - ls_ot(S, A) + ls_ot(S, B + db) - ls_ot(S, B);
}

// With flat: whether a move changing the route R's length by dl, g its gain before the time warp, fails to beat best by
// the warp of R's new length (w0 the warp it replaces), a margin past the rounding of the segments' sums (a move
// nearer than that priced by the segments)
static inline int ls_flat(const LS *S, const Route *R, double g, double dl, double w0, double best) {
    return S->flat > 0 && g + S->mu * (fmax(0.0, R->dist + dl - S->flat) - w0 - 1e-9 * (S->flat + R->dist)) >= best;
}

// u (route ru, index i) against the place after index j of route rv (j = -1 the start; v the city there, 0 at the
// start). Returns 1 when a move was applied.
static inline __attribute__((always_inline)) int ls_move(LS *S, int u, int rv, int j) {
    const int ru = S->rof[u], i = S->pof[u];
    Route *RU = &S->R[ru], *RV = &S->R[rv];
    const int inter = ru != rv;
    const int P = ls_city(RU, i - 1), N = ls_city(RU, i + 1), N2 = ls_city(RU, i + 2);
    const int v = ls_city(RV, j), Nv = ls_city(RV, j + 1), Pv = ls_city(RV, j - 1);
    if (v == u) return 0;   // a customer against itself (a candidate list may hold it when coordinates coincide)
    // vehicles: their sums and overtime prices read once (VT2: the change of the two vehicles' price, as ls_vt2); VTG: g
    // with that change added, or, where g plus the least it can be (lo: overtime can at most fall to zero) already fails,
    // that bound (the same decision: the sums are monotone), the price not read
    const int va = S->vof ? S->vof[ru] : 0, vb = S->vof ? S->vof[rv] : 0;
    const double VA = S->vof ? S->vd[va] : 0.0, VB = S->vof ? S->vd[vb] : 0.0, oA = S->vof ? ls_ot(S, VA) : 0.0, oB = S->vof ? ls_ot(S, VB) : 0.0;
    const double lo = va == vb ? -oA : -(oA + oB);
#define VT2(da, db) (va == vb ? ls_ot(S, VA + (da) + (db)) - oA : ls_ot(S, VA + (da)) - oA + ls_ot(S, VB + (db)) - oB)
#define VTG(g, da, db) ((g) + lo >= -S->eps ? (g) + lo : (g) + VT2(da, db))
    const int du = S->dem[u], dv = j >= 0 ? S->dem[v] : 0;
    const int x = i + 1 < RU->len ? RU->seq[i + 1] : 0, dx = x ? S->dem[x] : 0;
    const double *EU = RU->e, *EV = RV->e;
    const double aU = S->ra ? S->ra[ru] : 1.0, aV = S->ra ? S->ra[rv] : 1.0;   // rates: new edges cost (a - 1) more, moved ones the rates' difference
    double g;
    const int T = S->tw != NULL;   // time windows: mu times the change of the routes' time warp is added (W1, W2)
    const double mu = S->mu, w0 = T ? RU->warp + (inter ? RV->warp : 0.0) : 0.0;
    int *mid = S->buf;
#define W1(a) (mu * ((a) - w0))
#define W2(a, b) (mu * ((a) + (b) - w0))
#define TWOK(gg) ((gg) - mu * w0 < -S->eps)   // the time warp can at most fall to zero: below this bound no move gains
#define FLAT(gg) ls_flat(S, RU, gg, gg, w0, -S->eps)   // within u's route: the warp of its length rejects it
#define FLAT2(lu, lv) (S->flat > 0 && g + mu * (fmax(0.0, (lu) - S->flat) + fmax(0.0, (lv) - S->flat) - w0 \
                       - 1e-9 * (2 * S->flat + RU->dist + RV->dist)) >= -S->eps)   // across: the routes' new lengths (segments' durations) reject it
    // Within one unpenalised route a move changes only its boundary edges.
    // Check their exact sign when cancellation could account for the gain.
#define SHORTER(d, n, ...) (inter || T || S->vof || S->ra || (d) < -32 * DBL_EPSILON * RU->dist || \
                            seg_gain(d, (double[]){__VA_ARGS__}, n))
    // relocate u after v
    if (!(ru == rv && (j == i || j == i - 1))) {
        g = ls_d(S, P, N) - EU[i] - EU[i + 1] + ls_d(S, v, u) + ls_d(S, u, Nv) - EV[j + 1];
        if (inter) { g += ls_dpen2r(S, ru, rv, RU->load, RV->load, du); if (S->rf) g += ls_fx(S, ru, RU->len, RU->len - 1) + ls_fx(S, rv, RV->len, RV->len + 1); }
        if (S->vof) g = inter ? VTG(g, ls_d(S, P, N) - EU[i] - EU[i + 1] - S->vs[u], ls_d(S, v, u) + ls_d(S, u, Nv) - EV[j + 1] + S->vs[u])
                               : VTG(g, g, 0.0);
        if (S->ra) g += (aU - 1.0) * ls_d(S, P, N) + (aV - 1.0) * (ls_d(S, v, u) + ls_d(S, u, Nv));
        if (T) {
            if (!TWOK(g)) g = 0.0;
            else if (inter) g += W2(sg_movein(S, RU, i, 0, 0), sg_movein(S, RV, -1, j, u));
            else if (FLAT(g)) g = 0.0;
            else if (j < i) { mid[0] = u; memcpy(mid + 1, RU->seq + j + 1, sizeof(int) * (i - j - 1)); g += W1(sg_mid(S, RU, j + 1, i, mid)); }
            else { memcpy(mid, RU->seq + i + 1, sizeof(int) * (j - i)); mid[j - i] = u; g += W1(sg_mid(S, RU, i, j, mid)); }
        }
        if (g < -S->eps && SHORTER(g, 6, ls_d(S, P, N), -EU[i], -EU[i + 1], ls_d(S, v, u), ls_d(S, u, Nv), -EV[j + 1])) {
            ls_relocate(S, ru, i, 1, rv, j, 0); return 1;
        }
    }
    // relocate (u, x) after v, as is or reversed
    if (x && !(ru == rv && (j == i || j == i + 1 || j == i - 1))) {
        double base = ls_d(S, P, N2) - EU[i] - EU[i + 2] - EV[j + 1];
        if (inter) { base += ls_dpen2r(S, ru, rv, RU->load, RV->load, du + dx); if (S->rf) base += ls_fx(S, ru, RU->len, RU->len - 2) + ls_fx(S, rv, RV->len, RV->len + 2); }
        double g1 = base + ls_d(S, v, u) + ls_d(S, x, Nv), g2 = base + ls_d(S, v, x) + ls_d(S, u, Nv);
        if (S->vof && inter) {   // the pair's edge and service go along
            const double sx = S->vs[u] + S->vs[x], dU = ls_d(S, P, N2) - EU[i] - EU[i + 1] - EU[i + 2] - sx, dV = EU[i + 1] + sx - EV[j + 1];
            g1 = VTG(g1, dU, dV + ls_d(S, v, u) + ls_d(S, x, Nv)); g2 = VTG(g2, dU, dV + ls_d(S, v, x) + ls_d(S, u, Nv));
        } else if (S->vof) { g1 = VTG(g1, g1, 0.0); g2 = VTG(g2, g2, 0.0); }
        if (S->ra) {
            const double c = (aU - 1.0) * ls_d(S, P, N2) + (aV - aU) * ls_d(S, u, x);
            g1 += c + (aV - 1.0) * (ls_d(S, v, u) + ls_d(S, x, Nv)); g2 += c + (aV - 1.0) * (ls_d(S, v, x) + ls_d(S, u, Nv));
        }
        if (T) for (int o = 0; o < 2; o++) {   // o = 0 as is, 1 reversed
            const int b0 = o ? x : u, b1 = o ? u : x;
            double w;
            if (!TWOK(o ? g2 : g1) || (!inter && FLAT(o ? g2 : g1))) { if (o) g2 = 0.0; else g1 = 0.0; continue; }
            if (inter) {
                Seg A = sg_add(S, sg_add(S, RV->fw[j + 1], b0), b1);
                w = W2(sg_cat(S, RU->fw[i], RU->bw[i + 2]).warp, sg_cat(S, A, RV->bw[j + 1]).warp);
            } else if (j < i) { mid[0] = b0; mid[1] = b1; memcpy(mid + 2, RU->seq + j + 1, sizeof(int) * (i - j - 1)); w = W1(sg_mid(S, RU, j + 1, i + 1, mid)); }
            else { memcpy(mid, RU->seq + i + 2, sizeof(int) * (j - i - 1)); mid[j - i - 1] = b0; mid[j - i] = b1; w = W1(sg_mid(S, RU, i, j, mid)); }
            if (o) g2 += w; else g1 += w;
        }
        if (g1 < -S->eps && !SHORTER(g1, 6, ls_d(S, P, N2), -EU[i], -EU[i + 2], -EV[j + 1], ls_d(S, v, u), ls_d(S, x, Nv))) g1 = 0;
        if (g2 < -S->eps && !SHORTER(g2, 6, ls_d(S, P, N2), -EU[i], -EU[i + 2], -EV[j + 1], ls_d(S, v, x), ls_d(S, u, Nv))) g2 = 0;
        if (g1 < -S->eps || g2 < -S->eps) { ls_relocate(S, ru, i, 2, rv, j, g2 < g1); return 1; }
    }
    if (j < 0) {   // v is the depot: the 2-opt* with the route's whole tail
        // Customer pairs miss the 2-opt cut on the first edge. Reverse the prefix through u.
        if (S->plain && !inter && i >= 2 && i + 1 < RU->len) {
            g = ls_d(S, v, u) + ls_d(S, Nv, N) - EU[0] - EU[i + 1];
            if (g < -S->eps && SHORTER(g, 4, ls_d(S, v, u), ls_d(S, Nv, N), -EU[0], -EU[i + 1])) {
                for (int l = 0, h = i; l < h; l++, h--) { int t = RU->seq[l]; RU->seq[l] = RU->seq[h]; RU->seq[h] = t; }
                ls_update(S, ru); S->moves++; return 1;
            }
        }
#ifdef ROUTE_CC
        // Closing the route at its other end can improve the arrival sum.
        if (!inter && i == RU->len - 1 && i > 0 &&
            sg_cat(S, RU->fw[0], cc_reverse(RU->fw[i + 1])).warp < RU->warp - S->eps) {
            for (int l = 0, h = i; l < h; l++, h--) { int t = RU->seq[l]; RU->seq[l] = RU->seq[h]; RU->seq[h] = t; }
            ls_update(S, ru); S->moves++; return 1;
        }
#endif
        if (!inter || (S->md && !ls_samedep(S, RU, RV))) return 0;
        int tailU = RU->load - RU->cum[i + 1];
        g = ls_d(S, u, Nv) + ls_d(S, RV->dep, N) - EU[i + 1] - EV[0]
            + ls_penr(S, ru, RU->cum[i + 1] + RV->load) + ls_penr(S, rv, tailU) - ls_penr(S, ru, RU->load) - ls_penr(S, rv, RV->load);
        if (S->rf) g += ls_fx(S, rv, RV->len, RU->len - i - 1);
        if (S->ra) g += (aU - 1.0) * ls_d(S, u, Nv) + (aV - 1.0) * ls_d(S, RV->dep, N) + (aU - aV) * ls_tail(S, rv, 1) + (aV - aU) * ls_tail(S, ru, i + 2);
        const double hu = S->vof ? RU->dc[i + 1] : 0.0;   // vehicles: u's head's duration
        if (S->vof) g = VTG(g, hu + ls_d(S, u, Nv) + RV->du - EV[0] - RU->du, ls_d(S, RV->dep, N) + RU->du - hu - EU[i + 1] - RV->du);
        if (T) g = TWOK(g) ? g + W2(sg_cat(S, RU->fw[i + 1], RV->bw[0]).warp, sg_cat(S, RV->fw[0], RU->bw[i + 1]).warp) : 0.0;
        if (g < -S->eps && (i + 1 < RU->len || RV->len)) {   // u's head takes v's route; v's route becomes u's tail (moving a customer)
            ls_exchange(S, ru, i + 1, rv, 0); S->moves++; return 1;
        }
        const int lastU = RU->seq[RU->len - 1];   // (u's tail's last now first: from the start, not to the end)
        g = ls_d(S, u, RU->dep) + ls_d(S, N, Nv) - EU[i + 1] - EV[0]   // the other 2-opt*: u's route ends at u, u's tail reversed goes before v's route
            + ls_penr(S, ru, RU->cum[i + 1]) + ls_penr(S, rv, tailU + RV->load) - ls_penr(S, ru, RU->load) - ls_penr(S, rv, RV->load)
            + (N != RU->dep ? ls_d(S, RU->dep, lastU) - ls_d(S, lastU, RU->dep) : 0.0);
        if (S->rf) g += ls_fx(S, rv, RV->len, RV->len + RU->len - i - 1);
        if (S->ra) g += (aU - 1.0) * ls_d(S, u, RU->dep) + (aV - 1.0) * (ls_d(S, N, Nv) + (N != RU->dep ? ls_d(S, RU->dep, lastU) - ls_d(S, lastU, RU->dep) : 0.0))
                        + (aV - aU) * ls_tail(S, ru, i + 2);
        if (S->vof) g = VTG(g, hu + ls_d(S, u, RU->dep) - RU->du,
                                N != RU->dep ? ls_d(S, RU->dep, lastU) + RU->du - hu - EU[i + 1] - EU[RU->len] + ls_d(S, N, Nv) - EV[0] : 0.0);
        if (T && TWOK(g) && !(N != RU->dep && FLAT2(RU->fw[i + 1].dur + ls_d(S, u, RU->dep),
                                                     ls_d(S, RU->dep, lastU) + RU->bw[i + 1].dur - ls_d(S, lastU, RU->dep) + ls_d(S, N, Nv) + RV->bw[0].dur))) {
#ifdef ROUTE_CC
            Seg A = cc_reverse(RU->bw[i + 1]);
#else
            Seg A = RV->fw[0];
            for (int q = RU->len - 1; q > i; q--) A = sg_add(S, A, RU->seq[q]);
#endif
            g += W2(sg_cat(S, RU->fw[i + 1], RU->bw[RU->len]).warp, sg_cat(S, A, RV->bw[0]).warp);
        } else if (T) g = 0.0;
        if (g < -S->eps && N != RU->dep) {   // (u last: nothing moves)
            ls_join(S, ru, i + 1, rv, 0); S->moves++; return 1;
        }
        return 0;
    }
    // swap u and v
    if (!S->dup && !(ru == rv && (j == i - 1 || j == i + 1 || j == i))) {
        g = ls_d(S, P, v) + ls_d(S, v, N) - EU[i] - EU[i + 1] + ls_d(S, Pv, u) + ls_d(S, u, Nv) - EV[j] - EV[j + 1];
        if (inter) g += ls_dpen2r(S, ru, rv, RU->load, RV->load, du - dv);
        if (S->vof) g = inter ? VTG(g, ls_d(S, P, v) + ls_d(S, v, N) - EU[i] - EU[i + 1] + S->vs[v] - S->vs[u],
                                         ls_d(S, Pv, u) + ls_d(S, u, Nv) - EV[j] - EV[j + 1] + S->vs[u] - S->vs[v]) : VTG(g, g, 0.0);
        if (S->ra) g += (aU - 1.0) * (ls_d(S, P, v) + ls_d(S, v, N)) + (aV - 1.0) * (ls_d(S, Pv, u) + ls_d(S, u, Nv));
        if (T) {
            if (!TWOK(g)) g = 0.0;
            else if (inter) g += W2(sg_cat(S, sg_add(S, RU->fw[i], v), RU->bw[i + 1]).warp, sg_cat(S, sg_add(S, RV->fw[j], u), RV->bw[j + 1]).warp);
            else if (FLAT(g)) g = 0.0;
            else {
                const int lo = i < j ? i : j, hi = i < j ? j : i;
                memcpy(mid, RU->seq + lo, sizeof(int) * (hi - lo + 1)); mid[0] = RU->seq[hi]; mid[hi - lo] = RU->seq[lo];
                g += W1(sg_mid(S, RU, lo, hi, mid));
            }
        }
        if (g < -S->eps && SHORTER(g, 8, ls_d(S, P, v), ls_d(S, v, N), -EU[i], -EU[i + 1], ls_d(S, Pv, u), ls_d(S, u, Nv), -EV[j], -EV[j + 1])) {
            ls_swap_blocks(S, ru, i, 1, rv, j, 1); return 1;
        }
    }
    // swap (u, x) with v
    if (x && !(ru == rv && (j >= i - 1 && j <= i + 2))) {
        g = ls_d(S, P, v) + ls_d(S, v, N2) - EU[i] - EU[i + 2] + ls_d(S, Pv, u) + ls_d(S, x, Nv) - EV[j] - EV[j + 1];
        if (inter) g += ls_dpen2r(S, ru, rv, RU->load, RV->load, du + dx - dv);
        if (S->vof) g = inter ? VTG(g, ls_d(S, P, v) + ls_d(S, v, N2) - EU[i] - EU[i + 1] - EU[i + 2] + S->vs[v] - S->vs[u] - S->vs[x],
                                         ls_d(S, Pv, u) + EU[i + 1] + ls_d(S, x, Nv) - EV[j] - EV[j + 1] + S->vs[u] + S->vs[x] - S->vs[v]) : VTG(g, g, 0.0);
        if (S->ra) g += (aU - 1.0) * (ls_d(S, P, v) + ls_d(S, v, N2)) + (aV - 1.0) * (ls_d(S, Pv, u) + ls_d(S, x, Nv)) + (aV - aU) * ls_d(S, u, x);
        if (T) {
            if (!TWOK(g)) g = 0.0;
            else if (inter) g += W2(sg_cat(S, sg_add(S, RU->fw[i], v), RU->bw[i + 2]).warp, sg_cat(S, sg_add(S, sg_add(S, RV->fw[j], u), x), RV->bw[j + 1]).warp);
            else if (FLAT(g)) g = 0.0;
            else if (i < j) { mid[0] = v; memcpy(mid + 1, RU->seq + i + 2, sizeof(int) * (j - i - 2)); mid[j - i - 1] = u; mid[j - i] = x; g += W1(sg_mid(S, RU, i, j, mid)); }
            else { mid[0] = u; mid[1] = x; memcpy(mid + 2, RU->seq + j + 1, sizeof(int) * (i - j - 1)); mid[i - j + 1] = v; g += W1(sg_mid(S, RU, j, i + 1, mid)); }
        }
        if (g < -S->eps && SHORTER(g, 8, ls_d(S, P, v), ls_d(S, v, N2), -EU[i], -EU[i + 2], ls_d(S, Pv, u), ls_d(S, x, Nv), -EV[j], -EV[j + 1])) {
            ls_swap_blocks(S, ru, i, 2, rv, j, 1); return 1;
        }
    }
    // swap (u, x) with (v, y)
    const int y = j + 1 < RV->len ? RV->seq[j + 1] : 0, dy = y ? S->dem[y] : 0, Ny = ls_city(RV, j + 2);
    if (x && y && !S->dup && !(ru == rv && (j >= i - 2 && j <= i + 2))) {
        g = ls_d(S, P, v) + ls_d(S, y, N2) - EU[i] - EU[i + 2] + ls_d(S, Pv, u) + ls_d(S, x, Ny) - EV[j] - EV[j + 2];
        if (inter) g += ls_dpen2r(S, ru, rv, RU->load, RV->load, du + dx - dv - dy);
        if (S->vof) g = inter ? VTG(g, ls_d(S, P, v) + EV[j + 1] + ls_d(S, y, N2) - EU[i] - EU[i + 1] - EU[i + 2] + S->vs[v] + S->vs[y] - S->vs[u] - S->vs[x],
                                         ls_d(S, Pv, u) + EU[i + 1] + ls_d(S, x, Ny) - EV[j] - EV[j + 1] - EV[j + 2] + S->vs[u] + S->vs[x] - S->vs[v] - S->vs[y])
                               : VTG(g, g, 0.0);
        if (S->ra) g += (aU - 1.0) * (ls_d(S, P, v) + ls_d(S, y, N2)) + (aV - 1.0) * (ls_d(S, Pv, u) + ls_d(S, x, Ny)) + (aV - aU) * (ls_d(S, u, x) - ls_d(S, v, y));
        if (T) {
            if (!TWOK(g)) g = 0.0;
            else if (inter) g += W2(sg_cat(S, sg_add(S, sg_add(S, RU->fw[i], v), y), RU->bw[i + 2]).warp, sg_cat(S, sg_add(S, sg_add(S, RV->fw[j], u), x), RV->bw[j + 2]).warp);
            else if (FLAT(g)) g = 0.0;
            else {
                const int lo = i < j ? i : j, hi = i < j ? j : i, a0 = RU->seq[lo], a1 = RU->seq[lo + 1], c0 = RU->seq[hi], c1 = RU->seq[hi + 1];
                mid[0] = c0; mid[1] = c1; memcpy(mid + 2, RU->seq + lo + 2, sizeof(int) * (hi - lo - 2)); mid[hi - lo] = a0; mid[hi - lo + 1] = a1;
                g += W1(sg_mid(S, RU, lo, hi + 1, mid));
            }
        }
        if (g < -S->eps && SHORTER(g, 8, ls_d(S, P, v), ls_d(S, y, N2), -EU[i], -EU[i + 2], ls_d(S, Pv, u), ls_d(S, x, Ny), -EV[j], -EV[j + 2])) {
            ls_swap_blocks(S, ru, i, 2, rv, j, 2); return 1;
        }
    }
    if (!inter) {   // 2-opt: reverse the path strictly between u and v's successor edges
        int a = i < j ? i : j, b = i < j ? j : i;
        if (b == a + 1 || S->dup) return 0;
        int ca = RU->seq[a], cb = RU->seq[b], na = RU->seq[a + 1], nb = ls_city(RU, b + 1);
        g = ls_d(S, ca, cb) + ls_d(S, na, nb) - EU[a + 1] - EU[b + 1];
        if (S->ra) g += (aU - 1.0) * (ls_d(S, ca, cb) + ls_d(S, na, nb));
        if (S->vof) g = VTG(g, g, 0.0);
        if (T && TWOK(g) && !FLAT(g)) { Seg A = RU->fw[a + 1]; for (int q = b; q > a; q--) A = sg_add(S, A, RU->seq[q]); g += W1(sg_cat(S, A, RU->bw[b + 1]).warp); }
        else if (T) g = 0.0;
        if (g < -S->eps && SHORTER(g, 4, ls_d(S, ca, cb), ls_d(S, na, nb), -EU[a + 1], -EU[b + 1])) {
            for (int lo = a + 1, hi = b; lo < hi; lo++, hi--) { int t = RU->seq[lo]; RU->seq[lo] = RU->seq[hi]; RU->seq[hi] = t; }
            ls_update(S, ru); S->moves++; return 1;
        }
        return 0;
    }
#undef SHORTER
    // 2-opt* across routes (of one depot)
    if (!S->md || ls_samedep(S, RU, RV)) {
        int headU = RU->cum[i + 1], headV = RV->cum[j + 1], tailU = RU->load - headU, tailV = RV->load - headV;
        const double hu = S->vof ? RU->dc[i + 1] : 0.0, hv = S->vof ? RV->dc[j + 1] : 0.0;   // vehicles: the heads' durations
        if (!S->dup) {   // the tails exchanged
            g = ls_d(S, u, Nv) + ls_d(S, v, N) - EU[i + 1] - EV[j + 1] + ls_penr(S, ru, headU + tailV) + ls_penr(S, rv, headV + tailU) - ls_penr(S, ru, RU->load) - ls_penr(S, rv, RV->load);
            if (S->ra) g += (aU - 1.0) * ls_d(S, u, Nv) + (aV - 1.0) * ls_d(S, v, N) + (aU - aV) * ls_tail(S, rv, j + 2) + (aV - aU) * ls_tail(S, ru, i + 2);
            if (S->vof) g = VTG(g, hu + ls_d(S, u, Nv) + RV->du - hv - EV[j + 1] - RU->du, hv + ls_d(S, v, N) + RU->du - hu - EU[i + 1] - RV->du);
            if (T) g = TWOK(g) ? g + W2(sg_cat(S, RU->fw[i + 1], RV->bw[j + 1]).warp, sg_cat(S, RV->fw[j + 1], RU->bw[i + 1]).warp) : 0.0;
            if (g < -S->eps && (i + 1 < RU->len || j + 1 < RV->len)) {   // the tails exchanged (one at least not empty)
                ls_exchange(S, ru, i + 1, rv, j + 1); S->moves++; return 1;
            }
        }
        g = ls_d(S, u, v) + ls_d(S, N, Nv) - EU[i + 1] - EV[j + 1] + ls_penr(S, ru, headU + headV) + ls_penr(S, rv, tailU + tailV) - ls_penr(S, ru, RU->load) - ls_penr(S, rv, RV->load)
            + ls_d(S, RV->seq[0], RV->dep) - ls_d(S, RV->dep, RV->seq[0]) + (N != RU->dep ? ls_d(S, RU->dep, RU->seq[RU->len - 1]) - ls_d(S, RU->seq[RU->len - 1], RU->dep) : 0.0);   // the reversed heads' and tails' depot ends
        if (S->rf) g += ls_fx(S, rv, RV->len, RU->len - i - 1 + RV->len - j - 1);
        if (S->ra) g += (aU - 1.0) * (ls_d(S, u, v) + ls_d(S, RV->seq[0], RV->dep) - ls_d(S, RV->dep, RV->seq[0]))
                        + (aV - 1.0) * (ls_d(S, N, Nv) + (N != RU->dep ? ls_d(S, RU->dep, RU->seq[RU->len - 1]) - ls_d(S, RU->seq[RU->len - 1], RU->dep) : 0.0))
                        + (aU - aV) * RV->dc[j + 1] / aV + (aV - aU) * ls_tail(S, ru, i + 2);
        if (S->vof) g = VTG(g, hu + ls_d(S, u, v) + hv - EV[0] + ls_d(S, RV->seq[0], RV->dep) - RU->du,
                                (N != RU->dep ? ls_d(S, RU->dep, RU->seq[RU->len - 1]) + RU->du - hu - EU[i + 1] - EU[RU->len] + ls_d(S, N, Nv)
                                              : ls_d(S, RU->dep, Nv)) - hv - EV[j + 1]);
        if (T && TWOK(g) && !(N != RU->dep && FLAT2(RU->fw[i + 1].dur + ls_d(S, u, v) + RV->fw[j + 1].dur - ls_d(S, RV->dep, RV->seq[0]) + ls_d(S, RV->seq[0], RV->dep),
                                                     ls_d(S, RU->dep, RU->seq[RU->len - 1]) + RU->bw[i + 1].dur - ls_d(S, RU->seq[RU->len - 1], RU->dep) + ls_d(S, N, Nv) + RV->bw[j + 1].dur))) {
            // u's head, v's head reversed; the depot, u's tail reversed, v's tail
#ifdef ROUTE_CC
            g += W2(sg_cat(S, RU->fw[i + 1], cc_reverse(RV->fw[j + 1])).warp,
                    sg_cat(S, cc_reverse(RU->bw[i + 1]), RV->bw[j + 1]).warp);
#else
            Seg A = RU->fw[i + 1], B = RV->fw[0];
            for (int q = j; q >= 0; q--) A = sg_add(S, A, RV->seq[q]);
            for (int q = RU->len - 1; q > i; q--) B = sg_add(S, B, RU->seq[q]);
            g += W2(sg_cat(S, A, RU->bw[RU->len]).warp, sg_cat(S, B, RV->bw[j + 1]).warp);
#endif
        } else if (T) g = 0.0;
        if (g < -S->eps) {   // u's head joined to v's head reversed; u's tail reversed joined to v's tail
            ls_join(S, ru, i + 1, rv, j + 1); S->moves++; return 1;
        }
    }
#undef W1
#undef W2
#undef TWOK
#undef FLAT
#undef FLAT2
    return 0;
}
#undef VT2
#undef VTG

static __attribute__((noinline)) int ls_general(LS *S, int u, int rv, int j) { return ls_move(S, u, rv, j); }
static int ls_try_(LS *S, int u, int rv, int j) {
    // Specialise the common compact distance lookup and capacity-only prices once per pair.
    if (S->D16 && !S->tw && !S->vof && !S->md && !S->rq && !S->rf && !S->ra)
        return ls_move(S, u, rv, j);
    return ls_general(S, u, rv, j);
}

#include "route_arcs.c"

// SWAP* (Vidal): for two routes, a customer of each exchanged, each inserted at its best place in the other route
// (its three best insertion points, or the place the other leaves), or one customer moved to its best place in the
// other route; the best such move of the pair applied when it improves. I1, I2: per customer of r1 its three best
// insertion points in r2 (the position after which, and the cost), and per customer of r2 in r1.
static void ls_ins3(const LS *S, int u, const Route *R, Ins3 *I) {
    int p0 = -2, p1 = -2, p2 = -2;   // the three best
    double c0 = INFINITY, c1 = INFINITY, c2 = INFINITY;
    // Ordinary customer distances are symmetric, so the previous db serves as da.
    double da = S->ori ? 0.0 : ls_d(S, R->dep, u);
    for (int p = -1; p < R->len; p++) {
        const int b = p + 1 < R->len ? R->seq[p + 1] : R->dep;
        double c;
        if (S->ori) {
            int o;
            c = arc_ins(S, ls_city(R, p), u, b, &o) - R->e[p + 1];
        } else {
            const double db = ls_d(S, u, b);
#ifdef ROUTE_CC
            c = sg_cat(S, sg_add(S, R->fw[p + 1], u), R->bw[p + 1]).warp - R->warp;
#else
            c = da + db - R->e[p + 1];
#endif
            if (S->ra) c += (S->ra[R - S->R] - 1.0) * (da + db);
            da = db;
        }
        if (c < c2) {
            if (c >= c1) { c2 = c; p2 = p; }
            else {
                c2 = c1; p2 = p1;
                if (c >= c0) { c1 = c; p1 = p; }
                else { c1 = c0; p1 = p0; c0 = c; p0 = p; }
            }
        }
    }
    I->p[0] = p0; I->p[1] = p1; I->p[2] = p2; I->c[0] = c0; I->c[1] = c1; I->c[2] = c2;
}
// Avoid points touching index j, then consider the in-place cost already priced for the bound.
static inline double ls_best_ins(const Ins3 *I, int j, double inplace, int *pos) {
    double best = INFINITY;
    for (int q = 0; q < 3; q++) if (I->p[q] != -2 && I->p[q] != j && I->p[q] != j - 1 && I->c[q] < best) { best = I->c[q]; *pos = I->p[q]; }
    if (inplace < best) { best = inplace; *pos = j - 1; }   // after Pv, which is index j - 1 once v is gone
    return best;
}

// ls_ins3 through the cache, when there is one: the points stand while the route has not changed
static inline void ls_ins3c(LS *S, int u, int r, Ins3 *I) {
    if (!S->ick) { ls_ins3(S, u, &S->R[r], I); return; }
    const long q = (long)u * S->m + r;
    if (S->ick[q] < S->R[r].stamp) { ls_ins3(S, u, &S->R[r], &S->ins[q]); S->ick[q] = S->clock; }
    *I = S->ins[q];
}

static inline double ls_bridge(const LS *S, int a, int b) { return S->ori ? arc_e(S, a, b) : ls_d(S, a, b); }
static inline double ls_via(const LS *S, int a, int u, int b, int oriented) {
    int o;
    return oriented ? arc_ins(S, a, u, b, &o) : ls_d(S, a, u) + ls_d(S, u, b);
}

// Specialise the same scan for a homogeneous fleet with oriented customers.
static inline __attribute__((always_inline)) int ls_swapstar_pair_(LS *S, int r1, int r2, Ins3 *I1, Ins3 *I2, int arcs) {
    Route *A = &S->R[r1], *B = &S->R[r2];
    *S->ntr += (uint64_t)(A->len + B->len);
    if (A->len == 0 || B->len == 0) return 0;
    const int va = S->vof ? S->vof[r1] : 0, vb = S->vof ? S->vof[r2] : 0;   // vehicles: as in ls_try_ (VTB: past best, not read)
    const double VA = S->vof ? S->vd[va] : 0.0, VB = S->vof ? S->vd[vb] : 0.0, oA = S->vof ? ls_ot(S, VA) : 0.0, oB = S->vof ? ls_ot(S, VB) : 0.0;
    const double lo = va == vb ? -oA : -(oA + oB);
#define VT2(da, db) (va == vb ? ls_ot(S, VA + (da) + (db)) - oA : ls_ot(S, VA + (da)) - oA + ls_ot(S, VB + (db)) - oB)
#define VTB(g, da, db) ((g) + lo >= best ? (g) + lo : (g) + VT2(da, db))
    for (int i = 0; i < A->len; i++) ls_ins3c(S, A->seq[i], r2, &I1[i]);
    for (int j = 0; j < B->len; j++) ls_ins3c(S, B->seq[j], r1, &I2[j]);
    double best = -S->eps, *remB = S->sw, *pnB = S->sw + S->nc + 1;   // per customer of B: its removal's saving, its neighbours' distance
    int bi = -1, bj = -1, bpu = 0, bpv = 0;
    const double aA = S->ra ? S->ra[r1] : 1.0, aB = S->ra ? S->ra[r2] : 1.0;   // rates: pn and the in-place costs scaled
#ifdef ROUTE_CC   // removal savings from the segments
#define CC_REM(R, i) ((R)->warp - sg_cat(S, (R)->fw[i], (R)->bw[(i) + 1]).warp)
#define CC_SWAP(R, i, c) (sg_cat(S, sg_add(S, (R)->fw[i], c), (R)->bw[(i) + 1]).warp - (R)->warp)
    for (int j = 0; j < B->len; j++) pnB[j] = remB[j] = CC_REM(B, j);
#else
    for (int j = 0; j < B->len; j++) { pnB[j] = ls_bridge(S, ls_city(B, j - 1), ls_city(B, j + 1)); if (S->ra) pnB[j] *= aB; remB[j] = B->e[j] + B->e[j + 1] - pnB[j]; }
#endif
    for (int i = 0; i < A->len; i++) {
        int u = A->seq[i], Pu = ls_city(A, i - 1), Nu = ls_city(A, i + 1);
#ifdef ROUTE_CC
        const double rem_u = CC_REM(A, i), pnA = rem_u;
#else
        const double pnA = S->ra ? aA * ls_d(S, Pu, Nu) : ls_bridge(S, Pu, Nu), rem_u = A->e[i] + A->e[i + 1] - pnA;
#endif
        for (int j = 0; j < B->len; j++) {
            int v = B->seq[j], Pv = ls_city(B, j - 1), Nv = ls_city(B, j + 1);
            double rem_v = remB[j];
            int d = S->dem[u] - S->dem[v];
            double pen = arcs ? ls_pen(S, A->load - d) + ls_pen(S, B->load + d) - ls_pen(S, A->load) - ls_pen(S, B->load)
                              : ls_penr(S, r1, A->load - d) + ls_penr(S, r2, B->load + d) - ls_penr(S, r1, A->load) - ls_penr(S, r2, B->load) + ls_ddep(S, r1, r2, d);
            // the cheapest conceivable: the best insertion with the other still present, or in the other's place, which can be cheaper
#ifdef ROUTE_CC
            double inpl_u = CC_SWAP(B, j, u) + rem_v, inpl_v = CC_SWAP(A, i, v) + rem_u;
            (void)Pv; (void)Nv; (void)Pu; (void)Nu;
#else
            double inpl_u = ls_via(S, Pv, u, Nv, arcs || S->ori) - pnB[j], inpl_v = ls_via(S, Pu, v, Nu, arcs || S->ori) - pnA;
#endif
            if (!arcs && S->ra) { inpl_u += (aB - 1.0) * (ls_d(S, Pv, u) + ls_d(S, u, Nv)); inpl_v += (aA - 1.0) * (ls_d(S, Pu, v) + ls_d(S, v, Nu)); }
            const double lu = inpl_u < I1[i].c[0] ? inpl_u : I1[i].c[0], lv = inpl_v < I2[j].c[0] ? inpl_v : I2[j].c[0];
            double bound = -rem_u - rem_v + pen + lu + lv;
            const double sw = !arcs && S->vof ? S->vs[v] - S->vs[u] : 0.0;   // vehicles: the service A gains
            if (!arcs && S->vof) bound = VTB(bound, lv - rem_u + sw, lu - rem_v - sw);
            if (bound >= best) continue;
            int pu, pv;
            const double iu = ls_best_ins(&I1[i], j, inpl_u, &pu), iv = ls_best_ins(&I2[j], i, inpl_v, &pv);
            double g = -rem_u - rem_v + pen + iu + iv;
            if (!arcs && S->vof) g = VTB(g, iv - rem_u + sw, iu - rem_v - sw);
            if (g < best) { best = g; bi = i; bj = j; bpu = pu; bpv = pv; }
        }
    }
    // the one-sided relocations at the best insertion point, which Vidal's SWAP* includes: the point need not touch a
    // candidate of the customer, so the move reaches what the relocate over the candidates does not
    int reloc = 0;   // 1: u from A into B after bpu; 2: v from B into A after bpv
    for (int i = 0; i < A->len; i++) {
        int u = A->seq[i], Pu = ls_city(A, i - 1), Nu = ls_city(A, i + 1);
#ifdef ROUTE_CC
        double g = -CC_REM(A, i) + I1[i].c[0]
#else
        double g = ls_bridge(S, Pu, Nu) - A->e[i] - A->e[i + 1] + I1[i].c[0]
#endif
                   + ls_penr(S, r1, A->load - S->dem[u]) + ls_penr(S, r2, B->load + S->dem[u]) - ls_penr(S, r1, A->load) - ls_penr(S, r2, B->load) + ls_ddep(S, r1, r2, S->dem[u]);
        if (S->rf) g += ls_fx(S, r1, A->len, A->len - 1);
        if (S->ra) g += (aA - 1.0) * ls_d(S, Pu, Nu);
        if (S->vof) g = VTB(g, ls_d(S, Pu, Nu) - A->e[i] - A->e[i + 1] - S->vs[u], I1[i].c[0] + S->vs[u]);
        if (g < best) { best = g; bi = i; bj = -1; bpu = I1[i].p[0]; reloc = 1; }
    }
    for (int j = 0; j < B->len; j++) {
        int v = B->seq[j];
#ifdef ROUTE_CC
        double g = -remB[j] + I2[j].c[0]
#else
        double g = pnB[j] - B->e[j] - B->e[j + 1] + I2[j].c[0]
#endif
                   + ls_penr(S, r2, B->load - S->dem[v]) + ls_penr(S, r1, A->load + S->dem[v]) - ls_penr(S, r1, A->load) - ls_penr(S, r2, B->load) + ls_ddep(S, r2, r1, S->dem[v]);
        if (S->rf) g += ls_fx(S, r2, B->len, B->len - 1);
        if (S->vof) g = VTB(g, I2[j].c[0] + S->vs[v], pnB[j] - B->e[j] - B->e[j + 1] - S->vs[v]);
        if (g < best) { best = g; bj = j; bi = -1; bpv = I2[j].p[0]; reloc = 2; }
    }
    if (bi < 0 && bj < 0) return 0;
#ifdef ROUTE_CC
#undef CC_REM
#undef CC_SWAP
    // Insertion prices already estimate the arrival change. Keep only the load
    // penalty before pricing arrivals with both removals and insertions in place.
    const int transfer = (bi < 0 ? 0 : S->dem[A->seq[bi]]) - (bj < 0 ? 0 : S->dem[B->seq[bj]]);
    best = ls_dpen2(S, A->load, B->load, transfer);
#endif
    if (S->tw) {   // the best move by length and load, priced again with the routes' time warp (PyVRP's order); kept only if it still gains
        const double w0 = A->warp + B->warp;
        if (best - S->mu * w0 >= -S->eps) return 0;
        double w;
        if (reloc == 1) w = sg_movein(S, A, bi, 0, 0) + sg_movein(S, B, -1, bpu, A->seq[bi]);
        else if (reloc == 2) w = sg_movein(S, B, bj, 0, 0) + sg_movein(S, A, -1, bpv, B->seq[bj]);
        else w = sg_movein(S, A, bi, bpv, B->seq[bj]) + sg_movein(S, B, bj, bpu, A->seq[bi]);
        if (best + S->mu * (w - w0) >= -S->eps) return 0;
        best += S->mu * (w - w0);
    }
    // Read the new neighbours only after removing both displaced customers.
    int u = bi >= 0 ? A->seq[bi] : 0, v = bj >= 0 ? B->seq[bj] : 0;
    if (bi >= 0) { ls_remove(A, bi, 1); if (bpv >= bi) bpv--; }
    if (bj >= 0) { ls_remove(B, bj, 1); if (bpu >= bj) bpu--; }
    if (S->ori) {
        if (bi >= 0) arc_ins(S, ls_city(B, bpu), u, ls_city(B, bpu + 1), &S->ori[u]);
        if (bj >= 0) arc_ins(S, ls_city(A, bpv), v, ls_city(A, bpv + 1), &S->ori[v]);
    }
    if (bj >= 0) ls_insert(A, bpv + 1, &v, 1);
    if (bi >= 0) ls_insert(B, bpu + 1, &u, 1);
    ls_update(S, r1); ls_update(S, r2); S->moves++;
    return 1;
}
#undef VT2
#undef VTB

static int ls_swapstar_pair(LS *S, int r1, int r2, Ins3 *I1, Ins3 *I2) {
    if (S->ori && !S->rq && !S->dl && !S->ra && !S->vof) return ls_swapstar_pair_(S, r1, r2, I1, I2, 1);
    return ls_swapstar_pair_(S, r1, r2, I1, I2, 0);
}
// Count each customer against a place as one test. SWAP* counts both routes' customers.
static int ls_try(LS *S, int u, int rv, int j) { (*S->ntr)++; return S->ori ? arc_try_(S, u, rv, j) : ls_try_(S, u, rv, j); }

// Vehicle types: two routes' customers exchanged whole (their ends the same depot), priced by their loads, fixed costs
// and rates alone; the best such exchange per route applied. Returns 1 when one was.
static int ls_retype(LS *S) {
    int any = 0;
    for (int r1 = 0; r1 < S->m; r1++) {
        Route *A = &S->R[r1];
        if (!A->len) continue;
        double best = -S->eps; int b = -1;
        for (int r2 = 0; r2 < S->m; r2++) {
            const Route *B = &S->R[r2];
            if (r2 == r1 || (S->rq[r2] == S->rq[r1] && S->rf[r2] == S->rf[r1] && (!S->ra || S->ra[r2] == S->ra[r1])) || !ls_samedep(S, A, B)) continue;
            const double g = ls_penr(S, r1, B->load) + ls_penr(S, r2, A->load) - ls_penr(S, r1, A->load) - ls_penr(S, r2, B->load)
                             + ls_fx(S, r1, A->len, B->len) + ls_fx(S, r2, B->len, A->len)
                             + (S->ra ? (S->ra[r2] - S->ra[r1]) * A->dist / S->ra[r1] + (S->ra[r1] - S->ra[r2]) * B->dist / S->ra[r2] : 0.0);
            if (g < best) { best = g; b = r2; }
        }
        if (b < 0) continue;
        ls_exchange(S, r1, 0, b, 0); S->moves++; any = 1;
    }
    return any;
}

// Vehicles: a trip moved whole to another vehicle (into its first empty slot) or exchanged with one of another vehicle's,
// priced by the vehicles' overtime alone (the lengths stand); the best such move per trip applied. Returns 1 when one was.
static int ls_retrip(LS *S) {
    int any = 0;
    for (int r1 = 0; r1 < S->m; r1++) {
        Route *A = &S->R[r1];
        if (!A->len) continue;
        double best = -S->eps; int b = -1;
        for (int v = 0; v < S->nv; v++) {
            if (v == S->vof[r1]) continue;
            for (int r2 = S->vbeg[v], empty = 0; r2 < S->vbeg[v + 1]; r2++) {
                const Route *B = &S->R[r2];
                if (!B->len) { if (empty) continue; empty = 1; }
                const double g = ls_vt2(S, r1, r2, B->du - A->du, A->du - B->du);
                if (g < best) { best = g; b = r2; }
            }
        }
        if (b < 0) continue;
        S->vre = 1; ls_exchange(S, r1, 0, b, 0); S->vre = 0; S->moves++; any = 1;
    }
    return any;
}


// near: scratch of m routes. Each route r1 is paired with the routes r2 > r1 near it (a customer of r1 has a
// candidate in r2), in increasing order; the near routes are read again after a move. A pair is tried when either
// route changed since its stamp (a pair that is not near is never tried, so it keeps no stamp).
static int ls_swapstar(LS *S, PairSt *pair_tested, Ins3 *I1, Ins3 *I2, int *mark, int *near) {
    int any = 0, tag = 0;
    for (int r = 0; r < S->m; r++) mark[r] = 0;
    for (int r1 = 0; r1 < S->m; r1++) {
        if (!(r1 & 7) && cpu_expired()) break;
        if (S->R[r1].len == 0) continue;
        long marked = -1;   // the move count when r1's near routes were listed
        int nn = 0, at = 0, last = r1;   // last: the route last read
        for (;;) {
            if (marked != S->moves) {   // the routes after the last read that r1's candidates reach, ascending
                const int from = last + 1;
                const int scan = S->plain && S->m - from <= S->R[r1].len * (long)S->K;
                tag++; marked = S->moves; nn = 0; at = 0;
                for (int i = 0; i < S->R[r1].len; i++) {
                    const int *c = S->nn + (long)(S->R[r1].seq[i] - 1) * S->K;
                    for (int k = 0; k < S->K; k++) {
                        const int r = S->rof[c[k]];
                        if (scan) mark[r] = tag;
                        else if (r >= from && mark[r] != tag) { mark[r] = tag; near[nn++] = r; }
                    }
                }
                if (scan) {   // All customers are served. Read the marked routes in order without sorting.
                    for (int r = from; r < S->m; r++) if (mark[r] == tag) near[nn++] = r;
                } else qsort(near, nn, sizeof(int), ls_icmp);
            }
            if (at >= nn) break;
            const int r2 = near[at++];
            last = r2;
            if (S->R[r2].len == 0) continue;
            int *t = pst_at(pair_tested, (long)r1 * S->m + r2);
            if (ls_rst(S, r1) <= *t && ls_rst(S, r2) <= *t) continue;
            *t = S->clock;   // stamped before the test: an exchange applied bumps the routes' stamps past it, so the pair is tried again
            if (S->ang) {   // and their sectors must overlap
                const Route *A = &S->R[r1], *B = &S->R[r2];
                if (((B->sa - A->sa) & 0xFFFF) > A->sw && ((A->sa - B->sa) & 0xFFFF) > B->sw) continue;
            }
            if (ls_swapstar_pair(S, r1, r2, I1, I2)) any = 1;
        }
    }
    return any;
}

// marks c and its route neighbours for the descent (prom)
static void ls_promote(LS *S, int c) {
    const Route *R = &S->R[S->rof[c]];
    const int i = S->pof[c];
    S->prom[c] = 1;
    if (i > 0) S->prom[R->seq[i - 1]] = 1;
    if (i + 1 < R->len) S->prom[R->seq[i + 1]] = 1;
}

static int route_late(void);   // the route deadline (route_fold.c)

// The descent: the moves over the candidates until none improves, then SWAP* over the route pairs, again while SWAP*
// improves, or until the route deadline (route_late, read before each pass). Returns the moves applied.
static long ls_run_(LS *S, PairSt *pair_tested, int *mark, Ins3 *I1, Ins3 *I2);
static long ls_run(LS *S) {
    if (S->kpair) {   // a kept kernel: its scratch, the pair stamps cleared
        for (long i = 0; i < S->kpair->cap; i++) S->kpair->key[i] = -1;
        S->kpair->n = 0;
        return ls_run_(S, S->kpair, S->kmark, S->kI1, S->kI2);
    }
    PairSt *pair_tested = pst_new();
    int *mark = malloc(sizeof(int) * 2 * S->m);
    Ins3 *I1 = malloc(sizeof(Ins3) * (S->nc + 1)), *I2 = malloc(sizeof(Ins3) * (S->nc + 1));
    const long mv = ls_run_(S, pair_tested, mark, I1, I2);
    pst_free(pair_tested); free(mark); free(I1); free(I2);
    return mv;
}
// the descent with its pair stamps and scratch (mark: 2 m) given (kept across calls by the iterated local search)
static long ls_run_(LS *S, PairSt *pair_tested, int *mark, Ins3 *I1, Ins3 *I2) {
    const int nc = S->nc, K = S->K;
    long moves0 = S->moves;
    S->pass = 0;
    for (;;) {
        int improved = 1;
        while (improved) {
            if (route_late()) return S->moves - moves0;
            improved = 0;
            for (int u = 1; u <= nc; u++) {
                if (!(u & 31) && cpu_expired()) return S->moves - moves0;
                if (S->pz && S->rof[u] < 0) continue;   // unvisited
                if (S->prom && !S->prom[u]) continue;
                int moved = 0, last = S->tested[u], ran;
                for (int k = 0; k < K && !moved; k++) {
                    int v = S->nn[(u - 1) * K + k], rv = S->rof[v];
                    if (rv < 0) continue;   // unvisited (prizes)
                    const int ru = S->rof[u], su = ls_rst(S, ru), sv = ls_rst(S, rv), since = su > sv ? su : sv;
                    if (since <= last) continue;
                    const int a = (u - 1) * K + k, b = S->back[a];   // u at v; v at u, the same test as v's own at slot b
                    if ((ran = S->seen[a] < since)) { S->seen[a] = S->clock; if (ls_try(S, u, rv, S->pof[v])) moved = 1; }
                    if (!moved && (b < 0 || S->seen[b] < since)) {   // (just after u's failed test at v: its moves not made again)
                        if (b >= 0) S->seen[b] = S->clock;
                        S->dup = ran; if (ls_try(S, v, ru, S->pof[u])) moved = 1;
                        S->dup = 0;
                    }
                    if (moved && S->prom) { ls_promote(S, u); ls_promote(S, v); }
                    if (!moved && rv != ru) {   // u at the start of v's route, unless tested there since both routes changed
                        const int *dr = S->drt + (u - 1) * K, *dc = S->dck + (u - 1) * K;
                        int done = 0;
                        for (int q = 0; q < K; q++) done |= (dr[q] == rv) & (dc[q] >= since);   // (no early exit: vectorised)
                        if (!done) { S->drt[a] = rv; S->dck[a] = S->clock; if (ls_try(S, u, rv, -1)) moved = 1; }
                    }
                }
                if (!moved) {   // u, or u and x, to the start of its own route
                    const int ru = S->rof[u];
                    if (!(S->ort[u] == ru && S->ock[u] >= ls_rst(S, ru))) { S->ort[u] = ru; S->ock[u] = S->clock; moved = ls_try(S, u, ru, -1); }
                }
                if (!moved && S->pass) {   // one empty route, as the depot candidate (any empty route tests the same)
                    const int ru = S->rof[u];
                    if (!(S->ort[u] == ru && S->eck[u] >= ls_rst(S, ru) && S->eck[u] >= S->vlast))
                        for (int r = 0, t = ++S->etk; r < S->m; r++) if (S->R[r].len == 0) {   // with depots (vehicles): the first empty route of each class
                            if (S->ecl) { if (S->emk[S->ecl[r]] == t) continue; S->emk[S->ecl[r]] = t; }
                            S->eck[u] = S->clock;
                            if (ls_try(S, u, r, -1)) { moved = 1; break; }
                            if (!S->ecl) break;
                        }
                }
                if (moved) improved = 1;
                else { S->tested[u] = S->clock; if (S->prom) S->prom[u] = 0; }
            }
            if (!S->pass) improved = 1;
            S->pass = 1;
        }
        if (!ls_swapstar(S, pair_tested, I1, I2, mark, mark + S->m) && !(S->rq && ls_retype(S)) && !(S->vof && !S->md && ls_retrip(S))) break;
    }
    return S->moves - moves0;
}

// The kernel's state for nc customers and m routes, all routes empty (ls_close frees it); the arguments as pfa_route_ls's.
static void ls_open(LS *S, int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, double lambda,
                    int K, const int *nn, const double *dist, const short *d16, const double *tw, double mu, const double *arcs, int md) {
    *S = (LS){nc, m, K, Q, round_mode, lambda};
    S->md = md;
    if (md) dist = NULL, d16 = NULL;
    S->dd = S->dk = NULL; S->dl = NULL;
    if (vt_nv && !md && !tw) {   // vehicles
        S->nv = vt_nv; S->vbeg = vt_beg; S->vof = vt_of; S->vT = vt_T; S->vs = vt_s;
    }
    // A common duration limit is overtime on one trip per vehicle. Use the duration sums so SWAP* prices
    // service and overtime on every exchange, including those that repair a route at a distance cost.
    if (md && tw && !hf_cq && tw[1] >= 0.0) {
        int uniform = 1;
        for (int i = 0; i <= nc + m; i++) {
            const double *w = tw + 3L * i;
            if (w[0] != 0 || w[1] != tw[1] || w[2] < 0 || ((i == 0 || i > nc) && w[2] != 0)) { uniform = 0; break; }
        }
        if (uniform) {
            int *slot = malloc(sizeof(int) * (m + 1));
            double *service = malloc(sizeof(double) * (nc + 1));
            for (int r = 0; r <= m; r++) slot[r] = r;
            for (int i = 0; i <= nc; i++) service[i] = tw[3L * i + 2];
            S->nv = m; S->vbeg = S->vof = slot; S->vT = tw[1]; S->vs = service;
            tw = NULL;
        }
    }
    if (S->vof) { S->vd = calloc(S->nv, sizeof(double)); S->vst = calloc(S->nv, sizeof(int)); }
    if (md && hf_cq) { S->rq = hf_cq; S->rf = hf_cf; S->ra = hf_ca; if (dc_dep) { S->dd = dc_dep; S->dk = dc_cap; S->dl = calloc(dc_nd, sizeof(int)); S->nd = dc_nd; } }
    S->Dm = dist; S->D16 = d16; S->tw = tw; S->mu = mu;
#ifdef ROUTE_CC
    S->mu = 1.0;   // the cumulative cost, read as time warp, at its own price
#endif
    S->eps = tw ? fmax(1e-9, 1e-11 * mu * fabs(tw[1])) : S->vof ? fmax(1e-9, 1e-11 * mu * S->vT) : 1e-9;   // (vehicles: sums of durations)
    S->DA = arcs; S->ori = arcs ? calloc(nc + 1, sizeof(int)) : NULL;
    const int ncity = md ? nc + 1 + m : nc + 1;   // with depots the copies are cities nc + 1 ..
    double *xs = malloc(sizeof(double) * ncity), *ys = malloc(sizeof(double) * ncity);
    int *dem = malloc(sizeof(int) * ncity), *cnn = malloc(sizeof(int) * nc * K);
    xs[0] = x[nc]; ys[0] = y[nc]; dem[0] = 0;
    for (int c = 0; c < nc; c++) { xs[c + 1] = x[c]; ys[c + 1] = y[c]; dem[c + 1] = demand[c]; }
    for (int r = 0; md && r < m; r++) { xs[nc + 1 + r] = x[nc + r]; ys[nc + 1 + r] = y[nc + r]; dem[nc + 1 + r] = 0; }
    for (int i = 0; i < nc * K; i++) cnn[i] = nn[i] + 1;
    S->x = xs; S->y = ys; S->dem = dem; S->nn = cnn;
    S->dn = nc + 1; S->Dmd = NULL; S->ntr = &route_tries;
    if (md && (long)ncity * ncity <= (1L << 22)) {   // depots: the distances over the customers and copies, each read once
        // from the coordinates (the same doubles as tour_dist's on every lookup)
        S->Dmd = malloc(sizeof(double) * ncity * ncity);
        for (int i = 0; i < ncity; i++) {
            // A search can open just before its deadline. Fall back to coordinates for an unfinished table.
            if (!(i & 31) && cpu_expired()) { free(S->Dmd); S->Dmd = NULL; break; }
            for (int j = 0; j < ncity; j++) S->Dmd[(long)i * ncity + j] = tour_dist(xs, ys, round_mode, i, j);
        }
        S->Dm = S->Dmd; S->dn = ncity;
    }
    S->ang = md || arcs ? NULL : malloc(sizeof(int) * (nc + 1));
    for (int c = 0; S->ang && c <= nc; c++) S->ang[c] = (int)lround(32768.0 / M_PI * atan2(ys[c] - ys[0], xs[c] - xs[0])) & 0xFFFF;
    S->R = calloc(m, sizeof(Route));   // each route's arrays its own, grown with it (ls_room)
    for (int r = 0; r < m; r++) {
        Route *R = &S->R[r];
        R->kdc = S->ra || S->vof; R->ktw = tw != NULL; R->cap = -1;
        ls_room(R, ROUTE_ROOM0);
        R->dep = md ? nc + 1 + r : 0;
    }
    S->sw = malloc(sizeof(double) * 2 * (nc + 1));
    S->rof = malloc(sizeof(int) * (nc + 1)); S->pof = malloc(sizeof(int) * (nc + 1));
    S->tested = calloc(nc + 1, sizeof(int)); S->clock = 0; S->moves = 0;
    S->seen = calloc((size_t)nc * K, sizeof(int)); S->back = malloc(sizeof(int) * nc * K);
    {   // back[(u, k)]: the slot of u in the list of v = nn[u][k], by v's list marked once
        int *at = malloc(sizeof(int) * (nc + 1)), *mark = malloc(sizeof(int) * (nc + 1)), *first = malloc(sizeof(int) * (nc + 2)), *by = malloc(sizeof(int) * nc * K);
        for (int c = 0; c <= nc + 1; c++) first[c] = 0;
        for (int i = 0; i < nc * K; i++) first[cnn[i] + 1]++;   // the slots that name each customer, grouped by it
        for (int c = 1; c <= nc + 1; c++) first[c] += first[c - 1];
        for (int i = 0; i < nc * K; i++) by[first[cnn[i]]++] = i;
        for (int c = nc + 1; c > 0; c--) first[c] = first[c - 1];
        first[0] = 0;
        for (int c = 0; c <= nc; c++) mark[c] = 0;
        for (int v = 1; v <= nc; v++) {
            for (int k = 0; k < K; k++) { mark[cnn[(v - 1) * K + k]] = v; at[cnn[(v - 1) * K + k]] = (v - 1) * K + k; }
            for (int q = first[v]; q < first[v + 1]; q++) { int i = by[q], u = i / K + 1; S->back[i] = mark[u] == v ? at[u] : -1; }
        }
        free(at); free(mark); free(first); free(by);
    }
    S->buf = malloc(sizeof(int) * 2 * (nc + 1));
    S->dck = calloc((size_t)nc * K, sizeof(int)); S->drt = malloc(sizeof(int) * nc * K);
    S->ock = calloc(nc + 1, sizeof(int)); S->ort = malloc(sizeof(int) * (nc + 1)); S->eck = calloc(nc + 1, sizeof(int));
    S->ecl = md || S->vof ? malloc(sizeof(int) * m) : NULL; S->emk = md || S->vof ? calloc(m, sizeof(int)) : NULL; S->etk = 0;
    for (int r = 0; S->vof && r < m; r++) S->ecl[r] = S->vbeg[S->vof[r]];   // a vehicle's empty slots test alike
    for (int r = 0; md && r < m; r++) {
        int q = 0;
        while (q < r && !((!S->rq || (S->rq[q] == S->rq[r] && S->rf[q] == S->rf[r] && (!S->ra || S->ra[q] == S->ra[r]))) && ls_samedep(S, &S->R[q], &S->R[r]))) q++;
        S->ecl[r] = q < r ? S->ecl[q] : r;
    }
    const long nim = (long)(nc + 1) * m;   // the insertion cache, up to 2^22 entries
    S->ick = nim <= (1L << 22) ? calloc(nim, sizeof(int)) : NULL;
    S->ins = S->ick ? malloc(sizeof(Ins3) * nim) : NULL;
}
static void ls_close(LS *S) {
    for (int r = 0; r < S->m; r++) { free(S->R[r].seq); free(S->R[r].cum); free(S->R[r].e); free(S->R[r].dc); free(S->R[r].fw); free(S->R[r].bw); }
    free(S->ori);
    free((void *)S->x); free((void *)S->y); free((void *)S->dem); free((void *)S->nn); free(S->R);
    free(S->sw); free(S->ang); free(S->rof); free(S->pof); free(S->tested); free(S->buf); free(S->seen); free(S->back);
    free(S->dck); free(S->drt); free(S->ock); free(S->ort); free(S->eck); free(S->ick); free(S->ins); free(S->dl); free(S->ecl); free(S->emk);
    free(S->vd); free(S->vst); free(S->Dmd);
    if (S->md && S->vof) { free((void *)S->vof); free((void *)S->vs); }
    pst_free(S->kpair); free(S->kmark); free(S->kI1); free(S->kI2);
}
// The kernel kept across descents (ls_solve's): ls_run's scratch held
static void ls_keep(LS *S) {
    S->kpair = pst_new(); S->kmark = malloc(sizeof(int) * 2 * S->m);
    S->kI1 = malloc(sizeof(Ins3) * (S->nc + 1)); S->kI2 = malloc(sizeof(Ins3) * (S->nc + 1));
}
// The state ls_open leaves (every route empty, no test made, the clock at zero), at penalties lambda and mu
static void ls_reset(LS *S, double lambda, double mu) {
    const int nc = S->nc, m = S->m, K = S->K;
    S->lambda = lambda; S->mu = mu;
#ifdef ROUTE_CC
    S->mu = 1.0;
#endif
    S->eps = S->tw ? fmax(1e-9, 1e-11 * mu * fabs(S->tw[1])) : S->vof ? fmax(1e-9, 1e-11 * mu * S->vT) : 1e-9;
    for (int r = 0; r < m; r++) { S->R[r].len = 0; S->R[r].load = 0; S->R[r].du = 0.0; S->R[r].warp = 0.0; }
    memset(S->tested, 0, sizeof(int) * (nc + 1)); S->clock = 0; S->moves = 0;
    memset(S->seen, 0, sizeof(int) * (size_t)nc * K); memset(S->dck, 0, sizeof(int) * (size_t)nc * K);
    memset(S->ock, 0, sizeof(int) * (nc + 1)); memset(S->eck, 0, sizeof(int) * (nc + 1));
    if (S->emk) memset(S->emk, 0, sizeof(int) * m);
    S->etk = 0;
    if (S->ick) memset(S->ick, 0, sizeof(int) * (size_t)(nc + 1) * m);
    if (S->dl) memset(S->dl, 0, sizeof(int) * S->nd);
    if (S->vof) { memset(S->vd, 0, sizeof(double) * S->nv); memset(S->vst, 0, sizeof(int) * S->nv); }
}
// vehicles: the overtime over all vehicles
static double ls_vex(const LS *S) {
    double X = 0.0;
    for (int v = 0; S->vof && v < S->nv; v++) X += S->vd[v] > S->vT ? S->vd[v] - S->vT : 0.0;
    return X;
}

#ifndef ROUTE_CYCLE
#define ROUTE_CYCLE
// Start at the first depot. A prize cycle adds one copy and a marker nc anywhere in the unvisited route.
typedef struct { const int *t; int nc, n, depot, pos, left, slot; } RouteCycle;
static RouteCycle route_cycle(const int *t, int nc, int m, int prize) {
    int pos = 0;
    while (t[pos] < nc + prize) pos++;
    return (RouteCycle){t, nc, nc + m + 2 * prize, nc + prize, pos, m + prize};
}
// Keep the preceding copy. Compact reads skip empty and marked routes and return zero once exhausted.
static int route_next(RouteCycle *z, int *seq, int base, int compact) {
    while (z->left) {
        int len = 0, marked = 0;
        z->left--;
        z->slot = z->t[z->pos] - z->depot;
        for (;;) {
            if (++z->pos == z->n) z->pos = 0;
            int c = z->t[z->pos];
            if (c >= z->depot) break;
            if (c == z->nc) marked = 1; else seq[len++] = c + base;
        }
        if (!compact || (len && !marked)) return len;
    }
    return 0;
}
// Only anonymous population blocks put their separator last.
static int *route_put(int *t, int dep, const int *seq, int len, int base, int trailing) {
    if (!trailing) *t++ = dep;
    for (int i = 0; i < len; i++) *t++ = seq[i] - base;
    if (trailing) *t++ = dep;
    return t;
}
#endif

// A prize rollback (since > 0) keeps empty slots and restores only routes changed since the save.
static void ls_load(LS *S, const int *t, int *aback, int since) {
    const int nc = S->nc, m = S->m, compact = S->pz && !since;
    RouteCycle z = route_cycle(t, nc, m, S->pz != NULL);
    if (compact) for (int c = 0; c <= nc; c++) S->rof[c] = -1;
    for (int r = 0; r < m; r++) {
        int len = route_next(&z, S->buf, 1, compact);
        Route *R = &S->R[S->md ? z.slot : r];
        if (since && R->stamp <= since) continue;
        ls_room(R, len); R->len = len;
        memcpy(R->seq, S->buf, sizeof(int) * len);
    }
    if (compact && route_next(&z, S->buf, 1, 1)) abort();   // more than m visited routes
    if (S->DA) for (int i = 0; i < m; i++) arc_orient(S->DA, nc, S->R[i].seq, S->R[i].len, S->ori, aback);
    for (int i = 0; i < m; i++) if (!since || S->R[i].stamp > since) ls_update(S, i);
    if (since) {   // The saved cycle ends with the unvisited customers.
        int len = route_next(&z, S->buf, 1, 0);
        for (int i = 0; i < len; i++) S->rof[S->buf[i]] = -1;
    }
}
static int *ls_pack(const LS *S, int *t) {
    int dep = S->nc + (S->pz != NULL);
    for (int r = 0; r < S->m; r++) t = route_put(t, dep + r, S->R[r].seq, S->R[r].len, 1, 0);
    return t;
}

// From the cycle with depot copies (customers 0 .. nc - 1, copies nc .. nc + m - 1) to routes, the descent, and back.
// x, y and demand are per city of the cycle (the copies at the depot). nn: nc x K candidate customers (0-based).
// tw: (nc + 1) x 3 time windows and service times, the depot first, or NULL; mu the penalty per unit of time warp, the
// routes' time warp out in *warp (0 without tw). arcs: customers with two orientations, the distances between them
// (route_arcs.c's DA; dist and d16 then unread), or NULL; each route's length is then its best orientations'.
// md: depots; each copy at its depot's coordinates (x, y), route r the one after copy nc + r and from its depot, the
// distances from the coordinates (dist and d16 unread), tw then with a row per copy after the customers' (nc + 1 + r).
// ls_solve: the same on an open kernel S, reset first (its penalties lambda and mu, not those of the open)
static double ls_solve(LS *S_, int *tour_io, double *length, double *excess, long *moves, const int *bn, double lambda,
                       double mu, double *warp, const double *arcs);
double pfa_route_ls(int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, double lambda,
                    int K, const int *nn, int *tour_io, double *length, double *excess, long *moves, const int *bn, const double *dist,
                    const short *d16, const double *tw, double mu, double *warp, const double *arcs, int md) {
    LS S;
    ls_open(&S, nc, m, x, y, round_mode, demand, Q, lambda, K, nn, dist, d16, tw, mu, arcs, md);
    const double c = ls_solve(&S, tour_io, length, excess, moves, bn, lambda, mu, warp, arcs);
    ls_close(&S);
    return c;
}
static double ls_solve(LS *S_, int *tour_io, double *length, double *excess, long *moves, const int *bn, double lambda,
                       double mu, double *warp, const double *arcs) {
    LS S = *S_;
    const int nc = S.nc, m = S.m, Q = S.Q;
    const double *tw = S.tw;
    ls_reset(&S, lambda, mu);
    int *aback = arcs ? malloc(sizeof(int) * 2 * (nc + 1)) : NULL;
    ls_load(&S, tour_io, aback, 0);
    S.clock = 1;
    for (int r = 0; r < m; r++) S.R[r].stamp = 1;
    for (int v = 0; S.vof && v < S.nv; v++) S.vst[v] = 1;
    S.vlast = S.vof ? 1 : 0;
    if (bn) {   // the restart's repair: a customer whose two route neighbours are the reference's starts as tested
        for (int r = 0; r < m; r++)
            for (int i = 0; i < S.R[r].len; i++) {
                int c = S.R[r].seq[i], a = ls_city(&S.R[r], i - 1) - 1, b = ls_city(&S.R[r], i + 1) - 1;   // -1 at the depot
                if (a >= nc) a = -1;
                if (b >= nc) b = -1;
                int ra = bn[2 * (c - 1)], rb = bn[2 * (c - 1) + 1];
                if ((a == ra && b == rb) || (a == rb && b == ra)) S.tested[c] = 1;
            }
    }
    ls_run(&S);
    if (arcs) for (int r = 0; r < m; r++) S.R[r].dist = arc_orient(arcs, nc, S.R[r].seq, S.R[r].len, NULL, aback);
    ls_pack(&S, tour_io);
    double L = 0.0, X = 0.0, Wp = 0.0;
    for (int r = 0; r < m; r++) {
        if (S.rq) { const int q = S.rq[r]; L += S.R[r].dist + (S.R[r].len ? S.rf[r] : 0.0); X += S.R[r].load > q ? S.R[r].load - q : 0; Wp += S.R[r].warp; continue; }
        L += S.R[r].dist; X += S.R[r].load > Q ? S.R[r].load - Q : 0; Wp += S.R[r].warp;
    }
    if (S.dl) for (int d = 0; d < dc_nd; d++) X += S.dl[d] > S.dk[d] ? S.dl[d] - S.dk[d] : 0;   // the depots' excess
    if (S.vof) Wp += ls_vex(&S);   // the vehicles' overtime, as time warp
#ifdef ROUTE_CC
    L += Wp; Wp = 0.0; mu = 1.0;   // the cumulative cost is the length
#endif
    *length = L; *excess = X; *moves = S.moves;
    // Only window segments need a rounding allowance. Positive vehicle overtime excludes the schedule.
    if (warp) *warp = !S.vof && Wp < 1e-9 ? 0.0 : Wp;
    free(aback);
    *S_ = S;
    return tw || S.vof ? L + lambda * X + mu * Wp : L + lambda * X;
}

// Split (Prins): the customer order (nc cities) cut into routes at the least penalised cost, the fleet free but for
// m copies; a route may carry up to 2Q (penalised). Writes the cycle with the copies: a copy before each route, the
// unused copies adjacent at the end. Returns the number of routes, or -1 without writing if no finite split exists.
// tw (as pfa_route_ls's, the depot first), or NULL: a route's time warp is penalised at mu per unit. arcs (as
// pfa_route_ls's) or NULL: a route's length is its best orientations', carried along the route in two sums.
// Extend both prefix prices for Split, pricing the return separately so we can continue.
static inline double arc_reach(const double *DA, int nc, const int *order, int i, int j, double *fa) {
    const int a = j == i + 1 ? 0 : 2 * (order[j - 2] + 1), b = 2 * (order[j - 1] + 1);
    double g[2], total;
    choice_layer(DA, 2L * (nc + 1), a, a ? 2 : 1, b, 2, fa, g, NULL);
    choice_layer(DA, 2L * (nc + 1), b, 2, 0, 1, g, &total, NULL);
    fa[0] = g[0]; fa[1] = g[1];
    return total;
}
#ifndef SPLIT_SLIDE_ONCE   // (one copy for every variant of the kernel)
#define SPLIT_SLIDE_ONCE
// Split's cost of the route order[i .. j - 1] after in[i], with the distances along the order (dq[k] the depot to
// order[k], C[k] the length of order[0 .. k], dh[k] order[k] to the depot) and the loads' prefix sums L, in the
// operations and order of the scan that sums the route from i: the same double when every distance is a whole number
static inline double split_e(const double *in, const double *dq, const double *C, const double *dh, const long *L, int Q,
                             double lambda, int i, int j) {
    const long load = L[j] - L[i];
    return in[i] + (dq[i] + (C[j - 1] - C[i])) + dh[j - 1] + lambda * (double)(load > Q ? load - Q : 0);
}

// One layer of Split by sliding minima (Vidal's linear Split, an import; the excess penalty read as a second range of
// starts): for j = 1 .. nc, out[j] the least split_e(i, j) over the starts i < j with in[i] finite and a load of at
// most cap, the first such i in op[j] (out[j] infinite and op[j] unwritten where none). in == out (the free fleet):
// in[j] is final when read. The starts of a load within Q (range A) and above it (range B) each keep a deque of
// increasing start and nondecreasing key, ka = in + dq - C and kb = ka - lambda (L + Q); a start dominated by a later
// one is dropped. The keys are rounded, so the deques' fronts give the least cost exactly only where no other start
// comes within tau of them (tau far above the keys' and the costs' rounding): where one does (a near tie in a deque,
// across the two, or a start dropped within tau still in its range), j is priced by the scan over every start.
static void split_slide(int nc, const double *in, double *out, int *op, const long *L, const double *C,
                        const double *dq, const double *dh, int Q, long cap, double lambda, double tau, int *qa, int *qb,
                        double *ka, double *kb) {
    int ah = 0, at = 0, bh = 0, bt = 0, alo = 0, blo = 0, ua = -1, ub = -1;   // ua, ub: the last start dropped within tau
    for (int j = 1; j <= nc; j++) {
        const int i = j - 1;
        if (in[i] < INFINITY) {
            ka[i] = in[i] + (dq[i] - C[i]);
            kb[i] = ka[i] - lambda * (double)(L[i] + Q);
            for (; at > ah && ka[qa[at - 1]] > ka[i]; at--)
                if (ka[qa[at - 1]] <= ka[i] + tau && qa[at - 1] > ua) ua = qa[at - 1];
            qa[at++] = i;
        }
        for (; alo < j && L[j] - L[alo] > Q; alo++) {   // alo's load passes Q: into range B
            if (!(in[alo] < INFINITY)) continue;
            for (; bt > bh && kb[qb[bt - 1]] > kb[alo]; bt--)
                if (kb[qb[bt - 1]] <= kb[alo] + tau && qb[bt - 1] > ub) ub = qb[bt - 1];
            qb[bt++] = alo;
        }
        while (ah < at && qa[ah] < alo) ah++;
        while (L[j] - L[blo] > cap) blo++;
        while (bh < bt && qb[bh] < blo) bh++;
        int w = -1, sure = ua < alo && ub < blo;
        if (sure && at - ah > 1 && ka[qa[ah + 1]] <= ka[qa[ah]] + tau) sure = 0;
        if (sure && bt - bh > 1 && kb[qb[bh + 1]] <= kb[qb[bh]] + tau) sure = 0;
        if (sure && ah < at && bh < bt) {
            const double ma = ka[qa[ah]], mb = kb[qb[bh]] + lambda * (double)L[j];
            if (fabs(ma - mb) <= tau) sure = 0;
            else w = ma < mb ? qa[ah] : qb[bh];
        } else if (sure) w = ah < at ? qa[ah] : bh < bt ? qb[bh] : -1;
        out[j] = INFINITY;
        if (sure) {
            if (w >= 0) { out[j] = split_e(in, dq, C, dh, L, Q, lambda, w, j); op[j] = w; }
            continue;
        }
        for (int s = blo; s < j; s++) {
            if (!(in[s] < INFINITY)) continue;
            const double cost = split_e(in, dq, C, dh, L, Q, lambda, s, j);
            if (cost < out[j]) { out[j] = cost; op[j] = s; }
        }
    }
}
#endif

#ifdef ROUTE_CC
#define CC_L(x) 0.0   // (the cost is the segments')
#else
#define CC_L(x) (x)
#endif
int pfa_route_split(int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, double lambda,
                    const int *order, int *tour_out, const double *tw, double mu, const double *arcs) {
    Tour T = {nc + m, 0, round_mode, x, y};   // for tour_d only
    const int depot = nc;
    double *best = malloc(sizeof(double) * (nc + 1));
    int *prev = malloc(sizeof(int) * (nc + 1)), *cnt = malloc(sizeof(int) * (nc + 1));
    // the distances along the order, each read once: dq[k] the depot to order[k], dn[k] order[k - 1] to order[k], dh[k]
    // order[k] to the depot; C[k] = dn[1] + .. + dn[k]; L[k] the load of order[0 .. k - 1]
    double *dq = malloc(sizeof(double) * 4 * (nc + 1)), *dn = dq + nc + 1, *dh = dn + nc + 1, *C = dh + nc + 1;
    long *L = malloc(sizeof(long) * (nc + 1));
    // linear: no windows, no orientations, the length's own cost (not the cumulative), loads of at least zero and
    // whole distances whose sums are exact
    int lin = !tw && !arcs && Q > 0 && lambda >= 0.0 && lambda < INFINITY;
#ifdef ROUTE_CC
    lin = 0;
#endif
    double tot = 0.0, dmax = 0.0, sb = 0.0;   // sb: the cost of one route per customer, at least every best[j]
    L[0] = 0; C[0] = 0.0;
    for (int k = 0; k < nc; k++) {
        const int c = order[k];
        if (!arcs) {
            dq[k] = tour_d(&T, depot, c); dh[k] = tour_d(&T, c, depot); dn[k] = k ? tour_d(&T, order[k - 1], c) : 0.0;
            C[k] = k ? C[k - 1] + dn[k] : 0.0;
            if (lin) {
                lin = demand[c] >= 0 && dq[k] >= 0 && dh[k] >= 0 && dn[k] >= 0 && dq[k] == floor(dq[k])
                      && dh[k] == floor(dh[k]) && dn[k] == floor(dn[k]);
                tot += dq[k] + dh[k] + dn[k];
                dmax = fmax(dmax, fmax(dq[k], dh[k]));
                sb += dq[k] + dh[k] + lambda * (double)(demand[c] > Q ? demand[c] - Q : 0);
            }
        }
        L[k + 1] = L[k] + demand[c];
    }
    lin = lin && tot < 0x1p50;
    // a bound on a key's terms besides in[i]
    const double base = lin ? C[nc > 0 ? nc - 1 : 0] + 2.0 * dmax + lambda * ((double)L[nc] + 2.0 * Q) : 0.0;
    int *qa = lin ? malloc(sizeof(int) * 2 * (nc + 1)) : NULL, *qb = qa ? qa + nc + 1 : NULL;
    double *ka = lin ? malloc(sizeof(double) * 2 * (nc + 1)) : NULL, *kb = ka ? ka + nc + 1 : NULL;
    best[0] = 0.0; cnt[0] = 0;
    for (int i = 1; i <= nc; i++) best[i] = INFINITY;
    if (lin) {
        split_slide(nc, best, best, prev, L, C, dq, dh, Q, 2L * Q, lambda, (sb + base) * 0x1p-36, qa, qb, ka, kb);
        for (int j = 1; j <= nc; j++) if (best[j] < INFINITY) cnt[j] = cnt[prev[j]] + 1;
    } else
    for (int i = 0; i < nc; i++) {   // a route from order[i] .. order[j - 1]
        if (best[i] == INFINITY) continue;
        int load = 0;
        double len = 0.0;
        Seg A = tw ? sg_city(tw, 0, depot) : (Seg){0};
        double fa[2] = {0.0, 0.0};
        for (int j = i + 1; j <= nc; j++) {
            int c = order[j - 1];
            load += demand[c];
            if (load > 2L * Q) break;
            if (arcs) {   // the route's least length through c in each orientation, then home
                const double cost = best[i] + arc_reach(arcs, nc, order, i, j, fa) + lambda * (load > Q ? load - Q : 0);
                if (cost < best[j]) { best[j] = cost; prev[j] = i; cnt[j] = cnt[i] + 1; }
                continue;
            }
            const double dc = j == i + 1 ? dq[j - 1] : dn[j - 1];
            len += dc;
            double cost = best[i] + CC_L(len) + CC_L(dh[j - 1]) + lambda * (load > Q ? load - Q : 0);
            if (tw) { A = sg_join(A, sg_city(tw, c + 1, c), dc); cost += mu * sg_join(A, sg_city(tw, 0, depot), dh[j - 1]).warp; }
            if (cost < best[j]) { best[j] = cost; prev[j] = i; cnt[j] = cnt[i] + 1; }
        }
    }
    int R = isfinite(best[nc]) ? cnt[nc] : -1;
    if (R > m) {
        // Save costs every B routes. Keep predecessors for one block and replay earlier blocks only up
        // to the cut already found. O(nc sqrt(m)) space, at most two passes. Small tables fit in one block.
        const long N = nc + 1L;
        const int B = m * N <= 65536 ? m : (int)ceil(sqrt(m));
        double *saved = malloc(sizeof(double) * N * ((m - 1) / B + 1));
        double *b2 = malloc(sizeof(double) * N * (B + 1));
        int *p2 = malloc(sizeof(int) * N * B);
        if (!saved || !b2 || !p2) abort();
        saved[0] = 0.0;
        for (int i = 1; i <= nc; i++) saved[i] = INFINITY;
        long cap = 2L * Q;
        double opt = INFINITY;
        R = 0;
        int back = 0, end = nc;
        for (int k = 0; k >= 0; k += back ? -1 : 1) {
            const int a = k * B, last = back ? R : m;
            if (a >= last) continue;
            const int rows = last - a < B ? last - a : B;
            // Counts a .. a + rows. Each route consumes at least one customer. Store adjacent cells
            // along the inner loop: by position for sliding minima, by route count for the scan.
            const long di = lin ? 1 : rows + 1, dv = lin ? N : 1;
            const double *start = saved + k * N;
            if (lin) {
                memcpy(b2 + a, start + a, sizeof(double) * (end - a + 1));
                for (int v = 0; v < rows; v++) {
                    const double *in = b2 + v * N + a;
                    double inmax = 0.0;
                    for (int i = 0; i <= end - a; i++) if (in[i] < INFINITY) inmax = fmax(inmax, fabs(in[i]));
                    double *out = b2 + (v + 1) * N + a;
                    out[0] = INFINITY;
                    split_slide(end - a, in, out, p2 + v * N + a, L + a, C + a, dq + a, dh + a, Q, cap, lambda,
                                (inmax + base) * 0x1p-36, qa, qb, ka, kb);
                }
            } else {
                for (int i = a; i <= end; i++) {
                    b2[i * di] = start[i];
                    for (int v = 1; v <= rows; v++) b2[i * di + v] = INFINITY;
                }
            }
            // Price a segment only once per block. All offers to position i are final before it is read.
            for (int i = a; !lin && i < end; i++) {
                const int vt = i - a < rows ? i - a + 1 : rows;
                int lo = 0;
                while (lo < vt && b2[i * di + lo] == INFINITY) lo++;
                if (lo == vt) continue;
                double len = 0.0;
                Seg A = tw ? sg_city(tw, 0, depot) : (Seg){0};
                double fa[2] = {0.0, 0.0};
                for (int j = i + 1; j <= end; j++) {
                    int c = order[j - 1];
                    const long load = L[j] - L[i];
                    if (load > cap) break;
                    const double pen = lambda * (load > Q ? load - Q : 0);
                    double rc, rw = 0.0;
                    if (arcs) {
                        rc = arc_reach(arcs, nc, order, i, j, fa);
                    } else {
                        const double dc = j == i + 1 ? dq[j - 1] : dn[j - 1];
                        len += dc;
                        rc = CC_L(dh[j - 1]);
                        if (tw) { A = sg_join(A, sg_city(tw, c + 1, c), dc); rw = mu * sg_join(A, sg_city(tw, 0, depot), dh[j - 1]).warp; }
                    }
                    for (int v = lo; v < vt; v++) {
                        const long at = j * di + v + 1;
                        const double bi = b2[i * di + v];
                        double cost = arcs ? bi + rc + pen : bi + CC_L(len) + rc + pen;
                        if (tw && !arcs) cost += rw;
                        if (cost < b2[at]) { b2[at] = cost; p2[(long)j * rows + v] = i - a; }
                    }
                }
            }
            if (!back) {
                for (int v = 1; v <= rows; v++) {
                    const double cost = b2[nc * di + v * dv];
                    if (cost < opt) { opt = cost; R = a + v; }
                }
                if (a + rows < m) {
                    for (int i = a + rows; i <= nc; i++) saved[(k + 1) * N + i] = b2[i * di + rows * dv];
                    continue;
                }
                if (!R) {   // m routes at twice the capacity cannot hold the order
                    if (cap == LONG_MAX) { R = -1; break; }
                    cap = LONG_MAX; k = -1; continue;
                }
                back = 1;
            }
            for (int v = (R - a < rows ? R - a : rows) - 1; v >= 0; v--) {
                prev[end] = a + p2[lin ? v * N + end : (long)end * rows + v];
                end = prev[end];
            }
        }
        free(saved); free(b2); free(p2);
    }
    if (R < 0) goto done;   // no predecessor chain
    int *starts = malloc(sizeof(int) * (R + 1)), r = R;
    for (int j = nc; j > 0; j = prev[j]) starts[--r] = prev[j];
    starts[R] = nc;
    for (int q = 0; q < R; q++) tour_out = route_put(tour_out, depot + q, order + starts[q], starts[q + 1] - starts[q], 0, 0);
    for (int q = R; q < m; q++) *tour_out++ = depot + q;
    free(starts);
done:
    free(best); free(prev); free(cnt); free(dq); free(L); free(qa); free(ka);
    return R;
}
#undef CC_L

// Split with depots: the customer order cut into routes as pfa_route_split's, each route served from the depot that
// costs it least (its ends' distances to the depot, and with tw its time warp, the depots sharing row 0's window).
// cdep: per copy its depot (0 .. nd - 1), the copies at their depots' coordinates in x, y (cycle numbering).
// Small fleets track unused copies exactly. Larger products assign the cheapest available copy in route order.
// DM: the kernel's matrix over the cities shifted by one (city i at row i + 1, rows of w), or NULL (from x, y)
typedef struct {
    const double *x, *y, *DM, *tw; const int *rep;
    int w, round_mode, nc, nd; double lambda, mu;
    int last, load; double inner; Seg C;
} MdSplit;
#define MD_D(i, j) (S->DM ? S->DM[(long)((i) + 1) * S->w + (j) + 1] : tour_dist(S->x, S->y, S->round_mode, i, j))
static inline void mds_append(MdSplit *S, int c, int demand, int first) {
    double dc = first ? 0.0 : MD_D(S->last, c);
    S->inner = first ? 0.0 : S->inner + dc;
    S->load = first ? demand : S->load + demand;
    if (S->tw) S->C = first ? sg_city(S->tw, c + 1, c) : sg_join(S->C, sg_city(S->tw, c + 1, c), dc);
    S->last = c;
}
static inline double mds_price(const MdSplit *S, int first, int d) {
    int dn = S->rep[d], cp = dn - S->nc;
    double a = MD_D(dn, first), b = MD_D(S->last, dn), v = a + S->inner + b;
    if (S->tw) v += S->mu * sg_join(sg_join(sg_city(S->tw, 0, dn), S->C, a), sg_city(S->tw, 0, dn), b).warp;
    if (hf_cq) v = v * (hf_ca ? hf_ca[cp] : 1.0) + hf_cf[cp] + S->lambda * (S->load > hf_cq[cp] ? S->load - hf_cq[cp] : 0);
    return v;
}
static inline void mds_cost(void *ctx, int first, int pass, Choice *out) {
    const MdSplit *S = ctx;
    for (int d = 0; d < S->nd; d++) if (S->rep[d] >= 0)
        choice_offer(out, d, 0, mds_price(S, first, d), NULL);
}
#undef MD_D
int pfa_route_split_md(int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, double lambda,
                       const int *order, int *tour_out, const double *tw, double mu, const int *cdep, int nd, const double *DM, int w) {
    int *rep = malloc(sizeof(int) * nd), *left = calloc(nd, sizeof(int));
    for (int d = 0; d < nd; d++) rep[d] = -1;
    for (int r = 0; r < m; r++) { if (rep[cdep[r]] < 0) rep[cdep[r]] = nc + r; left[cdep[r]]++; }
    MdSplit S = {x, y, DM, tw, rep, w, round_mode, nc, nd, lambda, mu};
    // One mixed-radix digit per depot counts used copies. Bound the additional relaxations
    // per restart, including every possible segment, before forming the product.
    int labels = 1, limit = 4096 / nd / nc / (nc + 1);
    for (int d = 0; d < nd; d++) {
        if (left[d] >= limit / labels) { labels = 1; break; }
        labels *= left[d] + 1;
    }
    int cells = (nc + 1) * labels;
    double *best = malloc(sizeof(double) * cells);
    int *prev = malloc(sizeof(int) * cells), *via = labels > 1 ? malloc(sizeof(int) * cells) : NULL;
    if (!best || !prev || (labels > 1 && !via)) abort();
    best[0] = 0.0;
    for (int i = 1; i < cells; i++) best[i] = INFINITY;
    for (int i = 0; i < nc; i++) {
        if (!via && best[i] == INFINITY) continue;
        for (int j = i + 1; j <= nc; j++) {
            const int c = order[j - 1];
            mds_append(&S, c, demand[c], j == i + 1);
            if (!via && S.load > 2L * Q) break;
            if (via) {
                for (int d = 0, stride = 1; d < nd; stride *= left[d++] + 1) if (left[d]) {
                    double price = mds_price(&S, order[i], d);
                    if (!hf_cq && S.load > Q) price += lambda * (S.load - Q);
                    for (int s = 0; s < labels; s++) if (s / stride % (left[d] + 1) < left[d]) {
                        int a = i * labels + s, b = j * labels + s + stride;
                        if (best[a] + price < best[b]) {
                            best[b] = best[a] + price; prev[b] = a; via[b] = d;
                        }
                    }
                }
                continue;
            }
            double cost = best[i] + choice_complete(&S, order[i], 0, 1, mds_cost, NULL).cost;
            if (!hf_cq) cost += lambda * (S.load > Q ? S.load - Q : 0);
            if (cost < best[j]) { best[j] = cost; prev[j] = i; }
        }
    }
    // Backtrack into the unused suffix of prev, then allocate copies in route order.
    int R = 0, k = 0, from = 0;
    int last = nc * labels;
    for (int i = last + 1; i < cells; i++) if (best[i] < best[last]) last = i;
    if (!isfinite(best[last])) { free(rep); free(left); free(best); free(prev); free(via); return -1; }
    for (int j = last; j > 0;) { int i = prev[j]; prev[cells - 1 - R++] = j; j = i; }
    unsigned char *used = calloc(m, 1);
    for (int q = cells - R; q < cells; q++) {
        const int to = prev[q] / labels;
        int bd;
        if (via) bd = via[prev[q]];
        else {
            for (int i = from; i < to; i++) mds_append(&S, order[i], demand[order[i]], i == from);
            bd = choice_complete(&S, order[from], 0, 1, mds_cost, left).value;
        }
        if (bd >= 0) {
            int cp = 0; while (used[cp] || cdep[cp] != bd) cp++;
            used[cp] = 1; tour_out[k++] = nc + cp;
        }
        while (from < to) tour_out[k++] = order[from++];
    }
    for (int cp = 0; cp < m; cp++) if (!used[cp]) tour_out[k++] = nc + cp;
    free(rep); free(left); free(best); free(prev); free(used); free(via);
    return R;
}

// Only customers participate. Depot entries in the candidate lists are skipped.
void pfa_route_walk(int nc, const double *x, const double *y, int K, const int *nn, const int *bn, double share, uint64_t seed, int *order) {
    candidate_walk(nc, x, y, 0, K, nn, bn, share, 0, NULL, seed, order);
}

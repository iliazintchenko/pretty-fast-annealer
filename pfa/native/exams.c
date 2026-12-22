// Examination timetabling (ITC2007 track 1): every exam takes a period and a room; rooms are shared up to their
// capacity. The hard constraints (no student in two exams of a period, the exam within the period's duration, a room's
// capacity, a room-exclusive exam alone in its room, after, exclusion and coincidence between exams) hold in every
// state; an exam that cannot be placed stays unassigned at a large weight (the partial form) and insert-and-eject
// places it. Exams that must coincide move as one group. The soft penalty is two in a row and two in a day (per student
// of two exams on one day), the period spread (per student of two exams within it), mixed durations in a room and
// period, the front load (a large exam late) and the periods' and rooms' own penalties. Placing and lifting an exam
// update every count and the penalty (and each period's seats taken), so a move is applied, priced by the energy it
// leaves and undone when refused. The walk anneals over moving an exam's group to a drawn period (each exam into its
// room when it fits, else the room that costs least), moving an exam to a drawn other room of its period (exchanging
// rooms with an exam there when it is full), the exchange of two drawn exams' (period, room) with their groups, the
// exchange of all the exams of two drawn periods (priced before it is made) and the Kempe chain between two periods
// (the exams of both linked by shared students or an exclusion change periods; refused unpriced when a period would
// need more seats than its rooms hold); the swap, shake and room exchange are CETT's (Van Bulck, Goossens, Schaerf,
// J Sched 2025: imports). The walk, its cycles and the Kempe chain's swap are timetabling.c's; the fold starts a cycle
// from the walk's best with the other timetable's periods for a drawn half of the groups that differ. pfa_ex_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "timetabling.c"

#define EX_W 1000000L   // the weight of an unassigned exam

typedef struct {
    Tc c;                                // the walk (c.mix: the Kempe chain's share)
    int E, P, R, ND, G;
    const int *size, *dur, *dcl, *pdur, *ppen, *rcap, *rpen;
    const int *adj_off, *adj, *adjw, *hc_off, *hc_oth, *hc_typ, *g_of, *g_off, *g_mem;
    const unsigned char *excl, *large;
    int wfl, nlast, wnmd;
    int *pc;                             // P x P: the soft cost per shared student of two exams in the two periods
    int *ep, *er;                        // period and room of each exam, -1 unassigned
    int *load, *cnt, *dcnt, *exc;        // per room and period: seats taken, exams, exams of each duration, exclusive exams
    int *plist, *pn, *ppos;              // the exams of each period
    long *pl, seats;                     // per period: the seats its exams take; the rooms' seats
    long soft;
    long over; double wc;   // seats over capacity (zero: rooms are never overfilled), their weight
    long *wt;                            // per exam: its price in insert-and-eject (1 + the rounds it stayed unassigned)
    double swap, shake, rooms;           // the shares of the exchange of two exams, of two periods and of a room move
                                         // (an exchange of rooms where the room is full) in move's draws
    int cett;                            // any of them: the timed walk's moves, with the pre-checks below (else the
                                         // walk is the cycles' and lanes', move for move)
} EX;

static inline long ex_energy(const EX *S) { return S->soft + EX_W * S->c.nun; }
static double ex_search(void *h) { const EX *S = h; return S->soft + S->wc * S->over + (double)EX_W * S->c.nun; }

// the soft penalty exam e adds at (p, r) when placed now
static long ex_ins(EX *S, int e, int p, int r) {
    int pr = p * S->R + r;
    long d = S->ppen[p] + S->rpen[r];
    if (S->large[e] && p >= S->P - S->nlast) d += S->wfl;
    if (S->cnt[pr] > 0 && S->dcnt[(long)pr * S->ND + S->dcl[e]] == 0) d += S->wnmd;
    const int *row = S->pc + (long)p * S->P;
    for (int k = S->adj_off[e]; k < S->adj_off[e + 1]; k++) { int q = S->ep[S->adj[k]]; if (q >= 0) d += (long)S->adjw[k] * row[q]; }
    S->c.work += 2 + S->adj_off[e + 1] - S->adj_off[e];
    return d;
}

// e may take period p: its duration, no exam sharing a student there (but its own group's), the period constraints
static int ex_fits_p(EX *S, int e, int p) {
    if (S->dur[e] > S->pdur[p]) return 0;
    int g = S->g_of[e];
    for (int k = S->adj_off[e]; k < S->adj_off[e + 1]; k++) { int f = S->adj[k]; if (S->ep[f] == p && S->g_of[f] != g) return 0; }
    for (int k = S->hc_off[e]; k < S->hc_off[e + 1]; k++) {
        int q = S->ep[S->hc_oth[k]];
        if (q < 0) continue;
        int t = S->hc_typ[k];
        if ((t == 0 && p <= q) || (t == 1 && p >= q) || (t == 2 && p == q) || (t == 3 && p != q)) return 0;
    }
    S->c.work += 1 + S->adj_off[e + 1] - S->adj_off[e];
    return 1;
}

static inline int ex_fits_r(const EX *S, int e, int p, int r) {
    int pr = p * S->R + r;
    if (S->load[pr] + S->size[e] > S->rcap[r] || S->exc[pr]) return 0;
    return !(S->excl[e] && S->cnt[pr] > 0);
}

static void ex_put(void *h, int e, int p, int r) {
    EX *S = h;
    S->soft += ex_ins(S, e, p, r);
    int pr = p * S->R + r;
    S->ep[e] = p; S->er[e] = r;
    S->over -= S->load[pr] > S->rcap[r] ? S->load[pr] - S->rcap[r] : 0;
    S->load[pr] += S->size[e]; S->cnt[pr]++; S->dcnt[(long)pr * S->ND + S->dcl[e]]++; S->exc[pr] += S->excl[e];
    S->over += S->load[pr] > S->rcap[r] ? S->load[pr] - S->rcap[r] : 0;
    S->ppos[e] = S->pn[p]; S->plist[(long)p * S->E + S->pn[p]++] = e;
    S->pl[p] += S->size[e];
    tc_unlist(&S->c, e);
}

static void ex_lift(void *h, int e) {
    EX *S = h;
    int p = S->ep[e], r = S->er[e], pr = p * S->R + r;
    S->over -= S->load[pr] > S->rcap[r] ? S->load[pr] - S->rcap[r] : 0;
    S->load[pr] -= S->size[e]; S->cnt[pr]--; S->dcnt[(long)pr * S->ND + S->dcl[e]]--; S->exc[pr] -= S->excl[e];
    S->over += S->load[pr] > S->rcap[r] ? S->load[pr] - S->rcap[r] : 0;
    int i = S->ppos[e], m = S->plist[(long)p * S->E + --S->pn[p]];
    S->plist[(long)p * S->E + i] = m; S->ppos[m] = i;
    S->pl[p] -= S->size[e];
    S->ep[e] = -1; S->er[e] = -1;
    S->soft -= ex_ins(S, e, p, r);
    tc_list(&S->c, e);
}

static void ex_keep(void *h) {
    EX *S = h;
    if (!S->over) tc_record(&S->c, (Rank){S->c.nun != 0, ex_energy(S)});
}

// the room of period p that costs exam e least (its penalty, a new duration in the room), then the tightest fit
static int ex_room(EX *S, int e, int p) {
    int best = -1, r0 = rng_below(&S->c.rng, S->R);
    Rank cost = {1, 0}; long space = 0;
    for (int k = 0; k < S->R; k++) {
        int r = (int)((r0 + k) % S->R);
        int pr = p * S->R + r;
        if (!ex_fits_r(S, e, p, r)) continue;
        long d = S->rpen[r] + (S->cnt[pr] > 0 && S->dcnt[(long)pr * S->ND + S->dcl[e]] == 0 ? S->wnmd : 0);
        long slack = S->rcap[r] - S->load[pr] - S->size[e];
        Rank candidate = {0, d};
        if (inc_better(candidate, cost, slack < space)) { best = r; cost = candidate; space = slack; }
    }
    S->c.work += S->R;
    return best;
}

// the exams of e's group, all lifted (logged), then all placed in period p, each in its room when it fits, else the
// best room; 0 (state as after the lifts) when one does not fit
static int ex_group_to(EX *S, int e, int p) {
    int g = S->g_of[e];
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) { int x = S->g_mem[k]; if (S->ep[x] >= 0) tc_lift_log(&S->c, x); }
    int n0 = S->c.nlog;
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {
        int x = S->g_mem[k], r = -1;
        for (int i = 0; i < n0; i++) if (S->c.ol[i] == x) r = S->c.or_[i];
        if (!ex_fits_p(S, x, p)) return 0;
        if (r < 0 || !ex_fits_r(S, x, p, r)) r = ex_room(S, x, p);
        if (r < 0) return 0;
        tc_put_log(&S->c, x, p, r);
    }
    return 1;
}

// x0's group, lifted and logged (the log's first n0 entries hold their rooms), placed in period p: x0 into room r0,
// the others into their own rooms, each when it fits, else the room that costs least; 0 when one does not fit
static int ex_place(EX *S, int x0, int p, int r0, int n0) {
    int g = S->g_of[x0];
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {
        int x = S->g_mem[k], r = -1;
        if (x == x0) r = r0;
        else for (int i = 0; i < n0; i++) if (S->c.ol[i] == x) r = S->c.or_[i];
        if (!ex_fits_p(S, x, p)) return 0;
        if (r < 0 || !ex_fits_r(S, x, p, r)) r = ex_room(S, x, p);
        if (r < 0) return 0;
        tc_put_log(&S->c, x, p, r);
    }
    return 1;
}

// x's group may enter period p as far as its durations and shared students tell, the exams of group h set aside
static int ex_open(EX *S, int x, int p, int h) {
    int g = S->g_of[x];
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {
        int y = S->g_mem[k];
        if (S->dur[y] > S->pdur[p]) return 0;
        for (int j = S->adj_off[y]; j < S->adj_off[y + 1]; j++) {
            int f = S->adj[j];
            if (S->ep[f] == p && S->g_of[f] != g && S->g_of[f] != h) { S->c.work += 1 + j - S->adj_off[y]; return 0; }
        }
        S->c.work += 1 + S->adj_off[y + 1] - S->adj_off[y];
    }
    return 1;
}

// two drawn exams exchange their (period, room), each with its group (CETT's swap, Van Bulck et al.: an import)
static void ex_swap(EX *S) {
    int a = rng_below(&S->c.rng, S->E), b = rng_below(&S->c.rng, S->E);
    if (S->ep[a] < 0 || S->ep[b] < 0 || S->g_of[a] == S->g_of[b]) return;
    int pa = S->ep[a], ra = S->er[a], pb = S->ep[b], rb = S->er[b];
    if (pa == pb && ra == rb) return;
    if (pa != pb && (!ex_open(S, a, pb, S->g_of[b]) || !ex_open(S, b, pa, S->g_of[a]))) return;
    double e0 = ex_search(S);
    S->c.nlog = 0;
    for (int z = 0; z < 2; z++) {
        int g = S->g_of[z ? b : a];
        for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) if (S->ep[S->g_mem[k]] >= 0) tc_lift_log(&S->c, S->g_mem[k]);
    }
    int n0 = S->c.nlog;
    if (!ex_place(S, a, pb, rb, n0) || !ex_place(S, b, pa, ra, n0)) { tc_undo(&S->c); return; }
    tc_offer(&S->c, ex_search(S) - e0);
}

// the change in soft penalty when periods p1 and p2 exchange all their exams (rooms kept: the rooms' terms stay),
// HUGE_VAL when an exam's duration or a period constraint forbids it
static double ex_shake_delta(EX *S, int p1, int p2) {
    long d = 0;
    const int *r1 = S->pc + (long)p1 * S->P, *r2 = S->pc + (long)p2 * S->P;
    int late1 = p1 >= S->P - S->nlast, late2 = p2 >= S->P - S->nlast;
    for (int z = 0; z < 2; z++) {
        int p = z ? p2 : p1, o = z ? p1 : p2;
        const int *rp = z ? r2 : r1, *ro = z ? r1 : r2;
        for (int i = 0; i < S->pn[p]; i++) {
            int x = S->plist[(long)p * S->E + i];
            if (S->dur[x] > S->pdur[o]) return HUGE_VAL;
            d += S->ppen[o] - S->ppen[p];
            if (S->large[x]) d += (long)S->wfl * ((z ? late1 : late2) - (z ? late2 : late1));
            for (int k = S->adj_off[x]; k < S->adj_off[x + 1]; k++) {
                int q = S->ep[S->adj[k]];
                if (q >= 0 && q != p1 && q != p2) d += (long)S->adjw[k] * (ro[q] - rp[q]);
            }
            for (int k = S->hc_off[x]; k < S->hc_off[x + 1]; k++) {
                int q = S->ep[S->hc_oth[k]], t = S->hc_typ[k];
                if (q < 0) continue;
                q = q == p1 ? p2 : q == p2 ? p1 : q;
                if ((t == 0 && o <= q) || (t == 1 && o >= q) || (t == 2 && o == q) || (t == 3 && o != q)) return HUGE_VAL;
            }
            S->c.work += 1 + S->adj_off[x + 1] - S->adj_off[x] + S->hc_off[x + 1] - S->hc_off[x];
        }
    }
    return (double)d;
}

// two drawn periods exchange all their exams, each keeping its room (CETT's shake: an import), priced before it is made
static void ex_shake(EX *S) {
    if (S->P < 2) return;
    int p1 = rng_below(&S->c.rng, S->P), p2 = rng_below(&S->c.rng, S->P - 1);
    if (p2 >= p1) p2++;
    double d = ex_shake_delta(S, p1, p2);
    if (d == HUGE_VAL || !tc_accept(&S->c, d)) return;
    int *A = S->c.A, *B = S->c.B, na = S->pn[p1], nb = S->pn[p2];
    memcpy(A, S->plist + (long)p1 * S->E, sizeof(int) * na);
    memcpy(B, S->plist + (long)p2 * S->E, sizeof(int) * nb);
    int *ra = S->c.inA, *rb = S->c.inB;   // scratch: the rooms
    for (int i = 0; i < na; i++) { ra[i] = S->er[A[i]]; ex_lift(S, A[i]); }
    for (int i = 0; i < nb; i++) { rb[i] = S->er[B[i]]; ex_lift(S, B[i]); }
    for (int i = 0; i < nb; i++) ex_put(S, B[i], p1, rb[i]);
    for (int i = 0; i < na; i++) ex_put(S, A[i], p2, ra[i]);
    for (int i = 0; i < na + nb; i++) ra[i] = rb[i] = 0;
    S->c.accepted++; ex_keep(S);
}

// exam e (placed) to a drawn other room of its period; where its seats do not suffice, e exchanges rooms with a drawn
// exam of that room when both then fit (CETT's room swap: an import)
static void ex_room_move(EX *S, int e) {
    int p = S->ep[e], r0 = S->er[e], r = rng_below(&S->c.rng, S->R);
    if (r == r0) return;
    double e0 = ex_search(S);
    S->c.nlog = 0;
    tc_lift_log(&S->c, e);
    if (ex_fits_r(S, e, p, r)) tc_put_log(&S->c, e, p, r);
    else {
        if (!S->rooms) { tc_undo(&S->c); return; }
        int n = 0, *X = S->c.A;
        for (int i = 0; i < S->pn[p]; i++) { int y = S->plist[(long)p * S->E + i]; if (S->er[y] == r) X[n++] = y; }
        S->c.work += S->pn[p];
        if (!n) { tc_undo(&S->c); return; }
        int f = X[rng_below(&S->c.rng, n)];
        tc_lift_log(&S->c, f);
        if (!ex_fits_r(S, e, p, r) || !ex_fits_r(S, f, p, r0)) { tc_undo(&S->c); return; }
        tc_put_log(&S->c, e, p, r); tc_put_log(&S->c, f, p, r0);
    }
    tc_offer(&S->c, ex_search(S) - e0);
}

static void ex_move(void *h) {
    EX *S = h;
    if (S->swap + S->shake + S->rooms > 0) {
        double u = rng_unit(&S->c.rng);
        if (u < S->swap) { ex_swap(S); return; }
        if (u < S->swap + S->shake) { ex_shake(S); return; }
        if (u < S->swap + S->shake + S->rooms) {
            int e = rng_below(&S->c.rng, S->E);
            if (S->ep[e] >= 0 && S->R > 1) ex_room_move(S, e);
            return;
        }
    }
    int e = rng_below(&S->c.rng, S->E), p = rng_below(&S->c.rng, S->P);
    if (S->ep[e] == p) { ex_room_move(S, e); return; }   // a room of its period
    double e0 = ex_search(S);
    S->c.nlog = 0;
    if ((S->cett && !ex_open(S, e, p, -1)) || !ex_group_to(S, e, p)) { tc_undo(&S->c); return; }
    tc_offer(&S->c, ex_search(S) - e0);
}

static void ex_add(EX *S, int x, int side) {   // x's group onto the chain's side
    int g = S->g_of[x];
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) { int y = S->g_mem[k]; if (S->ep[y] >= 0) tc_mark(&S->c, y, side); }
}

// the groups of period p linked to x (a shared student, an exclusion) onto the chain's side
static void ex_links(void *h, int x, int p, int side) {
    EX *S = h;
    const int *in = side ? S->c.inB : S->c.inA;
    for (int k = S->adj_off[x]; k < S->adj_off[x + 1]; k++) { int f = S->adj[k]; if (S->ep[f] == p && !in[f]) ex_add(S, f, side); }
    S->c.work += S->adj_off[x + 1] - S->adj_off[x];
    for (int k = S->hc_off[x]; k < S->hc_off[x + 1]; k++) { int f = S->hc_oth[k]; if (S->hc_typ[k] == 2 && S->ep[f] == p && !in[f]) ex_add(S, f, side); }
    S->c.work++;
}

// x into period p: its old room r when it fits, else the room that costs least
static int ex_home(void *h, int x, int p, int r) {
    EX *S = h;
    if (!ex_fits_p(S, x, p)) return -1;
    return ex_fits_r(S, x, p, r) ? r : ex_room(S, x, p);
}

// the Kempe chain of a drawn exam between its period and another
static void ex_kempe(void *h) {
    EX *S = h;
    int e = rng_below(&S->c.rng, S->E);
    if (S->ep[e] < 0) return;
    int p1 = S->ep[e], p2 = rng_below(&S->c.rng, S->P - 1);
    if (p2 >= p1) p2++;
    ex_add(S, e, 0);
    tc_chain(&S->c, p1, p2);
    long sa = 0, sb = 0;   // the seats each side takes: neither period may hold more than the rooms' seats
    for (int i = 0; i < S->c.na; i++) sa += S->size[S->c.A[i]];
    for (int i = 0; i < S->c.nb; i++) sb += S->size[S->c.B[i]];
    if (S->cett && (S->pl[p1] - sa + sb > S->seats || S->pl[p2] - sb + sa > S->seats)) { tc_unmark(&S->c); return; }
    tc_swap(&S->c, p1, p2);
    tc_unmark(&S->c);
}

// the exams of room r in period p that leave for exam x to fit, largest first (all of them when x or one of them is
// room-exclusive); their count, written to out when given; -1 when the room is too small for x alone
static int ex_room_out(EX *S, int x, int p, int r, int *out) {
    if (S->rcap[r] < S->size[x]) return -1;
    int pr = p * S->R + r, n = 0, m = 0;
    int *in = S->c.B;   // scratch
    for (int i = 0; i < S->pn[p]; i++) { int y = S->plist[(long)p * S->E + i]; if (S->er[y] == r) in[m++] = y; }
    S->c.work += S->pn[p];
    if (S->excl[x] || S->exc[pr]) { if (out) memcpy(out, in, sizeof(int) * m); return m; }
    for (int i = 1; i < m; i++) { int v = in[i], j = i; while (j > 0 && S->size[in[j - 1]] < S->size[v]) { in[j] = in[j - 1]; j--; } in[j] = v; }
    long free_ = S->rcap[r] - S->load[pr] - S->size[x];
    while (free_ < 0 && n < m) { free_ += S->size[in[n]]; if (out) out[n] = in[n]; n++; }
    return n;
}

static void ex_eject_group(EX *S, int x, int p) {   // x's group unassigned, (exam, period) tabu
    int g = S->g_of[x];
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {
        int y = S->g_mem[k];
        if (S->ep[y] >= 0) ex_lift(S, y);
        S->c.tabu[(long)y * S->P + p] = S->c.moves + 10 + S->c.nun + rng_below(&S->c.rng, 10);
    }
}

// insert-and-eject: an unassigned group into the period whose ejections (exams sharing a student, period constraints
// broken) are fewest, then each exam into its best room, a room's exams ejected when none has room; `iters` rounds
static void ex_eject(void *h, long iters) {
    EX *S = h;
    for (long it = 0; it < iters && S->c.nun > 0 && tc_fits(&S->c, S->c.most_round); it++) {
        int e = S->c.un[rng_below(&S->c.rng, S->c.nun)], e2 = S->c.un[rng_below(&S->c.rng, S->c.nun)];
        if (S->size[e2] > S->size[e]) e = e2;   // the larger of two drawn
        int g = S->g_of[e];
        S->c.moves++;
        int bp = -1; long bd = 0;
        for (int p = 0; p < S->P; p++) {
            long c = 0; int ok = 1;
            for (int k = S->g_off[g]; k < S->g_off[g + 1] && ok; k++) {
                int x = S->g_mem[k];
                if (S->dur[x] > S->pdur[p] || S->c.tabu[(long)x * S->P + p] > S->c.moves) { ok = 0; break; }
                for (int j = S->adj_off[x]; j < S->adj_off[x + 1]; j++) { int f = S->adj[j]; if (S->ep[f] == p && S->g_of[f] != g) c += S->wt[f]; }
                for (int j = S->hc_off[x]; j < S->hc_off[x + 1]; j++) {
                    int f = S->hc_oth[j], q = S->ep[f], t = S->hc_typ[j];
                    if (q >= 0 && ((t == 0 && p <= q) || (t == 1 && p >= q) || (t == 2 && p == q) || (t == 3 && p != q))) c += S->wt[f];
                }
                S->c.work += 1 + S->adj_off[x + 1] - S->adj_off[x];
                long rb = -1;   // the room whose leavers weigh least
                for (int r = 0; r < S->R; r++) {
                    int k2 = ex_room_out(S, x, p, r, S->c.A);
                    if (k2 < 0) continue;
                    long wsum = 0;
                    for (int i = 0; i < k2; i++) wsum += S->wt[S->c.A[i]];
                    if (rb < 0 || wsum < rb) rb = wsum;
                }
                if (rb < 0) { ok = 0; break; }
                c += rb;
            }
            if (!ok) continue;
            c = c * 64 + rng_below(&S->c.rng, 64);
            if (bp < 0 || c < bd) { bp = p; bd = c; }
        }
        if (bp < 0) continue;
        for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {
            int x = S->g_mem[k];
            for (int j = S->adj_off[x]; j < S->adj_off[x + 1]; j++) { int f = S->adj[j]; if (S->ep[f] == bp && S->g_of[f] != g) ex_eject_group(S, f, bp); }
            for (int j = S->hc_off[x]; j < S->hc_off[x + 1]; j++) {
                int f = S->hc_oth[j], q = S->ep[f], t = S->hc_typ[j];
                if (q >= 0 && ((t == 0 && bp <= q) || (t == 1 && bp >= q) || (t == 2 && bp == q) || (t == 3 && bp != q))) ex_eject_group(S, f, q);
            }
        }
        for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {
            int x = S->g_mem[k], r = ex_room(S, x, bp);
            if (r < 0) {   // the room that asks fewest exams to leave, emptied of them
                int rr = -1, best = 0;
                for (int q = 0; q < S->R; q++) { int k2 = ex_room_out(S, x, bp, q, NULL); if (k2 >= 0 && (rr < 0 || k2 < best)) { rr = q; best = k2; } }
                if (rr < 0) break;
                int n = ex_room_out(S, x, bp, rr, S->c.A);
                for (int i = 0; i < n; i++) if (S->ep[S->c.A[i]] >= 0 && S->g_of[S->c.A[i]] != g) ex_eject_group(S, S->c.A[i], bp);
                r = ex_room(S, x, bp);
                if (r < 0) break;
            }
            if (!ex_fits_p(S, x, bp)) break;
            ex_put(S, x, bp, r);
        }
        for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {   // a group placed in part goes back to unassigned
            int x = S->g_mem[k];
            if (S->ep[x] < 0) { for (int j = S->g_off[g]; j < S->g_off[g + 1]; j++) if (S->ep[S->g_mem[j]] >= 0) ex_lift(S, S->g_mem[j]); break; }
        }
        for (int i = 0; i < S->c.nun; i++) S->wt[S->c.un[i]]++;   // what stays out weighs more
    }
}

static void ex_set(EX *S, const int *P, const int *R) {   // the timetable becomes (P, R); groups that do not fit stay unassigned
    for (int e = 0; e < S->E; e++) if (S->ep[e] >= 0) ex_lift(S, e);
    for (int g = 0; g < S->G; g++) {
        int ok = 1;
        for (int k = S->g_off[g]; k < S->g_off[g + 1] && ok; k++) {
            int x = S->g_mem[k];
            ok = P[x] >= 0 && ex_fits_p(S, x, P[x]) && ex_fits_r(S, x, P[x], R[x]);
            if (ok) ex_put(S, x, P[x], R[x]);
        }
        if (!ok) for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) if (S->ep[S->g_mem[k]] >= 0) ex_lift(S, S->g_mem[k]);
    }
}

// the fold: a drawn half of the groups whose periods differ take (fp, fr)'s places, exams in the way ejected
static void ex_cross(void *h) {
    EX *S = h;
    for (int g = 0; g < S->G; g++) {
        int x0 = S->g_mem[S->g_off[g]], p = S->c.fp[x0];
        if (p < 0 || S->ep[x0] == p || rng_below(&S->c.rng, 2)) continue;
        for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) if (S->ep[S->g_mem[k]] >= 0) ex_lift(S, S->g_mem[k]);
        int ok = 1;
        for (int k = S->g_off[g]; k < S->g_off[g + 1] && ok; k++) {
            int x = S->g_mem[k], r = S->c.fr[x];
            for (int j = S->adj_off[x]; j < S->adj_off[x + 1]; j++) { int f = S->adj[j]; if (S->ep[f] == p && S->g_of[f] != g) ex_eject_group(S, f, p); }
            ok = ex_fits_p(S, x, p);
            if (ok && !ex_fits_r(S, x, p, r)) r = ex_room(S, x, p);
            ok = ok && r >= 0;
            if (ok) ex_put(S, x, p, r);
        }
        if (!ok) for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) if (S->ep[S->g_mem[k]] >= 0) ex_lift(S, S->g_mem[k]);
    }
    S->c.work += S->E;
}

static void ex_restore(void *h) {   // from the walk's best once it has a feasible one
    EX *S = h;
    if (S->c.beste < EX_W * (S->E + 1)) ex_set(S, S->c.bp, S->c.br);
}
static long ex_book(void *h) { return ex_energy(h); }

// the data, the soft cost per shared student of two periods and the empty timetable
static EX *ex_make(int E, int P, int R, int ND, int G, const int *size, const int *dur, const int *dcl, const int *pday,
                   const int *pdur, const int *ppen, const int *rcap, const int *rpen, const int *adj_off, const int *adj,
                   const int *adjw, const int *hc_off, const int *hc_oth, const int *hc_typ, const int *g_of, const int *g_off,
                   const int *g_mem, const unsigned char *excl, const unsigned char *large, const int *w, const double *mv) {
    EX *S = calloc(1, sizeof(EX));
    S->swap = mv[0]; S->shake = mv[1]; S->rooms = mv[2]; S->cett = S->swap + S->shake + S->rooms > 0; S->c.ratio = mv[3]; S->c.reheat = mv[4];
    S->E = E; S->P = P; S->R = R; S->ND = ND; S->G = G;
    S->size = size; S->dur = dur; S->dcl = dcl; S->pdur = pdur; S->ppen = ppen; S->rcap = rcap; S->rpen = rpen;
    S->adj_off = adj_off; S->adj = adj; S->adjw = adjw; S->hc_off = hc_off; S->hc_oth = hc_oth; S->hc_typ = hc_typ;
    S->g_of = g_of; S->g_off = g_off; S->g_mem = g_mem; S->excl = excl; S->large = large;
    S->wnmd = w[3]; S->wfl = w[4]; S->nlast = w[5];
    S->pc = calloc((long)P * P, sizeof(int));
    S->pl = calloc(P, sizeof(long));
    for (int r = 0; r < R; r++) S->seats += rcap[r];
    for (int p = 0; p < P; p++)
        for (int q = 0; q < P; q++) {
            if (p == q) continue;
            int d = p > q ? p - q : q - p, c = 0;
            if (pday[p] == pday[q]) c += d == 1 ? w[0] : w[1];
            if (d <= w[2]) c += 1;
            S->pc[(long)p * P + q] = c;
        }
    long PR = (long)P * R;
    S->ep = malloc(sizeof(int) * E); S->er = malloc(sizeof(int) * E);
    S->load = calloc(PR, sizeof(int)); S->cnt = calloc(PR, sizeof(int)); S->dcnt = calloc(PR * ND, sizeof(int)); S->exc = calloc(PR, sizeof(int));
    S->plist = malloc(sizeof(int) * (long)P * E); S->pn = calloc(P, sizeof(int)); S->ppos = malloc(sizeof(int) * E);
    tc_items(&S->c, E, S->ep, S->er, P);
    // the most work of a unit (tc_fits), over A, the exams' shared-student links: a put or lift of x is 2 plus its
    // links d, a period check 1 + d, a room choice R, a scan of a period's exams at most E. A move: a Kempe chain's
    // sides are exams of its two periods, each linked, lifted, homed (period check and room), put and undone (2 of the
    // log) once; a group's move or a swap does no more than that for its own exams and a room move (4 puts or lifts) is
    // in it; a shake prices in P plus a check of its exams and their period constraints, then lifts and puts them once.
    // A round of insert-and-eject: for each exam of the group, every period's check and its rooms' scans (each of the
    // period's exams once a room, E a room over all periods), then two room choices, R + 1 scans of the period, a check,
    // a put and a lift back; each other exam is lifted at most once. The restore lifts every exam and checks, puts and
    // lifts back each; the cross puts each exam at most once and lifts it at most twice, checks it, chooses its room
    // and counts E.
    long A = adj_off[E], gmax = 0;
    for (int g = 0; g < G; g++) {
        long s = 0;
        for (int k = g_off[g]; k < g_off[g + 1]; k++) {
            long d = adj_off[g_mem[k] + 1] - adj_off[g_mem[k]];
            s += (P + 1L) * (1 + d) + 2 * (2 + d) + 2L * R + (2L * R + 1) * E;
        }
        if (s > gmax) gmax = s;
    }
    S->c.most_move = (10L + R) * E + 6 * A + (S->cett ? P + hc_off[E] : 0);
    S->c.most_round = gmax + 2L * E + A;
    S->c.most_restore = 7L * E + 4 * A;
    S->c.most_cross = (8L + R) * E + 4 * A;
    return S;
}

void *pfa_ex_new(int E, int P, int R, int ND, int G, const int *size, const int *dur, const int *dcl, const int *pday,
                 const int *pdur, const int *ppen, const int *rcap, const int *rpen, const int *adj_off, const int *adj,
                 const int *adjw, const int *hc_off, const int *hc_oth, const int *hc_typ, const int *g_of, const int *g_off,
                 const int *g_mem, const unsigned char *excl, const unsigned char *large, const int *w, const double *mv, uint64_t seed,
                 double T0, double T1, double TR, double kempe, long cycle) {
    EX *S = ex_make(E, P, R, ND, G, size, dur, dcl, pday, pdur, ppen, rcap, rpen, adj_off, adj, adjw, hc_off, hc_oth, hc_typ,
                    g_of, g_off, g_mem, excl, large, w, mv);
    S->wc = 1.0;
    tc_init(&S->c, E, 1, seed, T0, T1, TR, kempe, cycle);
    S->c.put = ex_put; S->c.lift = ex_lift; S->c.keep = ex_keep; S->c.restore = ex_restore; S->c.cross = ex_cross;
    S->c.eject = ex_eject; S->c.move = ex_move; S->c.move2 = ex_kempe; S->c.links = ex_links; S->c.search = ex_search;
    S->c.home = ex_home; S->c.book = ex_book;
    S->wt = malloc(sizeof(long) * E);
    for (int e = 0; e < E; e++) S->wt[e] = 1;
    // the greedy start: groups by falling degree (exams sharing a student, period constraints, their share of the
    // largest room), each at its period of least cost
    long *key = malloc(sizeof(long) * G); int *ord = malloc(sizeof(int) * G);
    int cmax = 1;
    for (int r = 0; r < R; r++) if (rcap[r] > cmax) cmax = rcap[r];
    for (int g = 0; g < G; g++) {
        long k = 0;
        for (int j = g_off[g]; j < g_off[g + 1]; j++) {
            int x = g_mem[j];
            k += (adj_off[x + 1] - adj_off[x]) + 4L * (hc_off[x + 1] - hc_off[x]) + 8L * excl[x] + 64L * size[x] / cmax;
        }
        key[g] = k * 1024 + rng_below(&S->c.rng, 1024); ord[g] = g;
    }
    for (int i = 1; i < G; i++) { int v = ord[i], j = i; while (j > 0 && key[ord[j - 1]] < key[v]) { ord[j] = ord[j - 1]; j--; } ord[j] = v; }
    for (int i = 0; i < G; i++) {
        int g = ord[i], x0 = g_mem[g_off[g]], bp = -1; double bd = 0;
        for (int p = 0; p < P; p++) {
            double s0 = ex_search(S);
            S->c.nlog = 0;
            if (ex_group_to(S, x0, p)) {
                double d = (ex_search(S) - s0) * 64 + rng_below(&S->c.rng, 64);
                if (bp < 0 || d < bd) { bp = p; bd = d; }
            }
            tc_undo(&S->c);
        }
        S->c.nlog = 0;
        if (bp >= 0 && !ex_group_to(S, x0, bp)) tc_undo(&S->c);
    }
    free(key); free(ord);
    S->c.nlog = 0;
    S->c.partial = 1; S->c.beste = EX_W * (E + 1);
    ex_eject(S, 500L * E);
    ex_keep(S);
    // the temperatures' unit: the mean rise of a sample of refused moves
    double sum = 0; long n = 0;
    S->c.temp = 1e-9;
    for (int i = 0; i < 2000; i++) {
        int e = rng_below(&S->c.rng, E), p = rng_below(&S->c.rng, P);
        if (S->ep[e] < 0 || S->ep[e] == p) continue;
        double e0 = ex_search(S);
        S->c.nlog = 0;
        if (ex_group_to(S, e, p) && ex_search(S) > e0) { sum += ex_search(S) - e0; n++; }
        tc_undo(&S->c);
    }
    S->c.scale = n ? sum / n : 1.0;
    return S;
}

void pfa_ex_free(void *h) {
    EX *S = h;
    free(S->pc); free(S->pl); free(S->ep); free(S->er); free(S->load); free(S->cnt); free(S->dcnt); free(S->exc); free(S->plist);
    free(S->pn); free(S->ppos); free(S->wt);
    tc_free(&S->c); free(S);
}

// the walk's API (timetabling.c): books (the seventh: the energy now), the best timetable into P, R and its energy,
// a slice, the fold with another timetable
long pfa_ex_work(void *h) { return ((Tc *)h)->work; }
void pfa_ex_books(void *h, int64_t *out) { tc_books(h, out); }
long pfa_ex_best(void *h, int *P, int *R) { return tc_best(h, P, R); }
long pfa_ex_slice(void *h, long left) { return tc_slice(h, left); }
int pfa_ex_fold(void *h, const int *P, const int *R, long left) { return tc_fold(h, P, R, left); }
void pfa_ex_clock(void *h, double t0, double t1) { tc_clock(h, t0, t1); }
void pfa_ex_kwork(void *h, double w) { ((Tc *)h)->mixw = w; }   // Kempe chains' share of the work from now on

// Pack a missing group jointly, fewest rooms first. Backtrack over room choices,
// bounding the attempts so an impossible group cannot make decoding exponential.
static int ex_pack_group(EX *S, int g, int p) {
    int *order = S->c.A, *choices = S->c.B, n = 0;
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {
        int x = S->g_mem[k], m = 0;
        for (int r = 0; r < S->R; r++) m += ex_fits_r(S, x, p, r);
        if (!m) return 0;
        int i = n++;
        while (i && choices[order[i - 1]] > m) { order[i] = order[i - 1]; i--; }
        order[i] = x; choices[x] = m;
    }
    int i = 0, r = 0;
    for (long left = 16L * n * S->R; left > 0; left--) {
        int x = order[i];
        if (!r && !ex_fits_p(S, x, p)) break;   // no room choice changes a period constraint
        if (r == S->R) {
            if (!i) return 0;
            x = order[--i]; r = S->er[x] + 1;
            ex_lift(S, x);
        } else if (ex_fits_r(S, x, p, r)) {
            ex_put(S, x, p, r);
            if (++i == n) return 1;
            r = 0;
        } else r++;
    }
    while (i) ex_lift(S, order[--i]);
    return 0;
}

// Only a partial result needs completion. Keep all assigned exams in place
// and publish the new rooms and periods only if every missing group fits.
long pfa_ex_complete(void *h, int *P, int *R) {
    EX *S = h;
    ex_set(S, P, R);
    for (int g = 0; g < S->G; g++) {
        if (P[S->g_mem[S->g_off[g]]] >= 0) continue;
        if (S->g_off[g + 1] - S->g_off[g] == 1) return -1;
        int p = 0;
        while (p < S->P && !ex_pack_group(S, g, p)) p++;
        if (p == S->P) return -1;
    }
    if (S->c.nun) return -1;
    memcpy(P, S->ep, sizeof(int) * S->E);
    memcpy(R, S->er, sizeof(int) * S->E);
    return S->soft;
}

// the soft penalty of a complete timetable, -1 when an exam has no place or a hard constraint fails
long pfa_ex_check(int E, int P, int R, int ND, int G, const int *size, const int *dur, const int *dcl, const int *pday,
                  const int *pdur, const int *ppen, const int *rcap, const int *rpen, const int *adj_off, const int *adj,
                  const int *adjw, const int *hc_off, const int *hc_oth, const int *hc_typ, const int *g_of, const int *g_off,
                  const int *g_mem, const unsigned char *excl, const unsigned char *large, const int *w, const double *mv,
                  const int *Pe, const int *Re) {
    EX *S = ex_make(E, P, R, ND, G, size, dur, dcl, pday, pdur, ppen, rcap, rpen, adj_off, adj, adjw, hc_off, hc_oth, hc_typ,
                    g_of, g_off, g_mem, excl, large, w, mv);
    long out = 0;
    for (int e = 0; e < E && out == 0; e++) {
        if (Pe[e] < 0 || Pe[e] >= P || Re[e] < 0 || Re[e] >= R || !ex_fits_p(S, e, Pe[e]) || !ex_fits_r(S, e, Pe[e], Re[e])) out = -1;
        else ex_put(S, e, Pe[e], Re[e]);
    }
    if (out == 0) out = S->soft;
    pfa_ex_free(S);
    return out;
}

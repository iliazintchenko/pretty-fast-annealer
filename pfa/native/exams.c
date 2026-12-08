// Examination timetabling (ITC2007 track 1): every exam takes a period and a room; rooms are shared up to their
// capacity. The hard constraints (no student in two exams of a period, the exam within the period's duration, a room's
// capacity, a room-exclusive exam alone in its room, after, exclusion and coincidence between exams) hold in every
// state; an exam that cannot be placed stays unassigned at a large weight (the partial form) and insert-and-eject
// places it. Exams that must coincide move as one group. The soft penalty is two in a row and two in a day (per student
// of two exams on one day), the period spread (per student of two exams within it), mixed durations in a room and
// period, the front load (a large exam late) and the periods' and rooms' own penalties. Placing and lifting an exam
// update every count and the penalty, so a move is applied, priced by the energy it leaves and undone when refused.
// The walk anneals over moving an exam's group to a drawn period (each exam into its room when it fits, else the room
// that costs least), moving an exam to a drawn room of its period, and the Kempe chain between two periods (the exams
// of both linked by shared students or an exclusion change periods). Cycles as in timetable.c; the fold starts a cycle
// from the walk's best with the other timetable's periods for a drawn half of the groups that differ. pfa_ex_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "common.c"

#define EX_W 1000000L   // the weight of an unassigned exam
static int ex_weigh = 0;   // insert-and-eject prices an ejection at the exam's weight, raised while it stays out (1), else 1
void pfa_ex_weigh(int on) { ex_weigh = on; }

typedef struct {
    int E, P, R, ND, G;
    const int *size, *dur, *dcl, *pday, *pdur, *ppen, *rcap, *rpen;
    const int *adj_off, *adj, *adjw, *hc_off, *hc_oth, *hc_typ, *g_of, *g_off, *g_mem;
    const unsigned char *excl, *large;
    int wfl, nlast, wnmd;
    int *pc;                             // P x P: the soft cost per shared student of two exams in the two periods
    int *ep, *er;                        // period and room of each exam, -1 unassigned
    int *load, *cnt, *dcnt, *exc;        // per room and period: seats taken, exams, exams of each duration, exclusive exams
    int *plist, *pn, *ppos;              // the exams of each period
    int *un, *unpos, nun;
    long soft;
    int *bp, *br; long beste;
    int *ol, *op, *or_, nlog, logcap;
    int *A, *B, *inA, *inB; long *tabu;
    int *fp, *fr, fpend, fcyc; long fb0;
    double T0, T1, TR, kempe, scale, temp;
    long over; double wc;   // seats over capacity (zero: rooms are never overfilled), their weight
    long *wt;                            // per exam: its price in insert-and-eject (1 + the rounds it stayed unassigned)
    long cyc_len, cyc_at;
    uint64_t rng;
    long work, moves, accepted, folds, fold_falls, cycles;
} EX;

static inline long ex_energy(const EX *S) { return S->soft + EX_W * S->nun; }
static inline double ex_search(const EX *S) { return S->soft + S->wc * S->over + (double)EX_W * S->nun; }

// the soft penalty exam e adds at (p, r) when placed now
static long ex_ins(EX *S, int e, int p, int r) {
    int pr = p * S->R + r;
    long d = S->ppen[p] + S->rpen[r];
    if (S->large[e] && p >= S->P - S->nlast) d += S->wfl;
    if (S->cnt[pr] > 0 && S->dcnt[(long)pr * S->ND + S->dcl[e]] == 0) d += S->wnmd;
    const int *row = S->pc + (long)p * S->P;
    for (int k = S->adj_off[e]; k < S->adj_off[e + 1]; k++) { int q = S->ep[S->adj[k]]; if (q >= 0) d += (long)S->adjw[k] * row[q]; }
    S->work += 2 + S->adj_off[e + 1] - S->adj_off[e];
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
    S->work += 1 + S->adj_off[e + 1] - S->adj_off[e];
    return 1;
}

static inline int ex_fits_r(const EX *S, int e, int p, int r) {
    int pr = p * S->R + r;
    if (S->load[pr] + S->size[e] > S->rcap[r] || S->exc[pr]) return 0;
    return !(S->excl[e] && S->cnt[pr] > 0);
}

static void ex_unlist(EX *S, int e) { int i = S->unpos[e], m = S->un[--S->nun]; S->un[i] = m; S->unpos[m] = i; S->unpos[e] = -1; }
static void ex_list(EX *S, int e) { S->unpos[e] = S->nun; S->un[S->nun++] = e; }

static void ex_put(EX *S, int e, int p, int r) {
    S->soft += ex_ins(S, e, p, r);
    int pr = p * S->R + r;
    S->ep[e] = p; S->er[e] = r;
    S->over -= S->load[pr] > S->rcap[r] ? S->load[pr] - S->rcap[r] : 0;
    S->load[pr] += S->size[e]; S->cnt[pr]++; S->dcnt[(long)pr * S->ND + S->dcl[e]]++; S->exc[pr] += S->excl[e];
    S->over += S->load[pr] > S->rcap[r] ? S->load[pr] - S->rcap[r] : 0;
    S->ppos[e] = S->pn[p]; S->plist[(long)p * S->E + S->pn[p]++] = e;
    ex_unlist(S, e);
}

static void ex_lift(EX *S, int e) {
    int p = S->ep[e], r = S->er[e], pr = p * S->R + r;
    S->over -= S->load[pr] > S->rcap[r] ? S->load[pr] - S->rcap[r] : 0;
    S->load[pr] -= S->size[e]; S->cnt[pr]--; S->dcnt[(long)pr * S->ND + S->dcl[e]]--; S->exc[pr] -= S->excl[e];
    S->over += S->load[pr] > S->rcap[r] ? S->load[pr] - S->rcap[r] : 0;
    int i = S->ppos[e], m = S->plist[(long)p * S->E + --S->pn[p]];
    S->plist[(long)p * S->E + i] = m; S->ppos[m] = i;
    S->ep[e] = -1; S->er[e] = -1;
    S->soft -= ex_ins(S, e, p, r);
    ex_list(S, e);
}

static void ex_log(EX *S, int e, int p, int r) {
    if (S->nlog == S->logcap) {
        S->logcap *= 2;
        S->ol = realloc(S->ol, sizeof(int) * S->logcap); S->op = realloc(S->op, sizeof(int) * S->logcap); S->or_ = realloc(S->or_, sizeof(int) * S->logcap);
    }
    S->ol[S->nlog] = e; S->op[S->nlog] = p; S->or_[S->nlog++] = r;
}
static void ex_lift_log(EX *S, int e) { ex_log(S, e, S->ep[e], S->er[e]); ex_lift(S, e); }
static void ex_put_log(EX *S, int e, int p, int r) { ex_log(S, e, -1, -1); ex_put(S, e, p, r); }
static void ex_undo(EX *S) {
    while (S->nlog > 0) {
        int i = --S->nlog, e = S->ol[i];
        if (S->op[i] < 0) ex_lift(S, e); else ex_put(S, e, S->op[i], S->or_[i]);
    }
}

static void ex_keep(EX *S) {
    long e = ex_energy(S);
    if (S->over == 0 && e < S->beste) { S->beste = e; memcpy(S->bp, S->ep, sizeof(int) * S->E); memcpy(S->br, S->er, sizeof(int) * S->E); }
}

// the room of period p that costs exam e least (its penalty, a new duration in the room), then the tightest fit
static int ex_room(EX *S, int e, int p) {
    int best = -1; long bd = 0, r0 = rng_below(&S->rng, S->R);
    for (int k = 0; k < S->R; k++) {
        int r = (int)((r0 + k) % S->R);
        int pr = p * S->R + r;
        if (S->exc[pr] || (S->excl[e] && S->cnt[pr] > 0)) continue;
        if (S->load[pr] + S->size[e] > S->rcap[r]) continue;
        long d = S->rpen[r] + (S->cnt[pr] > 0 && S->dcnt[(long)pr * S->ND + S->dcl[e]] == 0 ? S->wnmd : 0);
        long slack = S->rcap[r] - S->load[pr] - S->size[e];
        d = (slack < 0 ? -slack : 0) * (1L << 40) + d * 1000000L + (slack > 0 ? slack : 0);
        if (best < 0 || d < bd) { best = r; bd = d; }
    }
    S->work += S->R;
    return best;
}

// the exams of e's group, all lifted (logged), then all placed in period p, each in its room when it fits, else the
// best room; 0 (state as after the lifts) when one does not fit
static int ex_group_to(EX *S, int e, int p) {
    int g = S->g_of[e];
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) { int x = S->g_mem[k]; if (S->ep[x] >= 0) ex_lift_log(S, x); }
    int n0 = S->nlog;
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) {
        int x = S->g_mem[k], r = -1;
        for (int i = 0; i < n0; i++) if (S->ol[i] == x) r = S->or_[i];
        if (!ex_fits_p(S, x, p)) return 0;
        if (r < 0 || !ex_fits_r(S, x, p, r)) r = ex_room(S, x, p);
        if (r < 0) return 0;
        ex_put_log(S, x, p, r);
    }
    return 1;
}

static inline int ex_accept(EX *S, double d) {
    if (d <= 0) return 1;
    return rng_unit(&S->rng) < exp(-d / S->temp);
}

static void ex_move(EX *S) {
    int e = rng_below(&S->rng, S->E), p = rng_below(&S->rng, S->P);
    double e0 = ex_search(S);
    S->nlog = 0;
    if (S->ep[e] == p) {   // a room of its period
        int r = rng_below(&S->rng, S->R);
        if (r == S->er[e]) return;
        ex_lift_log(S, e);
        if (!ex_fits_r(S, e, p, r)) { ex_undo(S); return; }
        ex_put_log(S, e, p, r);
    } else if (!ex_group_to(S, e, p)) { ex_undo(S); return; }
    if (ex_accept(S, ex_search(S) - e0)) { S->accepted++; ex_keep(S); }
    else ex_undo(S);
}

static void ex_add(EX *S, int x, int *L, int *n, int *in) {   // x's group onto the side L
    int g = S->g_of[x];
    for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) { int y = S->g_mem[k]; if (!in[y] && S->ep[y] >= 0) { in[y] = 1; L[(*n)++] = y; } }
}

// the Kempe chain of a drawn exam between its period and another
static void ex_kempe(EX *S) {
    int e = rng_below(&S->rng, S->E);
    if (S->ep[e] < 0) return;
    int p1 = S->ep[e], p2 = rng_below(&S->rng, S->P - 1);
    if (p2 >= p1) p2++;
    int na = 0, nb = 0, ha = 0, hb = 0;
    ex_add(S, e, S->A, &na, S->inA);
    while (ha < na || hb < nb) {
        for (; ha < na; ha++) {
            int x = S->A[ha];
            for (int k = S->adj_off[x]; k < S->adj_off[x + 1]; k++) { int f = S->adj[k]; if (S->ep[f] == p2 && !S->inB[f]) ex_add(S, f, S->B, &nb, S->inB); }
            for (int k = S->hc_off[x]; k < S->hc_off[x + 1]; k++) { int f = S->hc_oth[k]; if (S->hc_typ[k] == 2 && S->ep[f] == p2 && !S->inB[f]) ex_add(S, f, S->B, &nb, S->inB); }
            S->work += 1 + S->adj_off[x + 1] - S->adj_off[x];
        }
        for (; hb < nb; hb++) {
            int x = S->B[hb];
            for (int k = S->adj_off[x]; k < S->adj_off[x + 1]; k++) { int f = S->adj[k]; if (S->ep[f] == p1 && !S->inA[f]) ex_add(S, f, S->A, &na, S->inA); }
            for (int k = S->hc_off[x]; k < S->hc_off[x + 1]; k++) { int f = S->hc_oth[k]; if (S->hc_typ[k] == 2 && S->ep[f] == p1 && !S->inA[f]) ex_add(S, f, S->A, &na, S->inA); }
            S->work += 1 + S->adj_off[x + 1] - S->adj_off[x];
        }
    }
    double e0 = ex_search(S);
    int ok = 1;
    S->nlog = 0;
    for (int i = 0; i < na; i++) ex_lift_log(S, S->A[i]);
    for (int i = 0; i < nb; i++) ex_lift_log(S, S->B[i]);
    for (int side = 0; side < 2 && ok; side++) {   // B into p1, then A into p2; each into its old room when it fits
        int *X = side ? S->A : S->B, nx = side ? na : nb, p = side ? p2 : p1;
        for (int i = 0; i < nx; i++) {
            int x = X[i], r = S->or_[side ? i : na + i];
            if (!ex_fits_p(S, x, p)) { ok = 0; break; }
            if (!ex_fits_r(S, x, p, r)) r = ex_room(S, x, p);
            if (r < 0) { ok = 0; break; }
            ex_put_log(S, x, p, r);
        }
    }
    if (ok && ex_accept(S, ex_search(S) - e0)) { S->accepted++; ex_keep(S); }
    else ex_undo(S);
    for (int i = 0; i < na; i++) S->inA[S->A[i]] = 0;
    for (int i = 0; i < nb; i++) S->inB[S->B[i]] = 0;
}

// the exams of room r in period p that leave for exam x to fit, largest first (all of them when x or one of them is
// room-exclusive); their count, written to out when given; -1 when the room is too small for x alone
static int ex_room_out(EX *S, int x, int p, int r, int *out) {
    if (S->rcap[r] < S->size[x]) return -1;
    int pr = p * S->R + r, n = 0, m = 0;
    int *in = S->B;   // scratch
    for (int i = 0; i < S->pn[p]; i++) { int y = S->plist[(long)p * S->E + i]; if (S->er[y] == r) in[m++] = y; }
    S->work += S->pn[p];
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
        S->tabu[(long)y * S->P + p] = S->moves + 10 + S->nun + rng_below(&S->rng, 10);
    }
}

// insert-and-eject: an unassigned group into the period whose ejections (exams sharing a student, period constraints
// broken) are fewest, then each exam into its best room, a room's exams ejected when none has room; `iters` rounds
static void ex_eject(EX *S, long iters) {
    for (long it = 0; it < iters && S->nun > 0; it++) {
        int e = S->un[rng_below(&S->rng, S->nun)], e2 = S->un[rng_below(&S->rng, S->nun)];
        if (S->size[e2] > S->size[e]) e = e2;   // the larger of two drawn
        int g = S->g_of[e];
        S->moves++;
        int bp = -1; long bd = 0;
        for (int p = 0; p < S->P; p++) {
            long c = 0; int ok = 1;
            for (int k = S->g_off[g]; k < S->g_off[g + 1] && ok; k++) {
                int x = S->g_mem[k];
                if (S->dur[x] > S->pdur[p] || S->tabu[(long)x * S->P + p] > S->moves) { ok = 0; break; }
                for (int j = S->adj_off[x]; j < S->adj_off[x + 1]; j++) { int f = S->adj[j]; if (S->ep[f] == p && S->g_of[f] != g) c += S->wt[f]; }
                for (int j = S->hc_off[x]; j < S->hc_off[x + 1]; j++) {
                    int f = S->hc_oth[j], q = S->ep[f], t = S->hc_typ[j];
                    if (q >= 0 && ((t == 0 && p <= q) || (t == 1 && p >= q) || (t == 2 && p == q) || (t == 3 && p != q))) c += S->wt[f];
                }
                S->work += 1 + S->adj_off[x + 1] - S->adj_off[x];
                long rb = -1;   // the room whose leavers weigh least
                for (int r = 0; r < S->R; r++) {
                    int k2 = ex_room_out(S, x, p, r, S->A);
                    if (k2 < 0) continue;
                    long wsum = 0;
                    for (int i = 0; i < k2; i++) wsum += S->wt[S->A[i]];
                    if (rb < 0 || wsum < rb) rb = wsum;
                }
                if (rb < 0) { ok = 0; break; }
                c += rb;
            }
            if (!ok) continue;
            c = c * 64 + rng_below(&S->rng, 64);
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
                int n = ex_room_out(S, x, bp, rr, S->A);
                for (int i = 0; i < n; i++) if (S->ep[S->A[i]] >= 0 && S->g_of[S->A[i]] != g) ex_eject_group(S, S->A[i], bp);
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
        if (ex_weigh) for (int i = 0; i < S->nun; i++) S->wt[S->un[i]]++;   // what stays out weighs more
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
static void ex_cross(EX *S) {
    for (int g = 0; g < S->G; g++) {
        int x0 = S->g_mem[S->g_off[g]], p = S->fp[x0];
        if (p < 0 || S->ep[x0] == p || rng_below(&S->rng, 2)) continue;
        for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) if (S->ep[S->g_mem[k]] >= 0) ex_lift(S, S->g_mem[k]);
        int ok = 1;
        for (int k = S->g_off[g]; k < S->g_off[g + 1] && ok; k++) {
            int x = S->g_mem[k], r = S->fr[x];
            for (int j = S->adj_off[x]; j < S->adj_off[x + 1]; j++) { int f = S->adj[j]; if (S->ep[f] == p && S->g_of[f] != g) ex_eject_group(S, f, p); }
            ok = ex_fits_p(S, x, p);
            if (ok && !ex_fits_r(S, x, p, r)) r = ex_room(S, x, p);
            ok = ok && r >= 0;
            if (ok) ex_put(S, x, p, r);
        }
        if (!ok) for (int k = S->g_off[g]; k < S->g_off[g + 1]; k++) if (S->ep[S->g_mem[k]] >= 0) ex_lift(S, S->g_mem[k]);
    }
    S->work += S->E;
}

static void ex_step(EX *S) {
    if (S->cyc_at >= S->cyc_len) {
        S->cycles++; S->cyc_at = 0; S->cyc_len *= 2;
        if (S->beste < EX_W * (S->E + 1)) ex_set(S, S->bp, S->br);   // from the walk's best once it has a feasible one
        if (S->fcyc && S->beste < S->fb0) S->fold_falls++;
        S->fcyc = S->fpend; S->fb0 = S->beste;
        if (S->fpend) { ex_cross(S); S->folds++; S->fpend = 0; }
        if (S->nun) ex_eject(S, 50L * S->E);
    }
    if ((S->moves & 255) == 0) {
        double T0 = (S->cycles ? S->TR : S->T0) * S->scale;
        S->temp = T0 * pow(S->T1 * S->scale / T0, (double)S->cyc_at / S->cyc_len);
    }
    long w0 = S->work;
    S->moves++; S->work++;
    if (S->nun && (S->moves & 63) == 0) ex_eject(S, 1);
    if (rng_unit(&S->rng) < S->kempe) ex_kempe(S); else ex_move(S);
    S->cyc_at += S->work - w0;
}

void *pfa_ex_new(int E, int P, int R, int ND, int G, const int *size, const int *dur, const int *dcl, const int *pday,
                 const int *pdur, const int *ppen, const int *rcap, const int *rpen, const int *adj_off, const int *adj,
                 const int *adjw, const int *hc_off, const int *hc_oth, const int *hc_typ, const int *g_of, const int *g_off,
                 const int *g_mem, const unsigned char *excl, const unsigned char *large, const int *w, uint64_t seed,
                 double T0, double T1, double TR, double kempe, long cycle) {
    EX *S = calloc(1, sizeof(EX));
    S->E = E; S->P = P; S->R = R; S->ND = ND; S->G = G;
    S->size = size; S->dur = dur; S->dcl = dcl; S->pday = pday; S->pdur = pdur; S->ppen = ppen; S->rcap = rcap; S->rpen = rpen;
    S->adj_off = adj_off; S->adj = adj; S->adjw = adjw; S->hc_off = hc_off; S->hc_oth = hc_oth; S->hc_typ = hc_typ;
    S->g_of = g_of; S->g_off = g_off; S->g_mem = g_mem; S->excl = excl; S->large = large;
    int w2r = w[0], w2d = w[1], spread = w[2]; S->wnmd = w[3]; S->wfl = w[4]; S->nlast = w[5];
    S->wc = 1.0;
    S->T0 = T0; S->T1 = T1; S->TR = TR; S->kempe = kempe; S->cyc_len = cycle > 0 ? cycle : 1;
    S->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&S->rng);
    S->pc = calloc((long)P * P, sizeof(int));
    for (int p = 0; p < P; p++)
        for (int q = 0; q < P; q++) {
            if (p == q) continue;
            int d = p > q ? p - q : q - p, c = 0;
            if (pday[p] == pday[q]) c += d == 1 ? w2r : w2d;
            if (d <= spread) c += 1;
            S->pc[(long)p * P + q] = c;
        }
    long PR = (long)P * R;
    S->ep = malloc(sizeof(int) * E); S->er = malloc(sizeof(int) * E);
    S->load = calloc(PR, sizeof(int)); S->cnt = calloc(PR, sizeof(int)); S->dcnt = calloc(PR * ND, sizeof(int)); S->exc = calloc(PR, sizeof(int));
    S->plist = malloc(sizeof(int) * (long)P * E); S->pn = calloc(P, sizeof(int)); S->ppos = malloc(sizeof(int) * E);
    S->un = malloc(sizeof(int) * E); S->unpos = malloc(sizeof(int) * E);
    S->bp = malloc(sizeof(int) * E); S->br = malloc(sizeof(int) * E); S->fp = malloc(sizeof(int) * E); S->fr = malloc(sizeof(int) * E);
    S->logcap = 4 * E + 8;
    S->ol = malloc(sizeof(int) * S->logcap); S->op = malloc(sizeof(int) * S->logcap); S->or_ = malloc(sizeof(int) * S->logcap);
    S->A = malloc(sizeof(int) * E); S->B = malloc(sizeof(int) * E); S->inA = calloc(E, sizeof(int)); S->inB = calloc(E, sizeof(int));
    S->tabu = calloc((long)E * P, sizeof(long));
    S->wt = malloc(sizeof(long) * E);
    for (int e = 0; e < E; e++) S->wt[e] = 1;
    for (int e = 0; e < E; e++) { S->ep[e] = S->er[e] = S->bp[e] = S->br[e] = -1; ex_list(S, e); }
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
        key[g] = k * 1024 + rng_below(&S->rng, 1024); ord[g] = g;
    }
    for (int i = 1; i < G; i++) { int v = ord[i], j = i; while (j > 0 && key[ord[j - 1]] < key[v]) { ord[j] = ord[j - 1]; j--; } ord[j] = v; }
    for (int i = 0; i < G; i++) {
        int g = ord[i], x0 = g_mem[g_off[g]], bp = -1; double bd = 0;
        for (int p = 0; p < P; p++) {
            double s0 = ex_search(S);
            S->nlog = 0;
            if (ex_group_to(S, x0, p)) {
                double d = (ex_search(S) - s0) * 64 + rng_below(&S->rng, 64);
                if (bp < 0 || d < bd) { bp = p; bd = d; }
            }
            ex_undo(S);
        }
        S->nlog = 0;
        if (bp >= 0 && !ex_group_to(S, x0, bp)) ex_undo(S);
    }
    free(key); free(ord);
    S->nlog = 0;
    S->beste = EX_W * (E + 1);
    ex_eject(S, 500L * E);
    ex_keep(S);
    // the temperatures' unit: the mean rise of a sample of refused moves
    double sum = 0; long n = 0;
    S->temp = 1e-9;
    for (int i = 0; i < 2000; i++) {
        int e = rng_below(&S->rng, E), p = rng_below(&S->rng, P);
        if (S->ep[e] < 0 || S->ep[e] == p) continue;
        double e0 = ex_search(S);
        S->nlog = 0;
        if (ex_group_to(S, e, p) && ex_search(S) > e0) { sum += ex_search(S) - e0; n++; }
        ex_undo(S);
    }
    S->scale = n ? sum / n : 1.0;
    return S;
}

void pfa_ex_free(void *h) {
    EX *S = h;
    free(S->pc); free(S->ep); free(S->er); free(S->load); free(S->cnt); free(S->dcnt); free(S->exc); free(S->plist);
    free(S->pn); free(S->ppos); free(S->un); free(S->unpos); free(S->bp); free(S->br); free(S->fp); free(S->fr);
    free(S->ol); free(S->op); free(S->or_); free(S->A); free(S->B); free(S->inA); free(S->inB); free(S->tabu); free(S->wt); free(S);
}

long pfa_ex_work(void *h) { return ((EX *)h)->work; }

// books: moves, accepted, folds, cycles started from a fold that lowered the walk's best, cycles, work, energy now
void pfa_ex_books(void *h, int64_t *out) {
    EX *S = h;
    out[0] = S->moves; out[1] = S->accepted; out[2] = S->folds; out[3] = S->fold_falls; out[4] = S->cycles; out[5] = S->work;
    out[6] = ex_energy(S);
}

long pfa_ex_best(void *h, int *P, int *R) {
    EX *S = h;
    memcpy(P, S->bp, sizeof(int) * S->E); memcpy(R, S->br, sizeof(int) * S->E);
    return S->beste;
}

long pfa_ex_slice(void *h, long left) {
    EX *S = h;
    long until = S->work + (left > 0 ? left : 1);
    while (S->work < until && S->beste > 0) ex_step(S);
    if (S->work < until) S->work = until;
    return S->beste;
}

// the fold with another timetable: the walk's next cycle starts from the fold of its best with (P, R); annealing for
// `left` work. Returns 1 when the walk's best fell.
int pfa_ex_fold(void *h, const int *P, const int *R, long left) {
    EX *S = h;
    long b0 = S->beste;
    memcpy(S->fp, P, sizeof(int) * S->E); memcpy(S->fr, R, sizeof(int) * S->E);
    S->fpend = 1;
    pfa_ex_slice(h, left);
    return S->beste < b0;
}

// the soft penalty of a complete timetable, -1 when an exam has no place or a hard constraint fails
long pfa_ex_check(int E, int P, int R, int ND, int G, const int *size, const int *dur, const int *dcl, const int *pday,
                  const int *pdur, const int *ppen, const int *rcap, const int *rpen, const int *adj_off, const int *adj,
                  const int *adjw, const int *hc_off, const int *hc_oth, const int *hc_typ, const int *g_of, const int *g_off,
                  const int *g_mem, const unsigned char *excl, const unsigned char *large, const int *w, const int *Pe, const int *Re) {
    EX *S = calloc(1, sizeof(EX));
    S->E = E; S->P = P; S->R = R; S->ND = ND; S->G = G;
    S->size = size; S->dur = dur; S->dcl = dcl; S->pday = pday; S->pdur = pdur; S->ppen = ppen; S->rcap = rcap; S->rpen = rpen;
    S->adj_off = adj_off; S->adj = adj; S->adjw = adjw; S->hc_off = hc_off; S->hc_oth = hc_oth; S->hc_typ = hc_typ;
    S->g_of = g_of; S->g_off = g_off; S->g_mem = g_mem; S->excl = excl; S->large = large;
    S->wnmd = w[3]; S->wfl = w[4]; S->nlast = w[5];
    S->pc = calloc((long)P * P, sizeof(int));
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
    S->un = malloc(sizeof(int) * E); S->unpos = malloc(sizeof(int) * E);
    for (int e = 0; e < E; e++) { S->ep[e] = S->er[e] = -1; ex_list(S, e); }
    long out = 0;
    for (int e = 0; e < E && out == 0; e++) {
        if (Pe[e] < 0 || Pe[e] >= P || Re[e] < 0 || Re[e] >= R || !ex_fits_p(S, e, Pe[e]) || !ex_fits_r(S, e, Pe[e], Re[e])) out = -1;
        else ex_put(S, e, Pe[e], Re[e]);
    }
    if (out == 0) out = S->soft;
    free(S->pc); free(S->ep); free(S->er); free(S->load); free(S->cnt); free(S->dcnt); free(S->exc); free(S->plist);
    free(S->pn); free(S->ppos); free(S->un); free(S->unpos); free(S);
    return out;
}

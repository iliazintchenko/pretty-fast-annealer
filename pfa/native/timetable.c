// Curriculum-based course timetabling (ITC2007 track 3): every lecture of a course takes a (period, room); the hard
// constraints (no two lectures of conflicting courses, same teacher or a shared curriculum, in one period; one lecture
// a room and period; a course's unavailable periods) hold in every state, a lecture that cannot be placed stays
// unassigned at a large weight (the partial form). The soft penalty is the room capacity (students over the seats),
// 5 per working day below a course's minimum, 2 per lecture of a curriculum with no neighbour of it in its day, and
// 1 per room of a course beyond its first. Placing and lifting a lecture update every count and the penalty, so a move
// is applied, priced by the energy it leaves and undone when refused. The walk anneals over the move of one lecture to
// a (period, room), a swap where that place is taken, and the Kempe chain between two periods (the lectures of both
// periods linked by conflicts swap periods, each into its old room when free, else the free room that costs least);
// insert-and-eject places the unassigned. A timed walk's move is directed (cb-ctt's kick with its swap, an import): the
// drawn period has at most one lecture in conflict with the moved one, which it swaps with, else the room is drawn
// among those of enough seats. When course and curriculum sets fit in words, the timed walk can also move two
// neighbouring lectures together, with their rooms. Each annealing cycle after the first starts from the walk's best; the fold
// starts it instead from that best with the other timetable's places for a drawn half of the courses on which the two
// differ. The walk, its cycles and the Kempe chain's swap are timetabling.c's. pfa_tt_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "timetabling.c"

#define TT_W 100000L   // the weight of an unassigned lecture

typedef struct {
    Tc c;                                // the walk (c.mix: the Kempe chain's share)
    int C, R, D, H, P, L, Q, T;          // courses, rooms, days, periods a day, periods, lectures, curricula, teachers
    const int *teacher, *nlec, *mwd, *stud, *cap;
    int *cq_off, *cq;                    // curricula of each course
    unsigned char *avail, *conf;         // C x P available; C x C conflicting (same course, teacher or curriculum)
    int *lc;                             // course of each lecture
    int *lp, *lr;                        // period and room of each lecture, -1 unassigned
    int *occ;                            // P x R: the lecture there or -1
    int *tp, *qp, *cd, *cr, *cdays, *crooms;   // T x P, Q x P, C x D, C x R counts; days and rooms of each course
    long soft;
    int directed;                        // the move's target: a period of at most one conflict, its holder's room
    int *adq_off, *adq;                  // each course's rooms of enough seats (all rooms when none has one)
    uint64_t *present, *busy;            // courses and curricula present in each period
    uint64_t *clash, *member;            // conflicting courses and curricula of each course
    int *at;                             // C x P: lecture of a present course
    int paired;                          // link the room's occupant as well, to keep each lecture in its room
} TT;

static inline long tt_energy(const TT *S) { return S->soft + TT_W * S->c.nun; }

// the soft penalty a lecture of c adds at (p, r) when placed now
static long tt_ins(const TT *S, int c, int p, int r) {
    long d = S->stud[c] > S->cap[r] ? S->stud[c] - S->cap[r] : 0;
    int day = p / S->H, s = p % S->H;
    if (S->cd[c * S->D + day] == 0 && S->cdays[c] < S->mwd[c]) d -= 5;
    if (S->cr[c * S->R + r] == 0 && S->crooms[c] >= 1) d += 1;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) {
        const int *q = S->qp + (long)S->cq[k] * S->P;
        int a = s > 0 && q[p - 1], b = s < S->H - 1 && q[p + 1];
        if (!a && !b) d += 2;
        if (a && !(s > 1 && q[p - 2])) d -= 2;
        if (b && !(s < S->H - 2 && q[p + 2])) d -= 2;
    }
    return d;
}

static inline int tt_fits(const TT *S, int c, int p, int r) {
    if (S->occ[p * S->R + r] >= 0 || !S->avail[c * S->P + p] || S->tp[S->teacher[c] * S->P + p]) return 0;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) if (S->qp[(long)S->cq[k] * S->P + p]) return 0;
    return 1;
}

static void tt_put(void *h, int l, int p, int r) {
    TT *S = h;
    int c = S->lc[l];
    S->soft += tt_ins(S, c, p, r);
    S->lp[l] = p; S->lr[l] = r; S->occ[p * S->R + r] = l;
    S->tp[S->teacher[c] * S->P + p]++;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) S->qp[(long)S->cq[k] * S->P + p]++;
    if (S->cd[c * S->D + p / S->H]++ == 0) S->cdays[c]++;
    if (S->cr[c * S->R + r]++ == 0) S->crooms[c]++;
    tc_unlist(&S->c, l);
    S->c.work += 4 + S->cq_off[c + 1] - S->cq_off[c];
}

static void tt_lift(void *h, int l) {
    TT *S = h;
    int c = S->lc[l], p = S->lp[l], r = S->lr[l];
    S->occ[p * S->R + r] = -1;
    S->tp[S->teacher[c] * S->P + p]--;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) S->qp[(long)S->cq[k] * S->P + p]--;
    if (--S->cd[c * S->D + p / S->H] == 0) S->cdays[c]--;
    if (--S->cr[c * S->R + r] == 0) S->crooms[c]--;
    S->lp[l] = -1; S->lr[l] = -1;
    S->soft -= tt_ins(S, c, p, r);
    tc_list(&S->c, l);
    S->c.work += 4 + S->cq_off[c + 1] - S->cq_off[c];
}

static void tt_keep(void *h) { TT *S = h; tc_keep(&S->c, S->c.nun == 0, tt_energy(S)); }

// the free room of period p that costs a lecture of c least (seats short, a new room for the course), from a random start
static int tt_room(TT *S, int c, int p) {
    int best = -1; long bd = 0;
    int r0 = rng_below(&S->c.rng, S->R);
    for (int k = 0; k < S->R; k++) {
        int r = (r0 + k) % S->R;
        if (S->occ[p * S->R + r] >= 0) continue;
        long d = (S->stud[c] > S->cap[r] ? S->stud[c] - S->cap[r] : 0) + (S->cr[c * S->R + r] == 0 && S->crooms[c] >= 1);
        if (best < 0 || d < bd) { best = r; bd = d; }
    }
    S->c.work += S->R;
    return best;
}

// the place of least soft cost among the feasible ones for lecture l (unassigned); 0 when there is none
static int tt_place(TT *S, int l) {
    int c = S->lc[l], bp = -1, br = -1; long bd = 0;
    for (int p = 0; p < S->P; p++)
        for (int r = 0; r < S->R; r++) {
            if (!tt_fits(S, c, p, r)) continue;
            long d = tt_ins(S, c, p, r) * 64 + rng_below(&S->c.rng, 64);
            if (bp < 0 || d < bd) { bp = p; br = r; bd = d; }
        }
    S->c.work += (long)S->P * S->R;
    if (bp < 0) return 0;
    tt_put(S, l, bp, br);
    return 1;
}

// insert-and-eject: an unassigned lecture into the place whose ejections (the occupant, the lectures of the period in
// conflict with it) are fewest, (lecture, period) pairs ejected tabu for a while; `iters` rounds, none left or the
// deadline (read every 64 rounds)
static void tt_eject(void *h, long iters) {
    TT *S = h;
    for (long it = 0; it < iters && S->c.nun > 0 && ((it & 63) || !tc_late()) && tc_fits(&S->c, S->c.most_round); it++) {
        int l = S->c.un[rng_below(&S->c.rng, S->c.nun)], c = S->lc[l];
        if (tt_place(S, l)) continue;
        int bp = -1, br = -1; long bd = 0;
        for (int p = 0; p < S->P; p++) {
            if (!S->avail[c * S->P + p] || S->c.tabu[(long)l * S->P + p] > S->c.moves) continue;
            int nc = 0;
            for (int r = 0; r < S->R; r++) { int o = S->occ[p * S->R + r]; if (o >= 0 && S->conf[c * S->C + S->lc[o]]) nc++; }
            for (int r = 0; r < S->R; r++) {
                int o = S->occ[p * S->R + r];
                long d = (nc + (o >= 0 && !S->conf[c * S->C + S->lc[o]])) * 64L + rng_below(&S->c.rng, 64);
                if (bp < 0 || d < bd) { bp = p; br = r; bd = d; }
            }
            S->c.work += 2 * S->R;
        }
        S->c.moves++;
        if (bp < 0) continue;
        for (int r = 0; r < S->R; r++) {
            int o = S->occ[bp * S->R + r];
            if (o >= 0 && (r == br || S->conf[c * S->C + S->lc[o]])) {
                tt_lift(S, o);
                S->c.tabu[(long)o * S->P + bp] = S->c.moves + 10 + rng_below(&S->c.rng, 10);
            }
        }
        tt_put(S, l, bp, br);
    }
}

// With a word each for courses and curricula, maintain period conflicts and price
// a kick before applying it (cb-ctt). Each curriculum occurs at most once per period.
static inline void tt_index(TT *S, int l, int p) {
    int c = S->lc[l];
    S->present[p] ^= UINT64_C(1) << c;
    S->busy[p] ^= S->member[c];
    S->at[c * S->P + p] = l;
}

static void tt_add(void *h, int l, int p, int r) { tt_put(h, l, p, r); tt_index(h, l, p); }
static void tt_remove(void *h, int l) { TT *S = h; tt_index(S, l, S->lp[l]); tt_lift(S, l); }

// Isolations added by curricula m at p. Omit their old slot when checking
// the neighbours and their neighbours, including moves within the same day.
static inline int tt_isolated(const TT *S, uint64_t m, int p, int other) {
    int h = p % S->H;
    uint64_t a = h && p - 1 != other ? S->busy[p - 1] & m : 0;
    uint64_t b = h + 1 < S->H && p + 1 != other ? S->busy[p + 1] & m : 0;
    return __builtin_popcountll(m & ~(a | b))
         - __builtin_popcountll(h > 1 && p - 2 != other ? a & ~S->busy[p - 2] : a)
         - __builtin_popcountll(h + 2 < S->H && p + 2 != other ? b & ~S->busy[p + 2] : b);
}

// Cost of moving a lecture, excluding curricula shared with its swap partner.
static inline long tt_delta(const TT *S, int c, int p, int r, int q, int s, uint64_t shared) {
    int R = S->R, D = S->D, a = p / S->H, b = q / S->H;
    long d = 0;
    if (r != s) {
        d = (S->cr[c * R + s] == 0) - (S->cr[c * R + r] == 1);
        if (S->stud[c] > S->cap[s]) d += S->stud[c] - S->cap[s];
        if (S->stud[c] > S->cap[r]) d -= S->stud[c] - S->cap[r];
    }
    if (a != b) {
        int lost = S->cd[c * D + a] == 1;
        if (S->cdays[c] - lost < S->mwd[c]) d += 5 * (lost - (S->cd[c * D + b] == 0));
    }
    uint64_t m = S->member[c] & ~shared;
    if (m && q != p) d += 2 * (tt_isolated(S, m, q, p) - tt_isolated(S, m, p, q));
    return d;
}

// Price a directed swap before touching the timetable. The only possible
// blocker in the target period must itself be the swap partner.
static void tt_direct(void *h) {
    TT *S = h;
    int l = rng_below(&S->c.rng, S->L), c = S->lc[l], p = S->lp[l], r = S->lr[l];
    int q = rng_below(&S->c.rng, S->P);
    if (!S->avail[c * S->P + q]) return;
    uint64_t block = p == q ? 0 : S->present[q] & S->clash[c];
    if ((block & (block - 1)) || (block & (UINT64_C(1) << c))) return;
    int s;
    if (block) s = S->lr[S->at[__builtin_ctzll(block) * S->P + q]];
    else if (rng_below(&S->c.rng, 5) == 0) s = r;   // try to keep the room even when swapping
    else s = S->adq[S->adq_off[c] + rng_below(&S->c.rng, S->adq_off[c + 1] - S->adq_off[c])];
    int x = S->occ[q * S->R + s];
    if (x == l) return;
    long d;
    if (x < 0) d = tt_delta(S, c, p, r, q, s, 0);
    else {
        int y = S->lc[x];
        if (!S->avail[y * S->P + p] || (p != q && (S->present[p] & S->clash[y] & ~(UINT64_C(1) << c)))) return;
        d = tt_delta(S, c, p, r, q, s, S->member[y]) + tt_delta(S, y, q, s, p, r, S->member[c]);
    }
    if (!tc_accept(&S->c, d)) return;
    tt_remove(S, l);
    if (x >= 0) tt_remove(S, x);
    tt_add(S, l, q, s);
    if (x >= 0) tt_add(S, x, p, r);
    S->c.accepted++;
    tt_keep(S);
}

// one lecture to a drawn (period, room), swapped with the lecture there; an unassigned one placed where it fits
static void tt_move(void *h) {
    TT *S = h;
    int l = rng_below(&S->c.rng, S->L), c = S->lc[l];
    int p2 = rng_below(&S->c.rng, S->P), r2 = rng_below(&S->c.rng, S->R);
    long e0 = tt_energy(S);
    S->c.nlog = 0;
    if (S->lp[l] < 0) {
        if (!tt_fits(S, c, p2, r2)) return;
        tc_put_log(&S->c, l, p2, r2);
    } else {
        if (S->directed) {   // p2 with one lecture in conflict: its room; with none: a room of enough seats
            int nc = 0, rx = -1;
            for (int r = 0; r < S->R && nc < 2; r++) {
                int o = S->occ[p2 * S->R + r];
                if (o >= 0 && o != l && S->conf[c * S->C + S->lc[o]]) { nc++; rx = r; }
            }
            S->c.work += S->R;
            if (nc > 1) return;
            r2 = nc ? rx : S->adq[S->adq_off[c] + rng_below(&S->c.rng, S->adq_off[c + 1] - S->adq_off[c])];
        }
        int p = S->lp[l], r = S->lr[l], o = S->occ[p2 * S->R + r2];
        if (o == l || (o >= 0 && S->lc[o] == c)) return;
        tc_lift_log(&S->c, l);
        if (o >= 0) tc_lift_log(&S->c, o);
        if (!tt_fits(S, c, p2, r2)) { tc_undo(&S->c); return; }
        tc_put_log(&S->c, l, p2, r2);
        if (o >= 0) {
            if (!tt_fits(S, S->lc[o], p, r)) { tc_undo(&S->c); return; }
            tc_put_log(&S->c, o, p, r);
        }
    }
    if (tc_accept(&S->c, tt_energy(S) - e0)) { S->c.accepted++; tt_keep(S); }
    else tc_undo(&S->c);
}

// the lectures of period p in conflict with x onto the chain's side
static void tt_links(void *h, int x, int p, int side) {
    TT *S = h;
    int c = S->lc[x];
    for (int r = 0; r < S->R; r++) { int o = S->occ[p * S->R + r]; if (o >= 0 && S->conf[c * S->C + S->lc[o]]) tc_mark(&S->c, o, side); }
    S->c.work += S->R;
}

static void tt_conflicts(void *h, int x, int p, int side) {
    TT *S = h;
    if (S->paired) {
        int y = S->occ[p * S->R + S->lr[x]];
        if (y >= 0) tc_mark(&S->c, y, side);
    }
    for (uint64_t m = S->present[p] & S->clash[S->lc[x]]; m; m &= m - 1) {
        tc_mark(&S->c, S->at[__builtin_ctzll(m) * S->P + p], side);
        S->c.work++;
    }
}

// Exchange periods on one chain without pricing yet. The room links ensure
// that all the destination rooms have been freed once both sides are lifted.
static int tt_shift(TT *S, int l, int q) {
    Tc *W = &S->c;
    int p = S->lp[l], start = W->nlog;
    tc_mark(W, l, 0);
    tc_chain(W, p, q);
    for (int i = 0; i < W->na; i++) tc_lift_log(W, W->A[i]);
    for (int i = 0; i < W->nb; i++) tc_lift_log(W, W->B[i]);
    tc_unmark(W);
    int end = W->nlog;
    for (int i = start; i < end; i++) {
        int x = W->ol[i], to = W->op[i] == p ? q : p;
        if (!S->avail[S->lc[x] * S->P + to]) return 0;
        tc_put_log(W, x, to, W->or_[i]);
    }
    return 1;
}

static int tt_neighbour(TT *S, int p) {
    int h = p % S->H;
    return !h || (h + 1 < S->H && rng_below(&S->c.rng, 2)) ? p + 1 : p - 1;
}

// A move of either lecture alone can isolate both. Move a neighbouring pair
// to two adjacent slots, pricing the two disjoint chains as a single move.
static void tt_pair(TT *S, int l, int q) {
    int p = S->lp[l], a = tt_neighbour(S, p), b = tt_neighbour(S, q);
    if (a == q || b == p || a == b) return;
    uint64_t m = S->present[a] & S->clash[S->lc[l]];
    if (!m) return;
    int k = rng_below(&S->c.rng, __builtin_popcountll(m));
    while (k--) m &= m - 1;
    int x = S->at[__builtin_ctzll(m) * S->P + a];
    if (!S->avail[S->lc[x] * S->P + b]) return;
    long e = S->soft;
    S->paired = 1;
    S->c.nlog = 0;
    if (tt_shift(S, l, q) && tt_shift(S, x, b) && tc_accept(&S->c, S->soft - e)) {
        S->c.accepted++;
        tt_keep(S);
    } else tc_undo(&S->c);
    S->paired = 0;
}

// x into period p: its old room r when free, else the free room that costs least
static int tt_home(void *h, int x, int p, int r) {
    TT *S = h;
    if (S->occ[p * S->R + r] >= 0) r = tt_room(S, S->lc[x], p);
    return r < 0 || !tt_fits(S, S->lc[x], p, r) ? -1 : r;
}

// the Kempe chain of a drawn lecture between its period and another, swapped when every lecture may take its new
// period and both periods have the rooms
static void tt_kempe(void *h) {
    TT *S = h;
    int l = rng_below(&S->c.rng, S->L);
    if (S->lp[l] < 0) return;
    int p1 = S->lp[l], p2 = rng_below(&S->c.rng, S->P - 1);
    if (p2 >= p1) p2++;
    if (S->present) {
        int c = S->lc[l];
        if (!S->avail[c * S->P + p2]) return;
        if (S->H > 1 && rng_below(&S->c.rng, 2)) { tt_pair(S, l, p2); return; }
        if ((S->present[p2] & (UINT64_C(1) << c)) && S->lr[l] == S->lr[S->at[c * S->P + p2]]) return;
    }
    tc_mark(&S->c, l, 0);
    tc_chain(&S->c, p1, p2);
    int na = S->c.na, nb = S->c.nb, R = S->R, ok = 1;
    for (int i = 0; i < na && ok; i++) ok = S->avail[S->lc[S->c.A[i]] * S->P + p2];
    for (int i = 0; i < nb && ok; i++) ok = S->avail[S->lc[S->c.B[i]] * S->P + p1];
    int n1 = 0, n2 = 0;
    for (int r = 0; r < R; r++) { n1 += S->occ[p1 * R + r] >= 0; n2 += S->occ[p2 * R + r] >= 0; }
    if (ok && n1 - na + nb <= R && n2 - nb + na <= R) tc_swap(&S->c, p1, p2);
    tc_unmark(&S->c);
}

static void tt_set(TT *S, const int *P, const int *R) {   // the timetable becomes (P, R); places that do not fit stay unassigned
    for (int l = 0; l < S->L; l++) if (S->lp[l] >= 0) tt_lift(S, l);
    for (int l = 0; l < S->L; l++) if (P[l] >= 0 && tt_fits(S, S->lc[l], P[l], R[l])) tt_put(S, l, P[l], R[l]);
}

static void tt_restore(void *h) { TT *S = h; tt_set(S, S->c.bp, S->c.br); }
static double tt_search(void *h) { return tt_energy(h); }
static long tt_book(void *h) { return tt_energy(h); }

// the fold: a drawn half of the courses whose periods differ between the walk's timetable and (fp, fr) take the
// other's places (lectures in the way lifted), the lifted placed again by insert-and-eject
static void tt_cross(void *h) {
    TT *S = h;
    const int *P = S->c.fp, *R = S->c.fr;
    int *cs = malloc(sizeof(int) * S->C), nc = 0;
    for (int c = 0, l = 0; c < S->C; l += S->nlec[c], c++) {
        int diff = 0;
        for (int k = 0; k < S->nlec[c] && !diff; k++) {
            int f = 0;
            for (int j = 0; j < S->nlec[c]; j++) f |= P[l + j] == S->lp[l + k];
            diff = !f;
        }
        if (diff && rng_below(&S->c.rng, 2)) cs[nc++] = c;
    }
    int *first = malloc(sizeof(int) * (S->C + 1));
    first[0] = 0;
    for (int c = 0; c < S->C; c++) first[c + 1] = first[c] + S->nlec[c];
    for (int i = 0; i < nc; i++) for (int l = first[cs[i]]; l < first[cs[i] + 1]; l++) if (S->lp[l] >= 0) tt_lift(S, l);
    for (int i = 0; i < nc; i++)
        for (int l = first[cs[i]]; l < first[cs[i] + 1]; l++) {
            int p = P[l], r = R[l], c = S->lc[l];
            if (p < 0) continue;
            int o = S->occ[p * S->R + r];
            if (o >= 0) tt_lift(S, o);
            for (int rr = 0; rr < S->R; rr++) { int x = S->occ[p * S->R + rr]; if (x >= 0 && S->conf[c * S->C + S->lc[x]]) tt_lift(S, x); }
            if (tt_fits(S, c, p, r)) tt_put(S, l, p, r);
        }
    free(cs); free(first);
    S->c.work += S->L;
}

// the walk's structures, every lecture unassigned
static TT *tt_alloc(int C, int R, int D, int H, int Q, const int *teacher, const int *nlec, const int *mwd, const int *stud,
                    const int *cap, const int *q_off, const int *q_courses, const unsigned char *avail, uint64_t seed,
                    double T0, double T1, double TR, double kempe, long cycle) {
    TT *S = calloc(1, sizeof(TT));
    S->C = C; S->R = R; S->D = D; S->H = H; S->P = D * H; S->Q = Q;
    S->teacher = teacher; S->nlec = nlec; S->mwd = mwd; S->stud = stud; S->cap = cap;
    int T = 0, L = 0, P = S->P;
    for (int c = 0; c < C; c++) { if (teacher[c] + 1 > T) T = teacher[c] + 1; L += nlec[c]; }
    S->T = T; S->L = L;
    tc_init(&S->c, L, 1, seed, T0, T1, TR, kempe, cycle);
    S->c.put = tt_put; S->c.lift = tt_lift; S->c.keep = tt_keep; S->c.restore = tt_restore; S->c.cross = tt_cross;
    S->c.eject = tt_eject; S->c.move = tt_move; S->c.move2 = tt_kempe; S->c.links = tt_links; S->c.search = tt_search;
    S->c.home = tt_home; S->c.book = tt_book;
    S->cq_off = calloc(C + 1, sizeof(int)); S->cq = malloc(sizeof(int) * (q_off[Q] + 1));
    for (int i = 0; i < q_off[Q]; i++) S->cq_off[q_courses[i] + 1]++;
    for (int c = 0; c < C; c++) S->cq_off[c + 1] += S->cq_off[c];
    int *fill = calloc(C, sizeof(int));
    for (int q = 0; q < Q; q++) for (int i = q_off[q]; i < q_off[q + 1]; i++) { int c = q_courses[i]; S->cq[S->cq_off[c] + fill[c]++] = q; }
    free(fill);
    S->avail = malloc((long)C * P); memcpy(S->avail, avail, (long)C * P);
    S->conf = calloc((long)C * C, 1);
    for (int a = 0; a < C; a++) for (int b = 0; b < C; b++) S->conf[a * C + b] = a == b || teacher[a] == teacher[b];
    for (int q = 0; q < Q; q++)
        for (int i = q_off[q]; i < q_off[q + 1]; i++) for (int j = q_off[q]; j < q_off[q + 1]; j++) S->conf[q_courses[i] * C + q_courses[j]] = 1;
    S->adq_off = calloc(C + 1, sizeof(int)); S->adq = malloc(sizeof(int) * (long)C * R);
    for (int c = 0; c < C; c++) {
        int n = 0;
        for (int r = 0; r < R; r++) if (cap[r] >= stud[c]) S->adq[S->adq_off[c] + n++] = r;
        if (!n) for (int r = 0; r < R; r++) S->adq[S->adq_off[c] + n++] = r;
        S->adq_off[c + 1] = S->adq_off[c] + n;
    }
    S->lc = malloc(sizeof(int) * L);
    for (int c = 0, l = 0; c < C; c++) for (int k = 0; k < nlec[c]; k++) S->lc[l++] = c;
    S->lp = malloc(sizeof(int) * L); S->lr = malloc(sizeof(int) * L);
    S->occ = malloc(sizeof(int) * P * R);
    for (int i = 0; i < P * R; i++) S->occ[i] = -1;
    S->tp = calloc((long)T * P, sizeof(int)); S->qp = calloc((long)(Q + 1) * P, sizeof(int));
    S->cd = calloc((long)C * D, sizeof(int)); S->cr = calloc((long)C * R, sizeof(int));
    S->cdays = calloc(C, sizeof(int)); S->crooms = calloc(C, sizeof(int));
    tc_items(&S->c, L, S->lp, S->lr, P);
    // the most work of a unit (tc_fits): a put or lift is 4 plus the course's curricula, at most U; a move logs at
    // most 4 of them and undoes them; a Kempe chain links at most R lectures of each period (R each) and its swap
    // lifts, homes (R each), puts and undoes them; a round of insert-and-eject prices every place twice and lifts up
    // to R; the restore lifts and puts every lecture; the cross lifts at most every lecture and each it puts
    long U = 0;
    for (int c = 0; c < C; c++) if (4L + S->cq_off[c + 1] - S->cq_off[c] > U) U = 4L + S->cq_off[c + 1] - S->cq_off[c];
    S->c.most_move = 8 * U > 4L * R * R + 8L * R * U ? 8 * U : 4L * R * R + 8L * R * U;
    S->c.most_round = 3L * P * R + (R + 1L) * U;
    S->c.most_restore = 2L * L * U;
    S->c.most_cross = 3L * L * U + L;
    // minimum working days counted from zero days: 5 per day short
    for (int c = 0; c < C; c++) S->soft += 5L * mwd[c];
    return S;
}

void *pfa_tt_new(int C, int R, int D, int H, int Q, const int *teacher, const int *nlec, const int *mwd, const int *stud,
                 const int *cap, const int *q_off, const int *q_courses, const unsigned char *avail, uint64_t seed,
                 double T0, double T1, double TR, double kempe, long cycle) {
    TT *S = tt_alloc(C, R, D, H, Q, teacher, nlec, mwd, stud, cap, q_off, q_courses, avail, seed, T0, T1, TR, kempe, cycle);
    const int P = S->P, L = S->L;
    // the greedy start: the lecture with the fewest feasible periods first, at its place of least cost (to the deadline)
    while (S->c.nun > 0 && !tc_late()) {
        int bl = -1, bf = 0;
        for (int i = 0; i < S->c.nun; i++) {
            int l = S->c.un[i], c = S->lc[l], f = 0;
            for (int p = 0; p < P; p++) {
                if (!S->avail[c * P + p] || S->tp[teacher[c] * P + p]) continue;
                int ok = 1;
                for (int k = S->cq_off[c]; k < S->cq_off[c + 1] && ok; k++) ok = !S->qp[(long)S->cq[k] * P + p];
                if (!ok) continue;
                for (int r = 0; r < R; r++) if (S->occ[p * R + r] < 0) { f++; break; }
            }
            if (f == 0) continue;
            f = f * 1024 + rng_below(&S->c.rng, 1024);
            if (bl < 0 || f < bf) { bl = l; bf = f; }
        }
        S->c.work += (long)S->c.nun * P;
        if (bl < 0) break;   // no lecture left fits anywhere: insert-and-eject places them
        tt_place(S, bl);
    }
    S->c.partial = 1; S->c.beste = LONG_MAX;
    tt_eject(S, 200L * L);
    tt_keep(S);
    return S;
}

void pfa_tt_free(void *h) {
    TT *S = h;
    free(S->cq_off); free(S->cq); free(S->adq_off); free(S->adq); free(S->avail); free(S->conf); free(S->lc);
    free(S->lp); free(S->lr); free(S->occ);
    free(S->present); free(S->busy); free(S->clash); free(S->member); free(S->at);
    free(S->tp); free(S->qp); free(S->cd); free(S->cr); free(S->cdays); free(S->crooms);
    tc_free(&S->c); free(S);
}

// the walk's API (timetabling.c): books (the seventh: the energy now), the best timetable into P, R (lecture order:
// course by course) and its energy, a slice, the fold with another timetable
long pfa_tt_work(void *h) { return ((Tc *)h)->work; }
void pfa_tt_books(void *h, int64_t *out) { tc_books(h, out); }
long pfa_tt_best(void *h, int *P, int *R) { return tc_best(h, P, R); }
long pfa_tt_slice(void *h, long left) { return tc_slice(h, left); }
// the walk timed (one cycle cooling as the process CPU goes from t0 to t1) and its move directed
void pfa_tt_clock(void *h, double t0, double t1) {
    TT *S = h;
    tc_clock(h, t0, t1);
    S->directed = 1;
    if (S->C > 64 || S->Q > 64 || S->c.nun) return;
    S->present = calloc(S->P, sizeof(uint64_t)); S->busy = calloc(S->P, sizeof(uint64_t));
    S->clash = calloc(S->C, sizeof(uint64_t)); S->member = calloc(S->C, sizeof(uint64_t));
    S->at = malloc(sizeof(int) * (long)S->C * S->P);
    for (int c = 0; c < S->C; c++) {
        for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) S->member[c] |= UINT64_C(1) << S->cq[k];
        for (int j = 0; j < S->C; j++) if (S->conf[c * S->C + j]) S->clash[c] |= UINT64_C(1) << j;
    }
    for (int l = 0; l < S->L; l++) tt_index(S, l, S->lp[l]);
    S->c.put = tt_add; S->c.lift = tt_remove; S->c.links = tt_conflicts; S->c.move = tt_direct;
    S->c.most_move *= 2;   // two chains, including undo
}
int pfa_tt_fold(void *h, const int *P, const int *R, long left) { return tc_fold(h, P, R, left); }

// the soft penalty of a complete timetable, -1 when a lecture has no place or a hard constraint fails
long pfa_tt_check(int C, int R, int D, int H, int Q, const int *teacher, const int *nlec, const int *mwd, const int *stud,
                  const int *cap, const int *q_off, const int *q_courses, const unsigned char *avail, const int *P, const int *Rm) {
    TT *S = tt_alloc(C, R, D, H, Q, teacher, nlec, mwd, stud, cap, q_off, q_courses, avail, 1, 1, 1, 1, 0, 1);
    long e = 0;
    for (int l = 0; l < S->L && e == 0; l++) {
        if (P[l] < 0 || P[l] >= S->P || Rm[l] < 0 || Rm[l] >= R || !tt_fits(S, S->lc[l], P[l], Rm[l])) e = -1;
        else tt_put(S, l, P[l], Rm[l]);
    }
    if (e == 0) e = S->soft;
    pfa_tt_free(S);
    return e;
}

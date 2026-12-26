// Curriculum-based course timetabling (ITC2007 track 3): every lecture of a course takes a (period, room); the hard
// constraints (no two lectures of conflicting courses, same teacher or a shared curriculum, in one period; one lecture
// a room and period; a course's unavailable periods) hold in every state, a lecture that cannot be placed stays
// unassigned at a large weight (the partial form). The soft penalty is the room capacity (students over the seats),
// 5 per working day below a course's minimum, 2 per lecture of a curriculum with no neighbour of it in its day, and
// 1 per room of a course beyond its first. Placing and lifting a lecture update the counts and penalty.
// The walk anneals over the move of one lecture to
// a (period, room), a swap where that place is taken, and the Kempe chain between two periods (the lectures of both
// periods linked by conflicts swap periods, each into its old room when free, else the free room that costs least);
// insert-and-eject places the unassigned. The timed walk prices whole exchanges before releasing the rooms.
// It can also move two neighbouring lectures together, with their rooms.
// Each annealing cycle after the first starts from the walk's best; the fold
// starts it instead from that best with the other timetable's places for a drawn half of the courses on which the two
// differ. The walk, its cycles and the Kempe chain's swap are timetabling.c's. uhps_tt_*().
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
    unsigned char *avail;                // C x P available
    int *lc, *first;                     // course of each lecture and lecture offsets
    int *lp, *lr;                        // period and room of each lecture, -1 unassigned
    int *occ;                            // P x R: the lecture there or -1
    int *tp, *qp;                        // T x P, Q x P: unique lecture plus one, zero when free
    int *cd, *cr, *cdays, *crooms;       // C x D, C x R counts; days and rooms of each course
    long soft;
    int *adq_off, *adq;                  // each course's rooms of enough seats (all rooms when none has one)
    int paired;                          // link the room's occupant as well, to keep each lecture in its room
    long timed_move;                     // covers the second chain and room exchanges
} TT;

static inline long tt_energy(const TT *S) { return S->soft + TT_W * S->c.nun; }

// Isolations added by occupying p. During a relocation the other slot is vacant.
static inline int tt_isolated(const int *q, int p, int s, int H, int other) {
    int a = s && p - 1 != other && q[p - 1], b = s + 1 < H && p + 1 != other && q[p + 1];
    return (!a && !b) - (a && (s == 1 || p - 2 == other || !q[p - 2]))
                      - (b && (s == H - 2 || p + 2 == other || !q[p + 2]));
}

// the soft penalty a lecture of c adds at (p, r) when placed now
static long tt_ins(const TT *S, int c, int p, int r) {
    long d = S->stud[c] > S->cap[r] ? S->stud[c] - S->cap[r] : 0;
    int day = p / S->H, s = p % S->H;
    if (S->cd[c * S->D + day] == 0 && S->cdays[c] < S->mwd[c]) d -= 5;
    if (S->cr[c * S->R + r] == 0 && S->crooms[c] >= 1) d += 1;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) {
        const int *q = S->qp + (long)S->cq[k] * S->P;
        d += 2 * tt_isolated(q, p, s, S->H, -1);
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
    S->tp[S->teacher[c] * S->P + p] = l + 1;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) S->qp[(long)S->cq[k] * S->P + p] = l + 1;
    if (S->cd[c * S->D + p / S->H]++ == 0) S->cdays[c]++;
    if (S->cr[c * S->R + r]++ == 0) S->crooms[c]++;
    tc_unlist(&S->c, l);
    S->c.work += 4 + S->cq_off[c + 1] - S->cq_off[c];
}

static void tt_lift(void *h, int l) {
    TT *S = h;
    int c = S->lc[l], p = S->lp[l], r = S->lr[l];
    S->occ[p * S->R + r] = -1;
    S->tp[S->teacher[c] * S->P + p] = 0;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) S->qp[(long)S->cq[k] * S->P + p] = 0;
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
    Choice best = CHOICE_EMPTY;
    int r0 = rng_below(&S->c.rng, S->R);
    for (int k = 0; k < S->R; k++) {
        int r = (r0 + k) % S->R;
        if (S->occ[p * S->R + r] >= 0) continue;
        long d = (S->stud[c] > S->cap[r] ? S->stud[c] - S->cap[r] : 0) + (S->cr[c * S->R + r] == 0 && S->crooms[c] >= 1);
        choice_rank(&best, r, 0, d);
    }
    S->c.work += S->R;
    return best.value;
}

static void tt_conflicts(void *h, int x, int p, int side);

// First try a free place, then the fewest displacements outside tabu.
static void tt_places(void *h, int l, int eject, Choice *best) {
    TT *S = h;
    int c = S->lc[l];
    for (int p = 0; p < S->P; p++) {
        if (eject) {
            if (!S->avail[c * S->P + p] || S->c.tabu[(long)l * S->P + p] > S->c.moves) continue;
            tt_conflicts(S, l, p, 0);
        }
        for (int r = 0; r < S->R; r++) {
            int o = S->occ[p * S->R + r];
            if (!eject && !tt_fits(S, c, p, r)) continue;
            long d = eject ? S->c.na + (o >= 0 && !S->c.inA[o]) : tt_ins(S, c, p, r);
            choice_rank(best, p, r, d * 64 + rng_below(&S->c.rng, 64));
        }
        if (eject) tc_unmark(&S->c);
        S->c.work += S->R;
    }
    S->c.moves += eject;
}

static void tt_clear(TT *S, int l, int p, int r, int tabu) {
    tt_conflicts(S, l, p, 0);
    int x = S->occ[p * S->R + r];
    if (x >= 0) tc_mark(&S->c, x, 0);
    for (int k = 0; k < S->c.na; k++) {
        int o = S->c.A[k];
        tt_lift(S, o);
        if (tabu) S->c.tabu[(long)o * S->P + p] = S->c.moves + 10 + rng_below(&S->c.rng, 10);
    }
    tc_unmark(&S->c);
}

static void tt_take(void *h, int l, Choice b) {
    if (b.pass) tt_clear(h, l, b.value, b.detail, 1);
    tt_put(h, l, b.value, b.detail);
}

static void tt_eject(void *h, long iters) {
    Tc *W = h;
    tc_repair(W, iters, W->most_round, NULL, 1, NULL, 0, 2, tt_places, tt_take);
}

// Each teacher and curriculum has at most one occupant. Count a lecture
// blocking through several resources only once. A second rules out a swap.
static inline int tt_block(const TT *S, int c, int p) {
    int x = S->tp[S->teacher[c] * S->P + p];
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) {
        int y = S->qp[(long)S->cq[k] * S->P + p];
        if (y && x && y != x) return -2;
        if (y) x = y;
    }
    return x - 1;
}

// Cost of moving a lecture, excluding curricula shared with its swap partner.
static inline long tt_delta(const TT *S, int c, int p, int r, int q, int s, int partner) {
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
    if (p != q) for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) {
        const int *row = S->qp + (long)S->cq[k] * S->P;
        if (partner >= 0 && row[q] == partner + 1) continue;
        d += 2 * (tt_isolated(row, q, q % S->H, S->H, p) - tt_isolated(row, p, p % S->H, S->H, q));
    }
    return d;
}

// A work-limited walk draws a single room. In a timed walk a unique
// blocker forces its room, else try keeping the room or sample adequate
// rooms. Rank only complete exchanges.
static int tt_prices(void *h, int l, int q) {
    TcKick *k = h;
    TT *S = (TT *)k->w;
    int c = S->lc[l], p = S->lp[l], r = S->lr[l];
    int fixed = S->c.clk1 > 0 ? -1 : rng_below(&S->c.rng, S->R);
    if (!S->avail[c * S->P + q]) return RUIN_SKIP;
    int x = p == q ? -1 : tt_block(S, c, q);
    if (x == -2 || (x >= 0 && (p < 0 || S->lc[x] == c))) return RUIN_SKIP;
    if (x >= 0) {
        if (fixed >= 0 && fixed != S->lr[x]) return RUIN_SKIP;
        fixed = S->lr[x];
    } else if (fixed < 0 && r >= 0 && !rng_below(&S->c.rng, 5)) fixed = r;
    int start = S->adq_off[c], n = S->adq_off[c + 1] - start;
    for (int j = 0; j < (fixed >= 0 || n == 1 ? 1 : 2); j++) {
        int s = fixed >= 0 ? fixed : S->adq[start + rng_below(&S->c.rng, n)];
        int o = S->occ[q * S->R + s];
        if (o == l || (p < 0 && o >= 0) || s == k->place.value) continue;
        long d = 0;
        if (o >= 0) {
            int y = S->lc[o];
            if (q != p) {
                if (!S->avail[y * S->P + p]) continue;
                int z = tt_block(S, y, p);
                if (z != -1 && z != l) continue;
            }
            d = tt_delta(S, y, q, s, p, r, l);
        }
        d += p < 0 ? tt_ins(S, c, q, s) - TT_W : tt_delta(S, c, p, r, q, s, o);
        choice_rank(&k->place, s, o, d);
    }
    return k->place.value < 0 ? RUIN_SKIP : l;
}

static void tt_direct(void *h) {
    TT *S = h;
    tc_kick(&S->c, S->P, tt_prices);
}

static void tt_conflicts(void *h, int x, int p, int side) {
    TT *S = h;
    if (S->paired) {
        int y = S->occ[p * S->R + S->lr[x]];
        if (y >= 0) tc_mark(&S->c, y, side);
    }
    int c = S->lc[x], t = S->tp[S->teacher[c] * S->P + p];
    if (t) tc_mark(&S->c, t - 1, side);
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) {
        int y = S->qp[(long)S->cq[k] * S->P + p];
        if (y) tc_mark(&S->c, y - 1, side);
    }
    S->c.work += 1 + S->cq_off[c + 1] - S->cq_off[c];
}

static int tt_allowed(TT *S, int p, int q) {
    for (int i = 0; i < S->c.na; i++) if (!S->avail[S->lc[S->c.A[i]] * S->P + q]) return 0;
    for (int i = 0; i < S->c.nb; i++) if (!S->avail[S->lc[S->c.B[i]] * S->P + p]) return 0;
    return 1;
}

static int tt_shift(TT *S, int l, int q) {
    Tc *W = &S->c;
    int p = S->lp[l];
    tc_mark(W, l, 0);
    tc_chain(W, p, q);
    int ok = tt_allowed(S, p, q) && tc_shift(W, p, q, 0);
    tc_unmark(W);
    return ok;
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
    tt_conflicts(S, l, a, 0);
    if (!S->c.na) return;
    int x = S->c.A[rng_below(&S->c.rng, S->c.na)];
    tc_unmark(&S->c);
    if (!S->avail[S->lc[x] * S->P + b]) return;
    long e = S->soft;
    S->paired = 1;
    S->c.nlog = 0;
    if (tt_shift(S, l, q) && tt_shift(S, x, b)) tc_offer(&S->c, S->soft - e);
    else tc_undo(&S->c);
    S->paired = 0;
}

// x into period p: its old room r when free, else the free room that costs least
static int tt_home(void *h, int x, int p, int r) {
    TT *S = h;
    if (S->paired) return r;
    if (S->occ[p * S->R + r] >= 0) r = tt_room(S, S->lc[x], p);
    return r < 0 || !tt_fits(S, S->lc[x], p, r) ? -1 : r;
}

// Change rooms without splitting a course's lectures in the same room.
// A displaced lecture brings its whole group to the other side of the chain.
static void tt_room_group(TT *S, int l, int side) {
    int c = S->lc[l];
    for (int x = S->first[c]; x < S->first[c + 1]; x++)
        if (S->lr[x] == S->lr[l]) tc_mark(&S->c, x, side);
    S->c.work += S->nlec[c];
}
static void tt_room_links(void *h, int l, int r, int side) {
    TT *S = h;
    int x = S->occ[S->lp[l] * S->R + r];
    if (x >= 0 && !(side ? S->c.inB : S->c.inA)[x]) tt_room_group(S, x, side);
}
static void tt_rooms(TT *S, int l) {
    Tc *W = &S->c;
    int c = S->lc[l], r = S->lr[l], s = S->lr[S->first[c] + rng_below(&W->rng, S->nlec[c])];
    if (s < 0 || r == s) return;
    W->links = tt_room_links;
    tt_room_group(S, l, 0);
    tc_chain(W, r, s);
    long e = S->soft;
    W->nlog = 0;
    tc_shift(W, r, s, 1);
    tc_offer(W, S->soft - e);
    tc_unmark(W);
    W->links = tt_conflicts;
}

// the Kempe chain of a drawn lecture between its period and another, swapped when every lecture may take its new
// period and both periods have the rooms
static void tt_kempe(void *h) {
    TT *S = h;
    int l = rng_below(&S->c.rng, S->L);
    if (S->lp[l] < 0) return;
    int p1 = S->lp[l], p2 = rng_below(&S->c.rng, S->P - 1);
    if (p2 >= p1) p2++;
    if (S->c.clk1 > 0) {
        int c = S->lc[l];
        if (S->crooms[c] > 1 && !rng_below(&S->c.rng, 8)) { tt_rooms(S, l); return; }
        if (!S->avail[c * S->P + p2]) return;
        if (S->H > 1 && !rng_below(&S->c.rng, 4)) { tt_pair(S, l, p2); return; }
        int o = S->occ[p2 * S->R + S->lr[l]];
        if (o >= 0 && S->lc[o] == c) return;
    }
    tc_mark(&S->c, l, 0);
    tc_chain(&S->c, p1, p2);
    int na = S->c.na, nb = S->c.nb, R = S->R, ok = tt_allowed(S, p1, p2);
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
    const int *first = S->first;
    for (int i = 0; i < nc; i++) for (int l = first[cs[i]]; l < first[cs[i] + 1]; l++) if (S->lp[l] >= 0) tt_lift(S, l);
    for (int i = 0; i < nc; i++)
        for (int l = first[cs[i]]; l < first[cs[i] + 1]; l++) {
            int p = P[l], r = R[l], c = S->lc[l];
            if (p < 0) continue;
            tt_clear(S, l, p, r, 0);
            if (tt_fits(S, c, p, r)) tt_put(S, l, p, r);
        }
    free(cs);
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
    S->c.eject = tt_eject; S->c.move = tt_direct; S->c.move2 = tt_kempe; S->c.links = tt_conflicts; S->c.search = tt_search;
    S->c.home = tt_home; S->c.book = tt_book;
    S->cq_off = calloc(C + 1, sizeof(int)); S->cq = malloc(sizeof(int) * (q_off[Q] + 1));
    for (int i = 0; i < q_off[Q]; i++) S->cq_off[q_courses[i] + 1]++;
    for (int c = 0; c < C; c++) S->cq_off[c + 1] += S->cq_off[c];
    int *fill = calloc(C, sizeof(int));
    for (int q = 0; q < Q; q++) for (int i = q_off[q]; i < q_off[q + 1]; i++) { int c = q_courses[i]; S->cq[S->cq_off[c] + fill[c]++] = q; }
    free(fill);
    S->avail = malloc((long)C * P); memcpy(S->avail, avail, (long)C * P);
    S->adq_off = calloc(C + 1, sizeof(int)); S->adq = malloc(sizeof(int) * (long)C * R);
    for (int c = 0; c < C; c++) {
        int n = 0;
        for (int r = 0; r < R; r++) if (cap[r] >= stud[c]) S->adq[S->adq_off[c] + n++] = r;
        if (!n) for (int r = 0; r < R; r++) S->adq[S->adq_off[c] + n++] = r;
        S->adq_off[c + 1] = S->adq_off[c] + n;
    }
    S->lc = malloc(sizeof(int) * L);
    S->first = calloc(C + 1, sizeof(int));
    for (int c = 0; c < C; c++) S->first[c + 1] = S->first[c] + nlec[c];
    for (int c = 0, l = 0; c < C; c++) for (int k = 0; k < nlec[c]; k++) S->lc[l++] = c;
    S->lp = malloc(sizeof(int) * L); S->lr = malloc(sizeof(int) * L);
    S->occ = malloc(sizeof(int) * P * R);
    for (int i = 0; i < P * R; i++) S->occ[i] = -1;
    S->tp = calloc((long)T * P, sizeof(int)); S->qp = calloc((long)(Q + 1) * P, sizeof(int));
    S->cd = calloc((long)C * D, sizeof(int)); S->cr = calloc((long)C * R, sizeof(int));
    S->cdays = calloc(C, sizeof(int)); S->crooms = calloc(C, sizeof(int));
    tc_items(&S->c, L, S->lp, S->lr, P);
    // A put or lift costs at most U. A chain links at most R lectures per
    // period, with a resource scan, room search, lift, put and undo each.
    long U = 0;
    for (int c = 0; c < C; c++) if (4L + S->cq_off[c + 1] - S->cq_off[c] > U) U = 4L + S->cq_off[c + 1] - S->cq_off[c];
    S->c.most_move = 2L * R * (R + 5 * U);
    // Two period chains with resource scans, or a room chain visiting
    // each course at most twice and moving at most two rooms.
    long rooms = 2L * L + 8L * P * U;
    S->timed_move = 3 * S->c.most_move > rooms ? 3 * S->c.most_move : rooms;
    S->c.most_round = P * (2L * R + U) + (R + 2L) * U;
    S->c.most_restore = 2L * L * U;
    S->c.most_cross = 4L * L * U + L;
    // minimum working days counted from zero days: 5 per day short
    for (int c = 0; c < C; c++) S->soft += 5L * mwd[c];
    return S;
}

void *uhps_tt_new(int C, int R, int D, int H, int Q, const int *teacher, const int *nlec, const int *mwd, const int *stud,
                 const int *cap, const int *q_off, const int *q_courses, const unsigned char *avail, uint64_t seed,
                 double T0, double T1, double TR, double kempe, long cycle) {
    TT *S = tt_alloc(C, R, D, H, Q, teacher, nlec, mwd, stud, cap, q_off, q_courses, avail, seed, T0, T1, TR, kempe, cycle);
    const int P = S->P, L = S->L;
    // the greedy start: the lecture with the fewest feasible periods first, at its place of least cost (to the deadline)
    while (S->c.nun > 0 && !tc_late()) {
        Choice lecture = CHOICE_EMPTY;
        for (int i = 0; i < S->c.nun; i++) {
            int l = S->c.un[i], c = S->lc[l], f = 0;
            for (int p = 0; p < P; p++) {
                if (!S->avail[c * P + p] || tt_block(S, c, p) != -1) continue;
                for (int r = 0; r < R; r++) if (S->occ[p * R + r] < 0) { f++; break; }
            }
            if (f) choice_rank(&lecture, l, 0, f * 1024L + rng_below(&S->c.rng, 1024));
        }
        S->c.work += (long)S->c.nun * P;
        if (lecture.value < 0) break;
        Choice b = choice_complete(S, lecture.value, 0, 1, tt_places, NULL);
        if (b.value >= 0) tt_take(S, lecture.value, b);
    }
    S->c.partial = 1; S->c.beste = LONG_MAX;
    tt_eject(S, 200L * L);
    tt_keep(S);
    return S;
}

void uhps_tt_free(void *h) {
    TT *S = h;
    free(S->cq_off); free(S->cq); free(S->adq_off); free(S->adq); free(S->avail); free(S->lc);
    free(S->lp); free(S->lr); free(S->occ); free(S->first);
    free(S->tp); free(S->qp); free(S->cd); free(S->cr); free(S->cdays); free(S->crooms);
    tc_free(&S->c); free(S);
}

// the walk's API (timetabling.c): books (the seventh: the energy now), the best timetable into P, R (lecture order:
// course by course) and its energy, a slice, the fold with another timetable
long uhps_tt_work(void *h) { return ((Tc *)h)->work; }
void uhps_tt_books(void *h, int64_t *out) { tc_books(h, out); }
long uhps_tt_best(void *h, int *P, int *R) { return tc_best(h, P, R); }
long uhps_tt_slice(void *h, long left) { return tc_slice(h, left); }
// the walk timed (one cycle cooling as the process CPU goes from t0 to t1) and its move directed
void uhps_tt_clock(void *h, double t0, double t1) {
    TT *S = h;
    tc_clock(h, t0, t1);
    S->c.most_move = S->timed_move;
}
int uhps_tt_fold(void *h, const int *P, const int *R, long left) { return tc_fold(h, P, R, left); }

// the soft penalty of a complete timetable, -1 when a lecture has no place or a hard constraint fails
long uhps_tt_check(int C, int R, int D, int H, int Q, const int *teacher, const int *nlec, const int *mwd, const int *stud,
                  const int *cap, const int *q_off, const int *q_courses, const unsigned char *avail, const int *P, const int *Rm) {
    TT *S = tt_alloc(C, R, D, H, Q, teacher, nlec, mwd, stud, cap, q_off, q_courses, avail, 1, 1, 1, 1, 0, 1);
    long e = 0;
    for (int l = 0; l < S->L && e == 0; l++) {
        if (P[l] < 0 || P[l] >= S->P || Rm[l] < 0 || Rm[l] >= R || !tt_fits(S, S->lc[l], P[l], Rm[l])) e = -1;
        else tt_put(S, l, P[l], Rm[l]);
    }
    if (e == 0) e = S->soft;
    uhps_tt_free(S);
    return e;
}

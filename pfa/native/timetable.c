// Curriculum-based course timetabling (ITC2007 track 3): every lecture of a course takes a (period, room); the hard
// constraints (no two lectures of conflicting courses, same teacher or a shared curriculum, in one period; one lecture
// a room and period; a course's unavailable periods) hold in every state, a lecture that cannot be placed stays
// unassigned at a large weight (the partial form). The soft penalty is the room capacity (students over the seats),
// 5 per working day below a course's minimum, 2 per lecture of a curriculum with no neighbour of it in its day, and
// 1 per room of a course beyond its first. Placing and lifting a lecture update every count and the penalty, so a move
// is applied, priced by the energy it leaves and undone when refused. The walk anneals over the move of one lecture to
// a (period, room), a swap where that place is taken, and the Kempe chain between two periods (the lectures of both
// periods linked by conflicts swap periods, each into its old room when free, else the free room that costs least);
// insert-and-eject places the unassigned. Each annealing cycle after the first starts from the walk's best; the fold
// starts it instead from that best with the other timetable's places for a drawn half of the courses on which the two
// differ. pfa_tt_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "common.c"

#define TT_W 100000L   // the weight of an unassigned lecture

typedef struct {
    int C, R, D, H, P, L, Q, T;          // courses, rooms, days, periods a day, periods, lectures, curricula, teachers
    const int *teacher, *nlec, *mwd, *stud, *cap;
    int *cq_off, *cq;                    // curricula of each course
    unsigned char *avail, *conf;         // C x P available; C x C conflicting (same course, teacher or curriculum)
    int *lc;                             // course of each lecture
    int *lp, *lr;                        // period and room of each lecture, -1 unassigned
    int *occ;                            // P x R: the lecture there or -1
    int *tp, *qp, *cd, *cr, *cdays, *crooms;   // T x P, Q x P, C x D, C x R counts; days and rooms of each course
    int *un, *unpos, nun;                // the unassigned lectures
    long soft;
    int *bp, *br; long beste;            // the best timetable of the walk
    int *ol, *op, *or_;                  // the move's log: lecture, its period and room before
    int nlog;
    int *A, *B, *inA, *inB; long *tabu;       // the Kempe chain's two sides; insert-and-eject's (lecture, period) tabu
    double T0, T1, TR, kempe;            // first cycle's temperatures, a later cycle's start, the Kempe chain's share
    long cyc_len, cyc_at;                // this cycle's length and the work into it
    double temp;
    int *fp, *fr, fpend, fcyc; long fb0;   // the other timetable a fold takes at the next cycle's start; that cycle's start best
    uint64_t rng;
    long work, moves, accepted, folds, fold_falls, cycles;
} TT;

static inline long tt_energy(const TT *S) { return S->soft + TT_W * S->nun; }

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

static void tt_unlist(TT *S, int l) { int i = S->unpos[l], m = S->un[--S->nun]; S->un[i] = m; S->unpos[m] = i; S->unpos[l] = -1; }
static void tt_list(TT *S, int l) { S->unpos[l] = S->nun; S->un[S->nun++] = l; }

static void tt_put(TT *S, int l, int p, int r) {
    int c = S->lc[l];
    S->soft += tt_ins(S, c, p, r);
    S->lp[l] = p; S->lr[l] = r; S->occ[p * S->R + r] = l;
    S->tp[S->teacher[c] * S->P + p]++;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) S->qp[(long)S->cq[k] * S->P + p]++;
    if (S->cd[c * S->D + p / S->H]++ == 0) S->cdays[c]++;
    if (S->cr[c * S->R + r]++ == 0) S->crooms[c]++;
    tt_unlist(S, l);
    S->work += 4 + S->cq_off[c + 1] - S->cq_off[c];
}

static void tt_lift(TT *S, int l) {
    int c = S->lc[l], p = S->lp[l], r = S->lr[l];
    S->occ[p * S->R + r] = -1;
    S->tp[S->teacher[c] * S->P + p]--;
    for (int k = S->cq_off[c]; k < S->cq_off[c + 1]; k++) S->qp[(long)S->cq[k] * S->P + p]--;
    if (--S->cd[c * S->D + p / S->H] == 0) S->cdays[c]--;
    if (--S->cr[c * S->R + r] == 0) S->crooms[c]--;
    S->lp[l] = -1; S->lr[l] = -1;
    S->soft -= tt_ins(S, c, p, r);
    tt_list(S, l);
    S->work += 4 + S->cq_off[c + 1] - S->cq_off[c];
}

// logged forms of the two, undone in reverse by tt_undo
static void tt_lift_log(TT *S, int l) { S->ol[S->nlog] = l; S->op[S->nlog] = S->lp[l]; S->or_[S->nlog++] = S->lr[l]; tt_lift(S, l); }
static void tt_put_log(TT *S, int l, int p, int r) { S->ol[S->nlog] = l; S->op[S->nlog] = -1; S->or_[S->nlog++] = -1; tt_put(S, l, p, r); }
static void tt_undo(TT *S) {
    while (S->nlog > 0) {
        int i = --S->nlog, l = S->ol[i];
        if (S->op[i] < 0) tt_lift(S, l); else tt_put(S, l, S->op[i], S->or_[i]);
    }
}

static void tt_keep(TT *S) {
    long e = tt_energy(S);
    if (e < S->beste) { S->beste = e; memcpy(S->bp, S->lp, sizeof(int) * S->L); memcpy(S->br, S->lr, sizeof(int) * S->L); }
}

// the free room of period p that costs a lecture of c least (seats short, a new room for the course), from a random start
static int tt_room(TT *S, int c, int p) {
    int best = -1; long bd = 0;
    int r0 = rng_below(&S->rng, S->R);
    for (int k = 0; k < S->R; k++) {
        int r = (r0 + k) % S->R;
        if (S->occ[p * S->R + r] >= 0) continue;
        long d = (S->stud[c] > S->cap[r] ? S->stud[c] - S->cap[r] : 0) + (S->cr[c * S->R + r] == 0 && S->crooms[c] >= 1);
        if (best < 0 || d < bd) { best = r; bd = d; }
    }
    S->work += S->R;
    return best;
}

// the place of least soft cost among the feasible ones for lecture l (unassigned); 0 when there is none
static int tt_place(TT *S, int l) {
    int c = S->lc[l], bp = -1, br = -1; long bd = 0;
    for (int p = 0; p < S->P; p++)
        for (int r = 0; r < S->R; r++) {
            if (!tt_fits(S, c, p, r)) continue;
            long d = tt_ins(S, c, p, r) * 64 + rng_below(&S->rng, 64);
            if (bp < 0 || d < bd) { bp = p; br = r; bd = d; }
        }
    S->work += (long)S->P * S->R;
    if (bp < 0) return 0;
    tt_put(S, l, bp, br);
    return 1;
}

// insert-and-eject: an unassigned lecture into the place whose ejections (the occupant, the lectures of the period in
// conflict with it) are fewest, (lecture, period) pairs ejected tabu for a while; `iters` rounds or none left
static void tt_eject(TT *S, long iters) {
    for (long it = 0; it < iters && S->nun > 0; it++) {
        int l = S->un[rng_below(&S->rng, S->nun)], c = S->lc[l];
        if (tt_place(S, l)) continue;
        int bp = -1, br = -1; long bd = 0;
        for (int p = 0; p < S->P; p++) {
            if (!S->avail[c * S->P + p] || S->tabu[(long)l * S->P + p] > S->moves) continue;
            int nc = 0;
            for (int r = 0; r < S->R; r++) { int o = S->occ[p * S->R + r]; if (o >= 0 && S->conf[c * S->C + S->lc[o]]) nc++; }
            for (int r = 0; r < S->R; r++) {
                int o = S->occ[p * S->R + r];
                long d = (nc + (o >= 0 && !S->conf[c * S->C + S->lc[o]])) * 64L + rng_below(&S->rng, 64);
                if (bp < 0 || d < bd) { bp = p; br = r; bd = d; }
            }
            S->work += 2 * S->R;
        }
        S->moves++;
        if (bp < 0) continue;
        for (int r = 0; r < S->R; r++) {
            int o = S->occ[bp * S->R + r];
            if (o >= 0 && (r == br || S->conf[c * S->C + S->lc[o]])) {
                tt_lift(S, o);
                S->tabu[(long)o * S->P + bp] = S->moves + 10 + rng_below(&S->rng, 10);
            }
        }
        tt_put(S, l, bp, br);
    }
}

static inline int tt_accept(TT *S, long d) {
    if (d <= 0) return 1;
    double u = (rng_next(&S->rng) >> 11) * (1.0 / 9007199254740992.0);
    return u < exp(-d / S->temp);
}

// one lecture to a drawn (period, room), swapped with the lecture there; an unassigned one placed where it fits
static void tt_move(TT *S) {
    int l = rng_below(&S->rng, S->L), c = S->lc[l];
    int p2 = rng_below(&S->rng, S->P), r2 = rng_below(&S->rng, S->R);
    long e0 = tt_energy(S);
    S->nlog = 0;
    if (S->lp[l] < 0) {
        if (!tt_fits(S, c, p2, r2)) return;
        tt_put_log(S, l, p2, r2);
    } else {
        int p = S->lp[l], r = S->lr[l], o = S->occ[p2 * S->R + r2];
        if (o == l || (o >= 0 && S->lc[o] == c)) return;
        tt_lift_log(S, l);
        if (o >= 0) tt_lift_log(S, o);
        if (!tt_fits(S, c, p2, r2)) { tt_undo(S); return; }
        tt_put_log(S, l, p2, r2);
        if (o >= 0) {
            if (!tt_fits(S, S->lc[o], p, r)) { tt_undo(S); return; }
            tt_put_log(S, o, p, r);
        }
    }
    if (tt_accept(S, tt_energy(S) - e0)) { S->accepted++; tt_keep(S); }
    else tt_undo(S);
}

// the Kempe chain of a drawn lecture between its period and another
static void tt_kempe(TT *S) {
    int l = rng_below(&S->rng, S->L);
    if (S->lp[l] < 0) return;
    int p1 = S->lp[l], p2 = rng_below(&S->rng, S->P - 1);
    if (p2 >= p1) p2++;
    int na = 0, nb = 0, ha = 0, hb = 0, R = S->R;
    S->A[na++] = l; S->inA[l] = 1;
    while (ha < na || hb < nb) {
        while (ha < na) {
            int ca = S->lc[S->A[ha++]];
            for (int r = 0; r < R; r++) {
                int o = S->occ[p2 * R + r];
                if (o >= 0 && !S->inB[o] && S->conf[ca * S->C + S->lc[o]]) { S->inB[o] = 1; S->B[nb++] = o; }
            }
        }
        while (hb < nb) {
            int cb = S->lc[S->B[hb++]];
            for (int r = 0; r < R; r++) {
                int o = S->occ[p1 * R + r];
                if (o >= 0 && !S->inA[o] && S->conf[cb * S->C + S->lc[o]]) { S->inA[o] = 1; S->A[na++] = o; }
            }
        }
    }
    S->work += (long)(na + nb) * R;
    int ok = 1;
    for (int i = 0; i < na && ok; i++) ok = S->avail[S->lc[S->A[i]] * S->P + p2];
    for (int i = 0; i < nb && ok; i++) ok = S->avail[S->lc[S->B[i]] * S->P + p1];
    int n1 = 0, n2 = 0;
    for (int r = 0; r < R; r++) { n1 += S->occ[p1 * R + r] >= 0; n2 += S->occ[p2 * R + r] >= 0; }
    if (ok && (n1 - na + nb > R || n2 - nb + na > R)) ok = 0;
    if (ok) {
        long e0 = tt_energy(S);
        S->nlog = 0;
        for (int i = 0; i < na; i++) tt_lift_log(S, S->A[i]);
        for (int i = 0; i < nb; i++) tt_lift_log(S, S->B[i]);
        for (int side = 0; side < 2 && ok; side++) {   // B into p1, then A into p2; each into its old room when free
            int *X = side ? S->A : S->B, nx = side ? na : nb, p = side ? p2 : p1;
            for (int i = 0; i < nx; i++) {
                int x = X[i], r = S->or_[side ? i : na + i];
                if (S->occ[p * R + r] >= 0) r = tt_room(S, S->lc[x], p);
                if (r < 0 || !tt_fits(S, S->lc[x], p, r)) { ok = 0; break; }
                tt_put_log(S, x, p, r);
            }
        }
        if (ok && tt_accept(S, tt_energy(S) - e0)) { S->accepted++; tt_keep(S); }
        else tt_undo(S);
    }
    for (int i = 0; i < na; i++) S->inA[S->A[i]] = 0;
    for (int i = 0; i < nb; i++) S->inB[S->B[i]] = 0;
}

static void tt_set(TT *S, const int *P, const int *R) {   // the timetable becomes (P, R); places that do not fit stay unassigned
    for (int l = 0; l < S->L; l++) if (S->lp[l] >= 0) tt_lift(S, l);
    for (int l = 0; l < S->L; l++) if (P[l] >= 0 && tt_fits(S, S->lc[l], P[l], R[l])) tt_put(S, l, P[l], R[l]);
}

static void tt_cross(TT *S);

// a cycle of annealing: T0 -> T1 geometrically over cyc_len work; a later cycle starts from the walk's best at TR
static void tt_step(TT *S) {
    if (S->cyc_at >= S->cyc_len) {
        S->cycles++; S->cyc_at = 0; S->cyc_len *= 2;
        tt_set(S, S->bp, S->br);
        if (S->fcyc && S->beste < S->fb0) S->fold_falls++;
        S->fcyc = S->fpend; S->fb0 = S->beste;
        if (S->fpend) { tt_cross(S); S->folds++; S->fpend = 0; }
        if (S->nun) tt_eject(S, 50L * S->L);
    }
    if ((S->moves & 255) == 0) {
        double T0 = S->cycles ? S->TR : S->T0;
        S->temp = T0 * pow(S->T1 / T0, (double)S->cyc_at / S->cyc_len);
    }
    long w0 = S->work;
    S->moves++; S->work++;
    if (S->nun && (S->moves & 63) == 0) tt_eject(S, 1);
    if ((rng_next(&S->rng) >> 11) * (1.0 / 9007199254740992.0) < S->kempe) tt_kempe(S); else tt_move(S);
    S->cyc_at += S->work - w0;
}

void *pfa_tt_new(int C, int R, int D, int H, int Q, const int *teacher, const int *nlec, const int *mwd, const int *stud,
                 const int *cap, const int *q_off, const int *q_courses, const unsigned char *avail, uint64_t seed,
                 double T0, double T1, double TR, double kempe, long cycle) {
    TT *S = calloc(1, sizeof(TT));
    S->C = C; S->R = R; S->D = D; S->H = H; S->P = D * H; S->Q = Q;
    S->teacher = teacher; S->nlec = nlec; S->mwd = mwd; S->stud = stud; S->cap = cap;
    S->T0 = T0; S->T1 = T1; S->TR = TR; S->kempe = kempe; S->cyc_len = cycle > 0 ? cycle : 1;
    S->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&S->rng);
    int T = 0, L = 0, P = S->P;
    for (int c = 0; c < C; c++) { if (teacher[c] + 1 > T) T = teacher[c] + 1; L += nlec[c]; }
    S->T = T; S->L = L;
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
    S->lc = malloc(sizeof(int) * L);
    for (int c = 0, l = 0; c < C; c++) for (int k = 0; k < nlec[c]; k++) S->lc[l++] = c;
    S->lp = malloc(sizeof(int) * L); S->lr = malloc(sizeof(int) * L);
    S->occ = malloc(sizeof(int) * P * R);
    for (int i = 0; i < P * R; i++) S->occ[i] = -1;
    S->tp = calloc((long)T * P, sizeof(int)); S->qp = calloc((long)(Q + 1) * P, sizeof(int));
    S->cd = calloc((long)C * D, sizeof(int)); S->cr = calloc((long)C * R, sizeof(int));
    S->cdays = calloc(C, sizeof(int)); S->crooms = calloc(C, sizeof(int));
    S->un = malloc(sizeof(int) * L); S->unpos = malloc(sizeof(int) * L);
    S->bp = malloc(sizeof(int) * L); S->br = malloc(sizeof(int) * L);
    S->fp = malloc(sizeof(int) * L); S->fr = malloc(sizeof(int) * L);
    int logn = 4 * L + 8;
    S->ol = malloc(sizeof(int) * logn); S->op = malloc(sizeof(int) * logn); S->or_ = malloc(sizeof(int) * logn);
    S->A = malloc(sizeof(int) * L); S->B = malloc(sizeof(int) * L);
    S->inA = calloc(L, sizeof(int)); S->inB = calloc(L, sizeof(int));
    S->tabu = calloc((long)L * P, sizeof(long));
    for (int l = 0; l < L; l++) { S->lp[l] = S->lr[l] = -1; S->unpos[l] = -1; tt_list(S, l); }
    // minimum working days counted from zero days: 5 per day short
    for (int c = 0; c < C; c++) S->soft += 5L * mwd[c];
    // the greedy start: the lecture with the fewest feasible periods first, at its place of least cost
    while (S->nun > 0) {
        int bl = -1, bf = 0;
        for (int i = 0; i < S->nun; i++) {
            int l = S->un[i], c = S->lc[l], f = 0;
            for (int p = 0; p < P; p++) {
                if (!S->avail[c * P + p] || S->tp[teacher[c] * P + p]) continue;
                int ok = 1;
                for (int k = S->cq_off[c]; k < S->cq_off[c + 1] && ok; k++) ok = !S->qp[(long)S->cq[k] * P + p];
                if (!ok) continue;
                for (int r = 0; r < R; r++) if (S->occ[p * R + r] < 0) { f++; break; }
            }
            if (f == 0) continue;
            f = f * 1024 + rng_below(&S->rng, 1024);
            if (bl < 0 || f < bf) { bl = l; bf = f; }
        }
        S->work += (long)S->nun * P;
        if (bl < 0) break;   // no lecture left fits anywhere: insert-and-eject places them
        tt_place(S, bl);
    }
    S->beste = TT_W * (L + 1);
    tt_eject(S, 200L * L);
    tt_keep(S);
    return S;
}

void pfa_tt_free(void *h) {
    TT *S = h;
    free(S->cq_off); free(S->cq); free(S->avail); free(S->conf); free(S->lc); free(S->lp); free(S->lr); free(S->occ);
    free(S->tp); free(S->qp); free(S->cd); free(S->cr); free(S->cdays); free(S->crooms); free(S->un); free(S->unpos);
    free(S->bp); free(S->br); free(S->fp); free(S->fr); free(S->ol); free(S->op); free(S->or_); free(S->A); free(S->B); free(S->inA); free(S->inB);
    free(S->tabu); free(S);
}

long pfa_tt_work(void *h) { return ((TT *)h)->work; }

// books: moves, accepted, folds, cycles started from a fold that lowered the walk's best, cycles, work, energy now
void pfa_tt_books(void *h, int64_t *out) {
    TT *S = h;
    out[0] = S->moves; out[1] = S->accepted; out[2] = S->folds; out[3] = S->fold_falls; out[4] = S->cycles; out[5] = S->work;
    out[6] = tt_energy(S);
}

// the best timetable into P, R (lecture order: course by course); returns its energy
long pfa_tt_best(void *h, int *P, int *R) {
    TT *S = h;
    memcpy(P, S->bp, sizeof(int) * S->L); memcpy(R, S->br, sizeof(int) * S->L);
    return S->beste;
}

long pfa_tt_slice(void *h, long left) {
    TT *S = h;
    long until = S->work + (left > 0 ? left : 1);
    while (S->work < until && S->beste > 0) tt_step(S);
    if (S->work < until) S->work = until;
    return S->beste;
}

// the fold: a drawn half of the courses whose periods differ between the walk's timetable and (fp, fr) take the
// other's places (lectures in the way lifted), the lifted placed again by insert-and-eject
static void tt_cross(TT *S) {
    const int *P = S->fp, *R = S->fr;
    int *cs = malloc(sizeof(int) * S->C), nc = 0;
    for (int c = 0, l = 0; c < S->C; l += S->nlec[c], c++) {
        int diff = 0;
        for (int k = 0; k < S->nlec[c] && !diff; k++) {
            int f = 0;
            for (int j = 0; j < S->nlec[c]; j++) f |= P[l + j] == S->lp[l + k];
            diff = !f;
        }
        if (diff && rng_below(&S->rng, 2)) cs[nc++] = c;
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
    S->work += S->L;
}

// the fold with another timetable: the walk's next cycle starts from the fold of its best with (P, R) instead of its
// best; annealing for `left` work. Returns 1 when the walk's best fell.
int pfa_tt_fold(void *h, const int *P, const int *R, long left) {
    TT *S = h;
    long b0 = S->beste;
    memcpy(S->fp, P, sizeof(int) * S->L); memcpy(S->fr, R, sizeof(int) * S->L);
    S->fpend = 1;
    pfa_tt_slice(h, left);
    return S->beste < b0;
}

// the soft penalty of a complete timetable, -1 when a lecture has no place or a hard constraint fails
long pfa_tt_check(int C, int R, int D, int H, int Q, const int *teacher, const int *nlec, const int *mwd, const int *stud,
                  const int *cap, const int *q_off, const int *q_courses, const unsigned char *avail, const int *P, const int *Rm) {
    TT *S = pfa_tt_new(C, R, D, H, Q, teacher, nlec, mwd, stud, cap, q_off, q_courses, avail, 1, 1, 1, 1, 0, 1);
    for (int l = 0; l < S->L; l++) if (S->lp[l] >= 0) tt_lift(S, l);
    long e = 0;
    for (int l = 0; l < S->L && e == 0; l++) {
        if (P[l] < 0 || P[l] >= S->P || Rm[l] < 0 || Rm[l] >= R || !tt_fits(S, S->lc[l], P[l], Rm[l])) e = -1;
        else tt_put(S, l, P[l], Rm[l]);
    }
    if (e == 0) e = S->soft;
    pfa_tt_free(S);
    return e;
}

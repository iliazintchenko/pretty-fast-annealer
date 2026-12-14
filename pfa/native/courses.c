// University course timetabling with time patterns (ITC2019): each class takes one of its times (weeks and days as
// bitsets, a start slot and a length, with a penalty) and one of its rooms (with a penalty), or no room when it lists
// none. Two classes in one room never overlap and a room's unavailable times are never taken: these hold in every
// state, and a class that cannot be placed stays unassigned at a large weight (the partial form). Distribution
// constraints, hard or soft, are weighted penalties: the pairwise kinds count their violating pairs, the others
// (MaxDays, MaxDayLoad, MaxBreaks, MaxBlock) are recomputed on the classes they hold; a hard one weighs CS_H a
// violation in the energy kept, and CS_H times its weight in the energy moves are priced by: while any is broken, every
// CS_BUMP moves each broken one's weight grows by 1, so the walk trades a stuck violation for others and repairs those;
// a walk whose first cycle ended without a feasible timetable prices moves by the hard terms alone until it finds one
// (the decision form: it crosses the soft terms freely). Students (sectioned before the walk) give each pair of
// classes a count; the pair costs it when the two overlap or their gap is shorter than the travel between their rooms.
// With the students given, a student also moves from a class to a sibling (same subpart and parent; a full one in
// exchange with one of its students), his classes under it to their counterparts under the sibling, priced by their
// pairs; the share of these moves follows their energy fall per work against the class moves'. Placing and lifting a class update every term, so
// a move is applied, priced by the energy it leaves and undone when refused. The walk anneals over a class's time (its
// room kept when free, else its free room of least penalty) or its room, the classes in its way there moved to free
// rooms at their times (or the one in its way to its old place), or a class with the members of a Same* distribution
// its time would violate; insert-and-eject places the unassigned (the place
// with the fewest classes in the way, which leave, tabu there for a while). A walk whose best still breaks a hard
// constraint when its work passes a share of the budget goes on from UniTime's iterative forward search (an import)
// from that best. The walk, its cycles and fold are timetabling.c's. pfa_cs_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "timetabling.c"

#define CS_U 1000000L   // the weight of an unassigned class
#define CS_H 10000L     // the weight of a hard distribution's violation
#define CS_BUMP 4096    // moves between raises of the broken hard distributions' weights
#define CS_GROUP 0.1    // the share of class moves that move a class with the members of one of its Same* distributions
#define CS_WALK 0.02    // the forward search's share of drawn values (its random walk)
#define CS_IFS 20       // the forward search's rounds per class

enum { D_SAMESTART, D_SAMETIME, D_DIFFTIME, D_SAMEDAYS, D_DIFFDAYS, D_SAMEWEEKS, D_DIFFWEEKS, D_OVERLAP, D_NOTOVERLAP,
       D_SAMEROOM, D_DIFFROOM, D_SAMEATT, D_PREC, D_WORKDAY, D_MINGAP, D_MAXDAYS, D_MAXDAYLOAD, D_MAXBREAKS, D_MAXBLOCK };

typedef struct {
    Tc c;
    int n, R, W, D, maxt;                // classes, rooms, weeks, days, most times of a class
    const int *toff, *td, *ts, *tl, *tpen, *roff, *rid, *rpen, *uoff, *ud, *us, *ul, *trav;
    const uint64_t *tw, *uw;
    int m; const int *dtype, *dreq, *dpen, *dp1, *dp2, *doff, *dmem;
    int **aj, **aw, *an, *acap;          // student pairs: per class the other classes and their counts
    int ns, *scl, *bscl, *cnt;           // students: the class of each slot (stoff: CSR), at the best; students per class
    int **sl, *sln, *slcap, *spos, *sst; // the slots of each class, a slot's place there, its student
    const int *stoff, *gid, *goff, *gmem, *par, *lim, *sub;   // a class's sibling group, the groups' classes, parents,
                                                               // seats, subpart
    int *choff, *ch;                     // each class's children
    int *pk, *pc, *sc, pcap;             // a student move's planned (slot, class) pairs; a student's classes
    double smix; long sgain, swork, cgain, cwork;       // the student moves' share; energy falls and work per kind
    long wt, wr, wd, ws;
    int *cdoff, *cd, *cdpos;             // constraints of each class and its place in them
    int *ct, *cr;                        // time and room option of each class, -1 unassigned
    int *rmoff, *rm, *rmn;               // classes in each room (capacity: the classes that list it)
    int *rmpos;                          // a class's place in its room's list
    long *dval, *hw;                     // a constraint's present violations (pairs, or the group's count); a hard one's weight
    long obj, hard, nhard;               // the objective, hard violations weighted and counted
    int *buf; int bufn;                  // intervals for blocks
    int *gj, *gt, *gr;                   // a group move's members, their new times and old rooms
    long ifs;                            // the work at which a walk whose best is infeasible runs the forward search
    long rslot, rtail, ifs0, ifsr;       // the most work of a section moved back by the restore and what must stay
                                         // for the restore's rest; of the forward search's start and of its round
    uint64_t *hk; int *hv; long hcap, hn; // conflict-based statistics: (time, displaced time) -> count, open addressing
    int *qj; double *hd;                 // the forward search's conflicts; each class's values per required distribution
} CS;

static inline long cs_energy(const CS *S) { return S->obj + CS_H * S->nhard + CS_U * S->c.nun; }
static inline long cs_price(const CS *S, int dec) { return (dec ? 0 : S->obj) + CS_H * S->hard + CS_U * S->c.nun; }
static inline int cs_dec(const CS *S) { return S->nhard && S->c.cycles && S->c.beste >= CS_H; }

// option index -> its data
#define TW(S, t) ((S)->tw[t])
static inline int cs_end(const CS *S, int t) { return S->ts[t] + S->tl[t]; }
static inline int cs_room(const CS *S, int i) { return S->cr[i] < 0 ? -1 : S->rid[S->cr[i]]; }
static inline int cs_travel(const CS *S, int a, int b) { return a < 0 || b < 0 ? 0 : S->trav[a * S->R + b]; }
static inline int cs_meet(const CS *S, int a, int b) { return (S->tw[a] & S->tw[b]) && (S->td[a] & S->td[b]); }
static inline int cs_ovl(const CS *S, int a, int b) { return cs_meet(S, a, b) && S->ts[b] < cs_end(S, a) && S->ts[a] < cs_end(S, b); }
static inline int lowbit64(uint64_t x) { return x ? __builtin_ctzll(x) : 64; }

// the pair (i at time a, room ra; j at b, rb) violates constraint kind k; pi, pj: their places in its list
static int cs_viol(const CS *S, int k, int a, int ra, int b, int rb, int pi, int pj, int p1) {
    int ea = cs_end(S, a), eb = cs_end(S, b), sa = S->ts[a], sb = S->ts[b];
    switch (k) {
    case D_SAMESTART: return sa != sb;
    case D_SAMETIME: return !((sa <= sb && eb <= ea) || (sb <= sa && ea <= eb));
    case D_DIFFTIME: return !(ea <= sb || eb <= sa);
    case D_SAMEDAYS: { int o = S->td[a] | S->td[b]; return !(o == S->td[a] || o == S->td[b]); }
    case D_DIFFDAYS: return (S->td[a] & S->td[b]) != 0;
    case D_SAMEWEEKS: { uint64_t o = S->tw[a] | S->tw[b]; return !(o == S->tw[a] || o == S->tw[b]); }
    case D_DIFFWEEKS: return (S->tw[a] & S->tw[b]) != 0;
    case D_OVERLAP: return !cs_ovl(S, a, b);
    case D_NOTOVERLAP: return cs_ovl(S, a, b);
    case D_SAMEROOM: return ra != rb;
    case D_DIFFROOM: return ra == rb;
    case D_SAMEATT: return cs_meet(S, a, b) && !(ea + cs_travel(S, ra, rb) <= sb || eb + cs_travel(S, rb, ra) <= sa);
    case D_PREC: {
        if (pi > pj) { int t = a; a = b; b = t; t = ea; ea = eb; eb = t; }
        int wa = lowbit64(S->tw[a]), wb = lowbit64(S->tw[b]);
        if (wa != wb) return wa > wb;
        int da = __builtin_ctz(S->td[a] | 256), db = __builtin_ctz(S->td[b] | 256);
        if (da != db) return da > db;
        return ea > S->ts[b];
    }
    case D_WORKDAY: return cs_meet(S, a, b) && (ea > eb ? ea : eb) - (sa < sb ? sa : sb) > p1;
    case D_MINGAP: return cs_meet(S, a, b) && !(ea + p1 <= sb || eb + p1 <= sa);
    }
    return 0;
}

static int cs_icmp(const void *x, const void *y) { const int *a = x, *b = y; return a[0] != b[0] ? a[0] - b[0] : a[1] - b[1]; }

// a non-pairwise constraint's violations on its assigned classes
static long cs_group(CS *S, int c) {
    int k = S->dtype[c], p1 = S->dp1[c], p2 = S->dp2[c];
    const int *M = S->dmem + S->doff[c]; int nm = S->doff[c + 1] - S->doff[c];
    S->c.work += nm;
    if (k == D_MAXDAYS) {
        int o = 0;
        for (int x = 0; x < nm; x++) if (S->ct[M[x]] >= 0) o |= S->td[S->ct[M[x]]];
        int d = __builtin_popcount(o) - p1;
        return d > 0 ? d : 0;
    }
    long v = 0;
    if (S->bufn < 2 * nm) { S->bufn = 2 * nm + 8; S->buf = realloc(S->buf, sizeof(int) * S->bufn); }
    for (int w = 0; w < S->W; w++)
        for (int d = 0; d < S->D; d++) {
            int q = 0;
            for (int x = 0; x < nm; x++) {
                int t = S->ct[M[x]];
                if (t < 0 || !((S->tw[t] >> w) & 1) || !((S->td[t] >> d) & 1)) continue;
                S->buf[2 * q] = S->ts[t]; S->buf[2 * q + 1] = cs_end(S, t); q++;
            }
            if (q == 0) continue;
            S->c.work += q;
            if (k == D_MAXDAYLOAD) {
                long load = 0;
                for (int x = 0; x < q; x++) load += S->buf[2 * x + 1] - S->buf[2 * x];
                if (load > p1) v += load - p1;
                continue;
            }
            qsort(S->buf, q, 2 * sizeof(int), cs_icmp);
            int blocks = 0, bs = 0, be = -1, cnt = 0, same = 1;
            for (int x = 0; x <= q; x++) {
                if (x < q && cnt > 0 && S->buf[2 * x] <= be + p2) {   // gap of at most S: the same block
                    if (S->buf[2 * x + 1] > be) be = S->buf[2 * x + 1];
                    if (S->buf[2 * x] != bs) same = 0;
                    cnt++; continue;
                }
                if (cnt > 0) {
                    blocks++;
                    if (k == D_MAXBLOCK && cnt > 1 && !same && be - bs > p1) v++;
                }
                if (x < q) { bs = S->buf[2 * x]; be = S->buf[2 * x + 1]; cnt = 1; same = 1; }
            }
            if (k == D_MAXBREAKS && blocks > p1 + 1) v += blocks - p1 - 1;
        }
    return v;
}

// the cost of a non-pairwise constraint at v violations, added with sign sg: hard ones v (weighted and counted), soft ones
// the penalty x v over the weeks for the per-day kinds
static inline void cs_gcost(CS *S, int c, long v, int sg) {
    if (S->dreq[c]) { S->hard += sg * S->hw[c] * v; S->nhard += sg * v; return; }
    long p = (long)S->dpen[c] * v;
    if (S->dtype[c] != D_MAXDAYS) p /= S->W;
    S->obj += sg * S->wd * p;
}

// the terms of class i at its present place with the other assigned classes, added with sign sg
static void cs_terms(CS *S, int i, int sg) {
    int a = S->ct[i], ra = cs_room(S, i);
    long o = S->wt * S->tpen[a] + (S->cr[i] >= 0 ? S->wr * S->rpen[S->cr[i]] : 0), h = 0, h0 = 0;
    for (int k = 0; k < S->an[i]; k++) {
        int j = S->aj[i][k], b = S->ct[j];
        if (b >= 0 && cs_viol(S, D_SAMEATT, a, ra, b, cs_room(S, j), 0, 0, 0)) o += S->ws * S->aw[i][k];
    }
    S->c.work += 2 + S->an[i];
    for (int k = S->cdoff[i]; k < S->cdoff[i + 1]; k++) {
        int c = S->cd[k], pi = S->cdpos[k];
        if (S->dtype[c] >= D_MAXDAYS) continue;
        const int *M = S->dmem + S->doff[c]; int nm = S->doff[c + 1] - S->doff[c], v = 0;
        for (int x = 0; x < nm; x++) {
            int j = M[x], b = S->ct[j];
            if (j == i || b < 0) continue;
            v += cs_viol(S, S->dtype[c], a, ra, b, cs_room(S, j), pi, x, S->dp1[c]);
        }
        S->c.work += nm;
        S->dval[c] += sg * v;
        if (S->dreq[c]) { h += S->hw[c] * v; h0 += v; } else o += S->wd * S->dpen[c] * (long)v;
    }
    S->obj += sg * o; S->hard += sg * h; S->nhard += sg * h0;
}

static void cs_groups(CS *S, int i) {   // every non-pairwise constraint of i recomputed
    for (int k = S->cdoff[i]; k < S->cdoff[i + 1]; k++) {
        int c = S->cd[k];
        if (S->dtype[c] < D_MAXDAYS) continue;
        long v = cs_group(S, c);
        cs_gcost(S, c, S->dval[c], -1);
        cs_gcost(S, c, v, 1);
        S->dval[c] = v;
    }
}

static void cs_put(void *h, int i, int t, int r) {
    CS *S = h;
    S->ct[i] = t; S->cr[i] = r;
    if (r >= 0) { int q = S->rid[r]; S->rmpos[i] = S->rmn[q]; S->rm[S->rmoff[q] + S->rmn[q]++] = i; }
    cs_terms(S, i, 1);
    cs_groups(S, i);
    tc_unlist(&S->c, i);
}

static void cs_lift(void *h, int i) {
    CS *S = h;
    cs_terms(S, i, -1);
    int r = S->cr[i];
    if (r >= 0) {
        int q = S->rid[r], *L = S->rm + S->rmoff[q], k = S->rmpos[i], last = L[--S->rmn[q]];
        L[k] = last; S->rmpos[last] = k;
    }
    S->ct[i] = -1; S->cr[i] = -1;
    cs_groups(S, i);
    tc_list(&S->c, i);
}

// room q is unavailable at time t
static int cs_unavail(const CS *S, int q, int t) {
    for (int k = S->uoff[q]; k < S->uoff[q + 1]; k++)
        if ((S->uw[k] & S->tw[t]) && (S->ud[k] & S->td[t]) && S->us[k] < cs_end(S, t) && S->ts[t] < S->us[k] + S->ul[k]) return 1;
    return 0;
}

// time t in room option r is free of the room's unavailability and of the other classes there (skip: one to ignore)
static int cs_fits(CS *S, int i, int t, int r, int skip) {
    if (r < 0) return 1;
    int q = S->rid[r];
    if (cs_unavail(S, q, t)) return 0;
    const int *L = S->rm + S->rmoff[q];
    S->c.work += 1 + S->rmn[q];
    for (int k = 0; k < S->rmn[q]; k++) if (L[k] != i && L[k] != skip && cs_ovl(S, S->ct[L[k]], t)) return 0;
    return 1;
}

static void cs_keep(void *h) {
    CS *S = h; long b0 = S->c.beste;
    tc_keep(&S->c, 1, cs_energy(S));
    if (S->ns && S->c.beste < b0) { memcpy(S->bscl, S->scl, sizeof(int) * S->stoff[S->ns]); S->c.work += S->stoff[S->ns] / 64; }
}

static void cs_half(CS *S, int a, int b, int d) {   // the count of pair (a, b) on a's side changed by d
    int *J = S->aj[a], *Wt = S->aw[a], k = 0;
    while (k < S->an[a] && J[k] != b) k++;
    if (k == S->an[a]) {
        if (S->an[a] == S->acap[a]) {
            S->acap[a] = 2 * S->acap[a] + 4;
            S->aj[a] = J = realloc(J, sizeof(int) * S->acap[a]); S->aw[a] = Wt = realloc(Wt, sizeof(int) * S->acap[a]);
        }
        J[k] = b; Wt[k] = 0; S->an[a]++;
    }
    if ((Wt[k] += d) == 0) { S->an[a]--; J[k] = J[S->an[a]]; Wt[k] = Wt[S->an[a]]; }
    S->c.work += 1 + k;
}

static void cs_slot(CS *S, int b, int k) {   // slot k into class b's slots
    if (S->sln[b] == S->slcap[b]) { S->slcap[b] = 2 * S->slcap[b] + 4; S->sl[b] = realloc(S->sl[b], sizeof(int) * S->slcap[b]); }
    S->spos[k] = S->sln[b]; S->sl[b][S->sln[b]++] = k;
}

// slot k of student s from its class to b: the pair counts with his other classes follow (the energy is not updated)
static void cs_reslot(CS *S, int s, int k, int b) {
    int a = S->scl[k];
    for (int x = S->stoff[s]; x < S->stoff[s + 1]; x++) {
        if (x == k) continue;
        int j = S->scl[x];
        cs_half(S, a, j, -1); cs_half(S, j, a, -1); cs_half(S, b, j, 1); cs_half(S, j, b, 1);
    }
    S->cnt[a]--; S->cnt[b]++; S->scl[k] = b;
    int *L = S->sl[a], p = S->spos[k], last = L[--S->sln[a]];   // k leaves a's slots for b's
    L[p] = last; S->spos[last] = p;
    cs_slot(S, b, k);
}

// the classes of student s's slots taking the planned classes Pc[h] at slots Pk[h], h in [h0, h1), into S->sc; their
// conflicts
static long cs_scost(CS *S, int s, int h0, int h1) {
    int k0 = S->stoff[s], m = S->stoff[s + 1] - k0;
    long v = 0;
    for (int x = 0; x < m; x++) S->sc[x] = S->scl[k0 + x];
    for (int h = h0; h < h1; h++) S->sc[S->pk[h] - k0] = S->pc[h];
    for (int x = 0; x < m; x++) {
        int a = S->sc[x], ta = S->ct[a];
        if (ta < 0) continue;
        for (int y = x + 1; y < m; y++) {
            int b = S->sc[y], tb = S->ct[b];
            if (tb >= 0) v += cs_viol(S, D_SAMEATT, ta, cs_room(S, a), tb, cs_room(S, b), 0, 0, 0);
        }
    }
    S->c.work += 1 + m * m / 2;
    return v;
}

// student s's slot k to class b planned from S->pk[*np], and each slot of his under a moved class to that class's
// child of the same subpart with a seat left, the one in fewest conflicts with his classes; 0 when one has none
static int cs_carry(CS *S, int s, int k, int b, int *np) {
    int h0 = *np, k0 = S->stoff[s], k1 = S->stoff[s + 1];
    S->pk[*np] = k; S->pc[(*np)++] = b;
    for (int h = h0; h < *np; h++) {
        int a = S->scl[S->pk[h]], nb = S->pc[h];
        for (int x = k0; x < k1; x++) {
            int j = S->scl[x], best = -1; long bv = 0;
            if (S->par[j] != a) continue;
            for (int y = S->choff[nb]; y < S->choff[nb + 1]; y++) {
                int c = S->ch[y], tc = S->ct[c];
                if (S->sub[c] != S->sub[j] || S->cnt[c] >= S->lim[c]) continue;
                long v = rng_below(&S->c.rng, 64);
                for (int z = k0; z < k1; z++) {
                    int o = S->scl[z], to = S->ct[o];
                    if (z != x && tc >= 0 && to >= 0) v += 64 * cs_viol(S, D_SAMEATT, tc, cs_room(S, c), to, cs_room(S, o), 0, 0, 0);
                }
                S->c.work += k1 - k0;
                if (best < 0 || v < bv) { best = c; bv = v; }
            }
            if (best < 0 || *np == S->pcap) return 0;
            S->pk[*np] = x; S->pc[(*np)++] = best;
        }
    }
    return 1;
}

// a drawn student's class to a drawn sibling with a seat left, or, the sibling full, in exchange with a drawn student
// of it; each carries his classes under the moved one to their counterparts under the new one; priced by their
// conflicts after against before
static void cs_student(CS *S) {
    int s = rng_below(&S->c.rng, S->ns), k0 = S->stoff[s], k1 = S->stoff[s + 1];
    if (k1 == k0) return;
    int k = k0 + rng_below(&S->c.rng, k1 - k0), a = S->scl[k], g = S->gid[a], gn = S->goff[g + 1] - S->goff[g];
    if (gn < 2) return;
    int b = S->gmem[S->goff[g] + rng_below(&S->c.rng, gn)], t = -1, np = 0, n1;
    if (b == a || !cs_carry(S, s, k, b, &np)) return;
    long d = cs_scost(S, s, 0, np) - cs_scost(S, s, 0, 0);
    n1 = np;
    if (S->cnt[b] >= S->lim[b]) {
        if (S->sln[b] == 0) return;
        int k2 = S->sl[b][rng_below(&S->c.rng, S->sln[b])];
        t = S->sst[k2];
        if (!cs_carry(S, t, k2, a, &np)) return;
        d += cs_scost(S, t, n1, np) - cs_scost(S, t, 0, 0);
    }
    d *= S->ws;
    if (!tc_accept(&S->c, d)) return;
    for (int h = 0; h < np; h++) cs_reslot(S, h < n1 ? s : t, S->pk[h], S->pc[h]);
    S->obj += d; S->c.accepted++;
    if (d < 0) S->sgain -= d;
    cs_keep(S);
}

static void cs_move(void *h);
static void cs_ifs(CS *S);

// a student move at its share when no hard constraint is broken, else a class move; every 4096 moves the share follows
// the two kinds' falls per work; every CS_BUMP moves the broken hard distributions weigh more
static void cs_step(void *h) {
    CS *S = h;
    long w0 = S->c.work;
    if (S->ifs && w0 >= S->ifs) {   // the forward search starts only if its start fits (its rounds read their own)
        if (S->c.beste >= CS_H && !tc_fits(&S->c, S->ifs0)) return;
        S->ifs = 0;
        if (S->c.beste >= CS_H) { cs_ifs(S); return; }
    }
    if (S->ns && !S->nhard && rng_unit(&S->c.rng) < S->smix) { cs_student(S); S->swork += S->c.work - w0 + 1; }
    else {
        long e0 = cs_energy(S);
        cs_move(h);
        long e1 = cs_energy(S);
        if (e1 < e0) S->cgain += e0 - e1;
        S->cwork += S->c.work - w0 + 1;
    }
    if (S->nhard && S->c.moves % CS_BUMP == 0)
        for (int c = 0; c < S->m; c++)
            if (S->dreq[c] && S->dval[c]) { S->hw[c]++; S->hard += S->dval[c]; }
    if (S->ns && (S->c.moves & 4095) == 0) {
        double rs = (double)S->sgain / S->swork, rc = (double)S->cgain / S->cwork;
        S->smix = rs > rc ? fmin(0.5, S->smix * 1.25) : fmax(0.02, S->smix / 1.25);
        S->sgain = S->cgain = 0; S->swork = S->cwork = 1;
    }
}

// the free room of i at time t of least penalty, from a random start; -1 when none (or i lists no room: -2)
static int cs_freeroom(CS *S, int i, int t) {
    int n = S->roff[i + 1] - S->roff[i];
    if (n == 0) return -2;
    int best = -1, r0 = rng_below(&S->c.rng, n);
    for (int k = 0; k < n; k++) {
        int r = S->roff[i] + (r0 + k) % n;
        if ((best < 0 || S->rpen[r] < S->rpen[best]) && cs_fits(S, i, t, r, -1)) best = r;
    }
    return best;
}

// the classes of room option r in the way of time t lifted (logged); 0 when the room is unavailable then
static int cs_clear(CS *S, int t, int r) {
    int q = S->rid[r];
    if (cs_unavail(S, q, t)) return 0;
    S->c.work += S->rmn[q];
    for (int k = S->rmn[q] - 1; k >= 0; k--) {
        int o = S->rm[S->rmoff[q] + k];
        if (cs_ovl(S, S->ct[o], t)) { tc_lift_log(&S->c, o); if (k > S->rmn[q]) k = S->rmn[q]; }
    }
    return 1;
}

// j's time with the days, weeks and start of time t; -1 when none
static int cs_alike(const CS *S, int j, int t) {
    for (int b = S->toff[j]; b < S->toff[j + 1]; b++)
        if (S->td[b] == S->td[t] && S->tw[b] == S->tw[t] && S->ts[b] == S->ts[t]) return b;
    return -1;
}

// j's option of room q; -1 when none
static int cs_roomopt(const CS *S, int j, int q) {
    for (int r = S->roff[j]; r < S->roff[j + 1]; r++) if (S->rid[r] == q) return r;
    return -1;
}

// room option r of i at time t when free, else i's free room of least penalty; -1 when none, i listing no room -2
static int cs_keeproom(CS *S, int i, int t, int r) {
    return r >= 0 && cs_fits(S, i, t, r, -1) ? r : cs_freeroom(S, i, t);
}

// i to a drawn time, or kept, with the members of a drawn SameStart, SameTime, SameDays or SameWeeks of its that the
// time would violate, each to a drawn time of its that does not; rooms kept when free, else the free room of least
// penalty. 0 when i has none of these.
static int cs_gmove(CS *S, int i) {
    int c = -1, nc = 0;
    for (int k = S->cdoff[i]; k < S->cdoff[i + 1]; k++) {
        int ty = S->dtype[S->cd[k]];
        if ((ty == D_SAMESTART || ty == D_SAMETIME || ty == D_SAMEDAYS || ty == D_SAMEWEEKS) && rng_below(&S->c.rng, ++nc) == 0)
            c = S->cd[k];
    }
    if (c < 0) return 0;
    int ty = S->dtype[c], t = S->ct[i], r = S->cr[i], nt = S->toff[i + 1] - S->toff[i], ng = 0;
    int t2 = rng_below(&S->c.rng, 2) ? t : S->toff[i] + rng_below(&S->c.rng, nt);
    const int *M = S->dmem + S->doff[c]; int nm = S->doff[c + 1] - S->doff[c];
    int dec = cs_dec(S); long e0 = cs_price(S, dec);
    S->c.nlog = 0;
    tc_lift_log(&S->c, i);
    for (int x = 0; x < nm; x++) {
        int j = M[x], b = S->ct[j], nb = 0, bt = -1;
        if (j == i || b < 0 || !cs_viol(S, ty, t2, -1, b, -1, 0, 0, 0)) continue;
        for (b = S->toff[j]; b < S->toff[j + 1]; b++)
            if (!cs_viol(S, ty, t2, -1, b, -1, 0, 0, 0) && rng_below(&S->c.rng, ++nb) == 0) bt = b;
        S->c.work += S->toff[j + 1] - S->toff[j];
        if (bt < 0) { tc_undo(&S->c); return 1; }
        S->gj[ng] = j; S->gt[ng] = bt; S->gr[ng++] = S->cr[j];
        tc_lift_log(&S->c, j);
    }
    if (ng == 0 && t2 == t) { tc_undo(&S->c); return 1; }
    for (int x = -1; x < ng; x++) {
        int j = x < 0 ? i : S->gj[x], tj = x < 0 ? t2 : S->gt[x], rj = cs_keeproom(S, j, tj, x < 0 ? r : S->gr[x]);
        if (rj == -1) { tc_undo(&S->c); return 1; }
        tc_put_log(&S->c, j, tj, rj < 0 ? -1 : rj);
    }
    if (tc_accept(&S->c, cs_price(S, dec) - e0)) { S->c.accepted++; cs_keep(S); }
    else tc_undo(&S->c);
    return 1;
}

// a class to a drawn time (its room kept when free, else the free room of least penalty) or a drawn room; when none is
// free, the classes in its way in that room move to free rooms at their times, or the one in its way to its old place;
// at share CS_GROUP the group move
static void cs_move(void *h) {
    CS *S = h;
    int i = rng_below(&S->c.rng, S->n);
    if (S->ct[i] < 0 || (rng_unit(&S->c.rng) < CS_GROUP && cs_gmove(S, i))) return;
    int nt = S->toff[i + 1] - S->toff[i], nr = S->roff[i + 1] - S->roff[i], t = S->ct[i], r = S->cr[i];
    int t2 = t, r2 = r;
    if (nr < 2 || (nt > 1 && rng_below(&S->c.rng, 2))) {
        if (nt < 2) return;
        t2 = S->toff[i] + rng_below(&S->c.rng, nt);
        if (t2 == t) return;
    } else {
        r2 = S->roff[i] + rng_below(&S->c.rng, nr);
        if (r2 == r) return;
    }
    int dec = cs_dec(S); long e0 = cs_price(S, dec);
    S->c.nlog = 0;
    tc_lift_log(&S->c, i);
    if (r2 >= 0 && !cs_fits(S, i, t2, r2, -1)) {
        int r3 = r2 == r ? cs_freeroom(S, i, t2) : -1;
        if (r3 >= 0) r2 = r3;
        else if (!cs_clear(S, t2, r2)) { tc_undo(&S->c); return; }
    }
    int nl = S->c.nlog;
    tc_put_log(&S->c, i, t2, r2);
    for (int k = 1; k < nl; k++) {   // the lifted in the way, each to a free room at its time
        int j = S->c.ol[k], tj = S->c.op[k], rj = cs_freeroom(S, j, tj);
        if (rj < 0 && nl == 2 && r >= 0 && (tj = cs_alike(S, j, t)) >= 0 && (rj = cs_roomopt(S, j, S->rid[r])) >= 0
            && !cs_fits(S, j, tj, rj, -1)) rj = -1;
        if (rj < 0) { tc_undo(&S->c); return; }
        tc_put_log(&S->c, j, tj, rj);
    }
    if (tc_accept(&S->c, cs_price(S, dec) - e0)) { S->c.accepted++; cs_keep(S); }
    else tc_undo(&S->c);
}

// a class takes a drawn time in its room; the one class in its way there takes the class's old time when it has it
static void cs_swap(void *h) {
    CS *S = h;
    int i = rng_below(&S->c.rng, S->n);
    if (S->ct[i] < 0 || S->cr[i] < 0) { cs_move(h); return; }
    int nt = S->toff[i + 1] - S->toff[i], t = S->ct[i], r = S->cr[i], q = S->rid[r];
    if (nt < 2) return;
    int t2 = S->toff[i] + rng_below(&S->c.rng, nt);
    if (t2 == t) return;
    const int *L = S->rm + S->rmoff[q];
    int j = -1, nj = 0;
    for (int k = 0; k < S->rmn[q]; k++) if (L[k] != i && cs_ovl(S, S->ct[L[k]], t2)) { j = L[k]; nj++; }
    S->c.work += S->rmn[q];
    if (nj != 1) return;
    int tj = cs_alike(S, j, t);
    if (tj < 0) return;
    int rj = S->cr[j];
    int dec = cs_dec(S); long e0 = cs_price(S, dec);
    S->c.nlog = 0;
    tc_lift_log(&S->c, i); tc_lift_log(&S->c, j);
    if (!cs_fits(S, i, t2, r, -1)) { tc_undo(&S->c); return; }
    tc_put_log(&S->c, i, t2, r);
    if (!cs_fits(S, j, tj, rj, -1)) { tc_undo(&S->c); return; }
    tc_put_log(&S->c, j, tj, rj);
    if (tc_accept(&S->c, cs_price(S, dec) - e0)) { S->c.accepted++; cs_keep(S); }
    else tc_undo(&S->c);
}

// the place of i (unassigned) of least price among those that fit, of a drawn sample of its times; 0 when none
static int cs_place(CS *S, int i) {
    int nt = S->toff[i + 1] - S->toff[i], bt = -1, br = -1, dec = cs_dec(S); long be = 0;
    int samp = nt < 32 ? nt : 32;
    for (int s = 0; s < samp; s++) {
        int t = S->toff[i] + (samp == nt ? s : rng_below(&S->c.rng, nt));
        int r = cs_freeroom(S, i, t);
        if (r == -1) continue;
        if (r == -2) r = -1;
        cs_put(S, i, t, r);
        long e = cs_price(S, dec) * 64 + rng_below(&S->c.rng, 64);
        cs_lift(S, i);
        if (bt < 0 || e < be) { bt = t; br = r; be = e; }
    }
    if (bt < 0) return 0;
    cs_put(S, i, bt, br);
    return 1;
}

// insert-and-eject: an unassigned class into the (time, room) with the fewest classes in the way, which leave, tabu
// at their times for a while; `iters` rounds, none left, the deadline (read every 64 rounds) or a round not fitting
static void cs_eject(void *h, long iters) {
    CS *S = h;
    for (long it = 0; it < iters && S->c.nun > 0 && ((it & 63) || !tc_late()) && tc_fits(&S->c, S->c.most_round); it++) {
        int i = S->c.un[rng_below(&S->c.rng, S->c.nun)];
        if (cs_place(S, i)) continue;
        int bt = -1, br = -1; long bd = 0;
        for (int t = S->toff[i]; t < S->toff[i + 1]; t++) {
            if (S->c.tabu[(long)i * S->maxt + t - S->toff[i]] > S->c.moves) continue;
            for (int r = S->roff[i]; r < S->roff[i + 1]; r++) {
                int q = S->rid[r], nc = 0;
                if (cs_unavail(S, q, t)) continue;
                const int *L = S->rm + S->rmoff[q];
                for (int k = 0; k < S->rmn[q]; k++) nc += cs_ovl(S, S->ct[L[k]], t);
                S->c.work += 1 + S->rmn[q];
                long d = nc * 64L + rng_below(&S->c.rng, 64);
                if (bt < 0 || d < bd) { bt = t; br = r; bd = d; }
            }
        }
        S->c.moves++;
        if (bt < 0) continue;
        int q = S->rid[br];
        for (int k = S->rmn[q] - 1; k >= 0; k--) {
            int o = S->rm[S->rmoff[q] + k];
            if (o < S->n && cs_ovl(S, S->ct[o], bt)) {
                int to = S->ct[o] - S->toff[o];
                cs_lift(S, o);
                S->c.tabu[(long)o * S->maxt + to] = S->c.moves + 10 + rng_below(&S->c.rng, 10);
                if (k > S->rmn[q]) k = S->rmn[q];
            }
        }
        cs_put(S, i, bt, br);
    }
}

static void cs_set(CS *S, const int *T, const int *Rm) {   // the timetable becomes (T, Rm); places that do not fit stay unassigned
    for (int i = 0; i < S->n; i++) if (S->ct[i] >= 0) cs_lift(S, i);
    for (int i = 0; i < S->n; i++) if (T[i] >= 0 && cs_fits(S, i, T[i], Rm[i], -1)) cs_put(S, i, T[i], Rm[i]);
}

// the best timetable and sections; a section moved back only if it fits with what the rest needs (a slot not moved
// back keeps its class, the pairs following it)
static void cs_restore(void *h) {
    CS *S = h;
    for (int i = 0; i < S->n; i++) if (S->ct[i] >= 0) cs_lift(S, i);
    for (int s = 0; s < S->ns; s++)
        for (int k = S->stoff[s]; k < S->stoff[s + 1]; k++)
            if (S->scl[k] != S->bscl[k] && tc_fits(&S->c, S->rslot + S->rtail)) cs_reslot(S, s, k, S->bscl[k]);
    cs_set(S, S->c.bp, S->c.br);
}

// the slot of key in the statistics' table: its own, or the empty one where it goes
static long cs_hslot(const CS *S, uint64_t key) {
    long y = (long)((key * 0x9E3779B97F4A7C15ULL) >> 20) & (S->hcap - 1);
    while (S->hk[y] && S->hk[y] != key) y = (y + 1) & (S->hcap - 1);
    return y;
}

// the count of time u displacing time v (conflict-based statistics), raised by add
static int cs_cbs(CS *S, int u, int v, int add) {
    if (add && 2 * (S->hn + 1) > S->hcap) {   // the table doubled
        uint64_t *k0 = S->hk; int *v0 = S->hv; long c0 = S->hcap;
        S->hcap = c0 ? 2 * c0 : 1 << 16; S->hn = 0;
        S->hk = calloc(S->hcap, sizeof(uint64_t)); S->hv = calloc(S->hcap, sizeof(int));
        for (long x = 0; x < c0; x++)
            if (k0[x]) { long y = cs_hslot(S, k0[x]); S->hk[y] = k0[x]; S->hv[y] = v0[x]; S->hn++; }
        free(k0); free(v0);
    }
    if (!S->hcap) return 0;
    uint64_t key = ((uint64_t)u << 32 | (uint32_t)v) + 1;
    long y = cs_hslot(S, key);
    S->c.work++;
    if (!S->hk[y]) { if (!add) return 0; S->hk[y] = key; S->hn++; }
    return S->hv[y] += add;
}

// the assigned classes that i at time t (part 1: the required distributions not reading rooms) or at t in room option r
// (part 2: the room's classes overlapping t, the required SameRoom, DifferentRoom and SameAttendees) would break a hard
// constraint with, appended to S->qj at *nq
static void cs_hits(CS *S, int i, int t, int r, int part, int *nq) {
    int ra = r < 0 ? -1 : S->rid[r];
    if (part == 2 && r >= 0) {
        const int *L = S->rm + S->rmoff[ra];
        for (int k = 0; k < S->rmn[ra]; k++) if (L[k] != i && cs_ovl(S, S->ct[L[k]], t)) S->qj[(*nq)++] = L[k];
        S->c.work += 1 + S->rmn[ra];
    }
    for (int k = S->cdoff[i]; k < S->cdoff[i + 1]; k++) {
        int c = S->cd[k], ty = S->dtype[c];
        if (!S->dreq[c] || ty >= D_MAXDAYS || (part == 2) != (ty == D_SAMEROOM || ty == D_DIFFROOM || ty == D_SAMEATT)) continue;
        const int *M = S->dmem + S->doff[c]; int nm = S->doff[c + 1] - S->doff[c];
        for (int x = 0; x < nm; x++) {
            int j = M[x], b = S->ct[j];
            if (j != i && b >= 0 && cs_viol(S, ty, t, ra, b, cs_room(S, j), S->cdpos[k], x, S->dp1[c])) S->qj[(*nq)++] = j;
        }
        S->c.work += nm;
    }
}

// the weight of the conflicts qj[q0, q1) of time t: each one plus the times t displaced its present time before
static long cs_qw(CS *S, int t, int q0, int q1) {
    long w = 0;
    for (int x = q0; x < q1; x++) w += 1 + cs_cbs(S, t, S->ct[S->qj[x]], 0);
    return w;
}

// i takes time t in room option r (-1: none): its conflicts unassigned, counted against t; then the other assigned
// members of a required distribution of its other kinds that it breaks, drawn, until none is broken (i itself last)
static void cs_take(CS *S, int i, int t, int r) {
    int nq = 0;
    cs_hits(S, i, t, -1, 1, &nq); cs_hits(S, i, t, r, 2, &nq);
    for (int x = 0; x < nq; x++) { int j = S->qj[x]; if (S->ct[j] >= 0) { cs_cbs(S, t, S->ct[j], 1); cs_lift(S, j); } }
    cs_put(S, i, t, r);
    for (int k = S->cdoff[i]; k < S->cdoff[i + 1]; k++) {
        int c = S->cd[k];
        if (!S->dreq[c] || S->dtype[c] < D_MAXDAYS) continue;
        const int *M = S->dmem + S->doff[c]; int nm = S->doff[c + 1] - S->doff[c];
        while (S->dval[c] > 0) {
            int j = -1, nj = 0;
            for (int x = 0; x < nm; x++) if (M[x] != i && S->ct[M[x]] >= 0 && rng_below(&S->c.rng, ++nj) == 0) j = M[x];
            if (j < 0) { cs_lift(S, i); return; }
            cs_cbs(S, t, S->ct[j], 1); cs_lift(S, j);
        }
    }
}

// UniTime's iterative forward search (an import): from the walk's best, the classes breaking a required distribution
// unassigned; then, until every class is placed (CS_IFS rounds a class at most, or the deadline), the hardest of
// a drawn few unassigned classes (fewest values per required distribution) takes its value of the least conflict
// weight (cs_qw), ties to the lowest time and room penalty, at share CS_WALK a drawn value, its conflicts unassigned;
// a round only if it fits with the last keep
static void cs_ifs(CS *S) {
    int n = S->n;
    if (!S->qj) {
        S->qj = malloc(sizeof(int) * (n + S->doff[S->m] + 1)); S->hd = malloc(sizeof(double) * n);
        for (int i = 0; i < n; i++) {
            int h = 0;
            for (int k = S->cdoff[i]; k < S->cdoff[i + 1]; k++) h += S->dreq[S->cd[k]];
            int nr = S->roff[i + 1] - S->roff[i];
            S->hd[i] = (double)(S->toff[i + 1] - S->toff[i]) * (nr ? nr : 1) / (1 + h);
        }
    }
    cs_restore(S);
    for (int c = 0; c < S->m; c++) {
        if (!S->dreq[c] || !S->dval[c]) continue;
        const int *M = S->dmem + S->doff[c]; int nm = S->doff[c + 1] - S->doff[c];
        for (int x = 0; x < nm && S->dval[c]; x++) {
            int i = M[x], a = S->ct[i], v = 0;
            if (a < 0) continue;
            if (S->dtype[c] >= D_MAXDAYS) { cs_lift(S, i); continue; }
            for (int y = 0; y < nm && !v; y++)
                v = y != x && S->ct[M[y]] >= 0 && cs_viol(S, S->dtype[c], a, cs_room(S, i), S->ct[M[y]], cs_room(S, M[y]), x, y, S->dp1[c]);
            if (v) cs_lift(S, i);
        }
    }
    for (long it = 0; it < (long)CS_IFS * n && S->c.nun && ((it & 63) || !tc_late()) && tc_fits(&S->c, S->ifsr); it++) {
        int i = -1;
        for (int d = 0; d < 8; d++) { int j = S->c.un[rng_below(&S->c.rng, S->c.nun)]; if (i < 0 || S->hd[j] < S->hd[i]) i = j; }
        int nt = S->toff[i + 1] - S->toff[i], nr = S->roff[i + 1] - S->roff[i], bt = -1, br = -1;
        long be = 0;
        if (rng_unit(&S->c.rng) < CS_WALK) {
            bt = S->toff[i] + rng_below(&S->c.rng, nt);
            br = nr ? S->roff[i] + rng_below(&S->c.rng, nr) : -1;
            if (br >= 0 && cs_unavail(S, S->rid[br], bt)) bt = -1;
        } else
            for (int t = S->toff[i]; t < S->toff[i + 1]; t++) {
                int nq = 0;
                cs_hits(S, i, t, -1, 1, &nq);
                long w1 = cs_qw(S, t, 0, nq);
                if (bt >= 0 && (w1 << 24) > be) continue;
                for (int r = nr ? S->roff[i] : -1; r < (nr ? S->roff[i + 1] : 0); r++) {
                    if (r >= 0 && cs_unavail(S, S->rid[r], t)) continue;
                    int nq2 = nq;
                    cs_hits(S, i, t, r, 2, &nq2);
                    long soft = S->wt * S->tpen[t] + (r >= 0 ? S->wr * S->rpen[r] : 0);
                    if (soft >= 1 << 19) soft = (1 << 19) - 1;
                    long e = ((w1 + cs_qw(S, t, nq, nq2)) << 24) + (soft << 4) + rng_below(&S->c.rng, 16);
                    if (bt < 0 || e < be) { bt = t; br = r; be = e; }
                }
            }
        S->c.moves++;
        if (bt >= 0) cs_take(S, i, bt, br);
    }
    cs_keep(S);
}

static double cs_search(void *h) { return cs_energy(h); }
static long cs_book(void *h) { return cs_energy(h); }

// the fold: a drawn half of the classes placed differently in (fp, fr) take those places (classes in the way lifted),
// the lifted placed again by insert-and-eject
static void cs_cross(void *h) {
    CS *S = h;
    const int *T = S->c.fp, *Rm = S->c.fr;
    for (int i = 0; i < S->n; i++) {
        if (T[i] < 0 || (T[i] == S->ct[i] && Rm[i] == S->cr[i]) || !rng_below(&S->c.rng, 2)) continue;
        if (S->ct[i] >= 0) cs_lift(S, i);
        if (Rm[i] >= 0) {
            int q = S->rid[Rm[i]];
            for (int k = S->rmn[q] - 1; k >= 0; k--) {
                int o = S->rm[S->rmoff[q] + k];
                if (cs_ovl(S, S->ct[o], T[i])) { cs_lift(S, o); if (k > S->rmn[q]) k = S->rmn[q]; }
            }
        }
        if (cs_fits(S, i, T[i], Rm[i], -1)) cs_put(S, i, T[i], Rm[i]);
    }
    S->c.work += S->n;
}

static inline long cs_max(long x, long y) { return x > y ? x : y; }

// class i's room checks: the most of one (1 + the classes listing the room), their sum (a free room), the most classes
// a room of it holds (a room's list holds at most the classes that list it)
static void cs_rooms(const CS *S, int i, long *fm, long *fr, long *cm) {
    *fm = *fr = *cm = 0;
    for (int r = S->roff[i]; r < S->roff[i + 1]; r++) {
        long q = S->rmoff[S->rid[r] + 1] - S->rmoff[S->rid[r]];
        *fr += 1 + q; *fm = cs_max(*fm, 1 + q); *cm = cs_max(*cm, q);
    }
}

// the most work of a unit (tc_fits), from the instance alone. A put or lift of class i: 2 + its student pairs + the
// members of its pairwise distributions + its non-pairwise ones' recount (members, and per member its weeks x days).
// Its student pairs: without students the given ones; with them a slot keeps its subpart (a sibling shares it, a
// carried class takes one of the same), so i pairs only with its given classes and the classes of the subparts that a
// student holding i's subpart holds in another slot. A room check: 1 + the room's classes; a free room: the sum over
// i's rooms. A class move: i lifted, a room check, a free room, a room cleared (its classes scanned and lifted), i and
// the lifted put (each after a free room and a check), then the keep (cs_keep's copy of the sections) or the undo of
// every logged lift and put; a group move: the members' times scanned and lifted, each put after a check and a free
// room, kept or undone; the swap: a room scanned, two lifted, checked, put, kept or undone; a student move: at most
// pcap planned slots, each a class's children scanned over a student's slots, four schedules priced, each planned slot
// moved (four pair-list searches over the student's other slots) and the keep. A round of insert-and-eject: the
// sampled places (a free room, a put and a lift each) and the put, or the samples, every (time, room) scanned, the
// room's classes lifted and the put. The restore: every class lifted, then checked and put; each section moved back
// is read on its own (cs_restore). The cross: each class lifted at most twice, checked and put once, and n. The
// forward search's start: the restore, the breaking classes lifted, the keep; its round: each time priced (its
// required distributions' members, a statistic each) in each room (the room's classes and the room kinds' members,
// a statistic each), then the conflicts lifted (a statistic each), the put, the group distributions' members lifted.
static void cs_most(CS *S, const int *soff, const int *sj) {
    int n = S->n, ns = S->ns;
    long Mm = S->pcap / 2, *a = malloc(sizeof(long) * (n + 1)), *u = malloc(sizeof(long) * (n + 1)),
         *P = malloc(sizeof(long) * (n + 1)), *gq = malloc(sizeof(long) * (n + 1));
    for (int i = 0; i < n; i++) a[i] = soff[i + 1] - soff[i];
    if (ns) {
        int nk = 1, ny = S->stoff[ns];
        for (int i = 0; i < n; i++) if (S->sub[i] >= nk) nk = S->sub[i] + 1;
        int *ko = calloc(nk + 1, sizeof(int)), *co = calloc(nk + 1, sizeof(int)), *at = malloc(sizeof(int) * nk),
            *mark = malloc(sizeof(int) * nk), *ks = malloc(sizeof(int) * (ny + 1)), *kc = malloc(sizeof(int) * (n + 1));
        for (int k = 0; k < ny; k++) ko[S->sub[S->scl[k]] + 1]++;
        for (int i = 0; i < n; i++) co[S->sub[i] + 1]++;
        for (int K = 0; K < nk; K++) { ko[K + 1] += ko[K]; co[K + 1] += co[K]; mark[K] = -1; }
        memcpy(at, ko, sizeof(int) * nk);
        for (int k = 0; k < ny; k++) ks[at[S->sub[S->scl[k]]]++] = k;
        memcpy(at, co, sizeof(int) * nk);
        for (int i = 0; i < n; i++) kc[at[S->sub[i]]++] = i;
        for (int K = 0; K < nk; K++) {   // the subparts held besides a slot of subpart K, and their classes
            long z = 0;
            for (int y = ko[K]; y < ko[K + 1]; y++)
                for (int k = ks[y], s = S->sst[k], x = S->stoff[s]; x < S->stoff[s + 1]; x++) {
                    int K2 = S->sub[S->scl[x]];
                    if (x != k && mark[K2] != K) { mark[K2] = K; z += co[K2 + 1] - co[K2]; }
                }
            for (int y = co[K]; y < co[K + 1]; y++) {   // and the given pairs outside them
                int b = kc[y]; long e = z;
                for (int x = soff[b]; x < soff[b + 1]; x++) e += mark[S->sub[sj[x]]] != K;
                a[b] = e < n ? e : n;
            }
        }
        free(ko); free(co); free(at); free(mark); free(ks); free(kc);
    }
    for (int i = 0; i < n; i++) {
        gq[i] = 0;
        for (int t = S->toff[i]; t < S->toff[i + 1]; t++)
            gq[i] = cs_max(gq[i], (long)__builtin_popcountll(S->tw[t]) * __builtin_popcount((unsigned)S->td[t]));
    }
    long U = 0, Ax = 0, Fx = 0, FRx = 0, Cx = 0, CHm = 0, su = 0, sf = 0, KP = ns ? S->stoff[ns] / 64 : 0;
    for (int i = 0; i < n; i++) {
        long p = 0, g = 0, fm, fr, cm;
        for (int k = S->cdoff[i]; k < S->cdoff[i + 1]; k++) {
            int c = S->cd[k];
            if (S->dtype[c] < D_MAXDAYS) { p += S->doff[c + 1] - S->doff[c]; continue; }
            g += S->doff[c + 1] - S->doff[c];
            if (S->dtype[c] != D_MAXDAYS) for (int x = S->doff[c]; x < S->doff[c + 1]; x++) g += gq[S->dmem[x]];
        }
        P[i] = p; u[i] = 2 + a[i] + p + g;
        cs_rooms(S, i, &fm, &fr, &cm);
        U = cs_max(U, u[i]); Ax = cs_max(Ax, a[i]); Fx = cs_max(Fx, fm); FRx = cs_max(FRx, fr); Cx = cs_max(Cx, cm);
        CHm = cs_max(CHm, S->choff[i + 1] - S->choff[i]);
        su += u[i]; sf += fm + u[i];
    }
    long mv = 0, rd = 0, fs = 0, RS = 4 * (Mm - 1) * (1 + Ax);
    for (int i = 0; i < n; i++) {
        long fm, fr, cm, nt = S->toff[i + 1] - S->toff[i], nr = S->roff[i + 1] - S->roff[i], samp = nt < 32 ? nt : 32;
        long sm = 0, ng = 0;
        cs_rooms(S, i, &fm, &fr, &cm);
        for (int k = S->cdoff[i]; k < S->cdoff[i + 1]; k++) {
            int c = S->cd[k], ty = S->dtype[c], nm = S->doff[c + 1] - S->doff[c];
            if (ty == D_SAMESTART || ty == D_SAMETIME || ty == D_SAMEDAYS || ty == D_SAMEWEEKS) sm = cs_max(sm, nm);
            if (S->dreq[c] && ty >= D_MAXDAYS) ng += nm;
        }
        mv = cs_max(mv, 2 * u[i] + fm + fr + cm * (1 + 2 * U + FRx + Fx) + cs_max(KP, (2 + 2 * cm) * U));
        mv = cs_max(mv, sm * (S->maxt + U) + sm * (Fx + FRx + U) + cs_max(KP, 2 * sm * U));
        rd = cs_max(rd, cs_max(samp * (fr + 2 * u[i]) + u[i], samp * fr + nt * fr + cm * U + u[i]));
        fs = cs_max(fs, nt * (2 * P[i] + 2 * fr + 2 * cs_max(nr, 1) * P[i]) + P[i] + 1 + cm + (cm + P[i]) * (1 + U) + u[i]
                        + ng * (1 + U) + U);
    }
    mv = cs_max(mv, Cx + 4 * U + 2 * Fx + cs_max(KP, 4 * U));
    if (ns) mv = cs_max(mv, S->pcap * CHm * Mm + 4 * (1 + Mm * Mm / 2) + S->pcap * RS + KP);
    S->c.most_move = mv;
    S->c.most_round = rd;
    S->c.most_restore = su + sf;
    S->c.most_cross = 2 * su + sf + n;
    S->rslot = RS;
    S->rtail = sf + cs_max(S->c.most_cross, su + KP);
    S->ifs0 = S->c.most_restore + su + KP;
    S->ifsr = fs + KP;
    free(a); free(u); free(P); free(gq);
}

void *pfa_cs_new(int n, int R, int W, int D, const int *toff, const uint64_t *tw, const int *td, const int *ts,
                 const int *tl, const int *tpen, const int *roff, const int *rid, const int *rpen, const int *uoff,
                 const uint64_t *uw, const int *ud, const int *us, const int *ul, const int *trav, int m, const int *dtype,
                 const int *dreq, const int *dpen, const int *dp1, const int *dp2, const int *doff, const int *dmem,
                 const int *soff, const int *sj, const int *sw, const int *wts, int ns, const int *stoff, const int *scl,
                 const int *gid, const int *goff, const int *gmem, const int *par, const int *lim, const int *sub, uint64_t seed,
                 double T0, double T1, double TR, double mix, long cycle, long ifs) {
    CS *S = calloc(1, sizeof(CS));
    S->ifs = ifs;
    S->n = n; S->R = R; S->W = W; S->D = D;
    S->toff = toff; S->tw = tw; S->td = td; S->ts = ts; S->tl = tl; S->tpen = tpen; S->roff = roff; S->rid = rid; S->rpen = rpen;
    S->uoff = uoff; S->uw = uw; S->ud = ud; S->us = us; S->ul = ul; S->trav = trav;
    S->m = m; S->dtype = dtype; S->dreq = dreq; S->dpen = dpen; S->dp1 = dp1; S->dp2 = dp2; S->doff = doff; S->dmem = dmem;
    S->aj = malloc(sizeof(int *) * n); S->aw = malloc(sizeof(int *) * n); S->an = malloc(sizeof(int) * n); S->acap = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) {
        int d = soff[i + 1] - soff[i];
        S->an[i] = d; S->acap[i] = d + 4;
        S->aj[i] = malloc(sizeof(int) * S->acap[i]); S->aw[i] = malloc(sizeof(int) * S->acap[i]);
        memcpy(S->aj[i], sj + soff[i], sizeof(int) * d); memcpy(S->aw[i], sw + soff[i], sizeof(int) * d);
    }
    S->ns = ns; S->stoff = stoff; S->gid = gid; S->goff = goff; S->gmem = gmem; S->par = par; S->lim = lim; S->sub = sub;
    S->choff = calloc(n + 2, sizeof(int)); S->ch = malloc(sizeof(int) * (n + 1));
    for (int i = 0; i < n; i++) if (par[i] >= 0) S->choff[par[i] + 2]++;
    for (int i = 0; i < n; i++) S->choff[i + 2] += S->choff[i + 1];
    for (int i = 0; i < n; i++) if (par[i] >= 0) S->ch[S->choff[par[i] + 1]++] = i;
    S->pcap = 1;
    for (int x = 0; x < ns; x++) if (stoff[x + 1] - stoff[x] > S->pcap) S->pcap = stoff[x + 1] - stoff[x];
    S->sc = malloc(sizeof(int) * S->pcap); S->pcap *= 2;
    S->pk = malloc(sizeof(int) * S->pcap); S->pc = malloc(sizeof(int) * S->pcap);
    S->scl = malloc(sizeof(int) * (stoff[ns] + 1)); S->bscl = malloc(sizeof(int) * (stoff[ns] + 1)); S->cnt = calloc(n, sizeof(int));
    memcpy(S->scl, scl, sizeof(int) * stoff[ns]); memcpy(S->bscl, scl, sizeof(int) * stoff[ns]);
    for (int k = 0; k < stoff[ns]; k++) S->cnt[scl[k]]++;
    S->sl = calloc(n, sizeof(int *)); S->sln = calloc(n, sizeof(int)); S->slcap = calloc(n, sizeof(int));
    S->spos = malloc(sizeof(int) * (stoff[ns] + 1)); S->sst = malloc(sizeof(int) * (stoff[ns] + 1));
    for (int s = 0; s < ns; s++) for (int k = stoff[s]; k < stoff[s + 1]; k++) { S->sst[k] = s; cs_slot(S, scl[k], k); }
    S->smix = 0.3; S->swork = S->cwork = 1;
    S->wt = wts[0]; S->wr = wts[1]; S->wd = wts[2]; S->ws = wts[3];
    S->maxt = 1;
    for (int i = 0; i < n; i++) if (toff[i + 1] - toff[i] > S->maxt) S->maxt = toff[i + 1] - toff[i];
    long ws = S->wt + S->wr + S->wd + S->ws;
    tc_init(&S->c, n, 1, seed, T0 * ws, T1 * ws, TR * ws, mix, cycle);
    S->c.put = cs_put; S->c.lift = cs_lift; S->c.keep = cs_keep; S->c.restore = cs_restore; S->c.cross = cs_cross;
    S->c.eject = cs_eject; S->c.move = cs_step; S->c.move2 = cs_swap; S->c.search = cs_search; S->c.book = cs_book;
    S->cdoff = calloc(n + 1, sizeof(int));
    for (int k = 0; k < doff[m]; k++) S->cdoff[dmem[k] + 1]++;
    for (int i = 0; i < n; i++) S->cdoff[i + 1] += S->cdoff[i];
    S->cd = malloc(sizeof(int) * (doff[m] + 1)); S->cdpos = malloc(sizeof(int) * (doff[m] + 1));
    int *fill = calloc(n, sizeof(int));
    for (int c = 0; c < m; c++)
        for (int k = doff[c]; k < doff[c + 1]; k++) { int i = dmem[k], at = S->cdoff[i] + fill[i]++; S->cd[at] = c; S->cdpos[at] = k - doff[c]; }
    S->rmoff = calloc(R + 1, sizeof(int)); S->rmn = calloc(R, sizeof(int));
    for (int i = 0; i < n; i++) {   // a room's list holds at most the classes that list it
        for (int r = roff[i]; r < roff[i + 1]; r++) fill[rid[r]] = 0;
        for (int r = roff[i]; r < roff[i + 1]; r++) if (!fill[rid[r]]) { fill[rid[r]] = 1; S->rmoff[rid[r] + 1]++; }
    }
    free(fill);
    for (int q = 0; q < R; q++) S->rmoff[q + 1] += S->rmoff[q];
    S->rm = malloc(sizeof(int) * (S->rmoff[R] + 1)); S->rmpos = malloc(sizeof(int) * n);
    S->dval = calloc(m + 1, sizeof(long)); S->hw = malloc(sizeof(long) * (m + 1));
    for (int c = 0; c < m; c++) S->hw[c] = 1;
    S->ct = malloc(sizeof(int) * n); S->cr = malloc(sizeof(int) * n);
    S->gj = malloc(sizeof(int) * n); S->gt = malloc(sizeof(int) * n); S->gr = malloc(sizeof(int) * n);
    tc_items(&S->c, n, S->ct, S->cr, S->maxt);
    cs_most(S, soff, sj);   // the most work of each unit, set before insert-and-eject reads it
    // the greedy start: classes with the fewest times first, each at its place of least energy
    int *ord = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) ord[i] = i;
    for (int i = 1; i < n; i++) {   // insertion by (times x rooms), random ties by the drawn key
        int x = ord[i], j = i; long kx = (long)(toff[x + 1] - toff[x]) * (roff[x + 1] - roff[x] + 1);
        while (j > 0 && (long)(toff[ord[j - 1] + 1] - toff[ord[j - 1]]) * (roff[ord[j - 1] + 1] - roff[ord[j - 1]] + 1) > kx) { ord[j] = ord[j - 1]; j--; }
        ord[j] = x;
    }
    for (int k = 0; k < n && ((k & 63) || !tc_late()); k++) cs_place(S, ord[k]);   // to the deadline
    free(ord);
    S->c.beste = CS_U * (n + 1);
    cs_eject(S, 200L * n);
    cs_keep(S);
    return S;
}

void pfa_cs_free(void *h) {
    CS *S = h;
    free(S->cdoff); free(S->cd); free(S->cdpos); free(S->rmoff); free(S->rm); free(S->rmn); free(S->rmpos); free(S->dval); free(S->hw);
    free(S->ct); free(S->cr); free(S->buf); free(S->gj); free(S->gt); free(S->gr);
    for (int i = 0; i < S->n; i++) { free(S->aj[i]); free(S->aw[i]); }
    free(S->aj); free(S->aw); free(S->an); free(S->acap); free(S->scl); free(S->bscl); free(S->cnt);
    for (int i = 0; i < S->n; i++) free(S->sl[i]);
    free(S->sl); free(S->sln); free(S->slcap); free(S->spos); free(S->sst);
    free(S->choff); free(S->ch); free(S->pk); free(S->pc); free(S->sc); free(S->hk); free(S->hv); free(S->qj); free(S->hd);
    tc_free(&S->c); free(S);
}

// the walk restarted from the timetable (T, Rm): places that do not fit unassigned, then insert-and-eject; it is the best
void pfa_cs_load(void *h, const int *T, const int *Rm) {
    CS *S = h;
    cs_set(S, T, Rm);
    cs_eject(S, 200L * S->n);
    S->c.beste = CS_U * (S->n + 2);
    cs_keep(S);
}

long pfa_cs_work(void *h) { return ((Tc *)h)->work; }
void pfa_cs_books(void *h, int64_t *out) { tc_books(h, out); }
long pfa_cs_best(void *h, int *T, int *Rm) { return tc_best(h, T, Rm); }
long pfa_cs_sections(void *h, int *out) { CS *S = h; memcpy(out, S->bscl, sizeof(int) * S->stoff[S->ns]); return S->c.beste; }
long pfa_cs_slice(void *h, long left) { return tc_slice(h, left); }
int pfa_cs_fold(void *h, const int *T, const int *Rm, long left) { return tc_fold(h, T, Rm, left); }

// a timetable's terms recomputed from empty: out = objective, hard violations, unassigned, room clashes; and the parts
// (time, room, distribution, student) unweighted
void pfa_cs_check(void *h, const int *T, const int *Rm, int64_t *out) {
    CS *S = h;
    for (int i = 0; i < S->n; i++) if (S->ct[i] >= 0) cs_lift(S, i);
    long clash = 0;
    for (int i = 0; i < S->n; i++) {
        if (T[i] < 0) continue;
        if (!cs_fits(S, i, T[i], Rm[i], -1)) clash++;
        cs_put(S, i, T[i], Rm[i]);
    }
    out[0] = S->obj; out[1] = S->nhard; out[2] = S->c.nun; out[3] = clash;
}

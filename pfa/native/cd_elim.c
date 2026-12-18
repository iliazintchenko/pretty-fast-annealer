// Preprocessing of the hard clauses before the conflict-driven kernel is loaded: unit propagation at level 0,
// equivalent-literal substitution, bounded variable elimination by clause distribution (Davis and Putnam's resolution
// step as SatELite bounds it: Eén and Biere, SAT 2005), backward subsumption and self-subsuming resolution.
// A literal is 2·variable + (1 if negated), as in cd.c. The clauses live in one arena of 32-bit words: a header (size
// and flags), a signature (the set of the clause's variables mod 32), the literals; a clause that loses a literal
// leaves a filler word behind it, so the arena can still be walked. Every literal has the list of the clauses holding
// it, in one pool; a list that outgrows its place moves to the pool's end. Dead clauses leave the lists when a list
// is next read; cnt holds the live count.
// Elimination replaces a variable's clauses with their non-tautological resolvents only if the clause count does
// not grow and no resolvent exceeds el_len literals. Try the least product of the two occurrence counts first,
// retrying a variable when its counts change. Variables in soft clauses are frozen and never eliminated.
// Check a new or shortened clause c against the clauses of its least frequent variable. A clause containing all
// of c dies. One containing all of c with one literal negated loses that literal.
// The work is counted in literals read and written (ticks; the loop charges them to its clock) and stops at el_effort
// times the formula's literals and clauses and at el_cap whatever the size, or earlier when a stretch of it equal to
// the formula's size has removed fewer than one variable in el_yield.
// Equivalent literals (MaxPre's and Lingeling's substitution): the strongly connected components of the implication
// graph of the two-literal clauses (Tarjan's) are classes of equal literals; each variable of a class but one, a
// frozen one where the class has one, is replaced in every clause by the class's literal (a frozen variable is never
// replaced). Made before the elimination and again after it, while it replaces any, up to el_rounds times; the
// first round only where it replaces one variable in el_eqshare or more, a later one in el_yield, and only on
// formulas of el_eqlits literals or more (on smaller ones the conflict-driven side is fast already, and the
// substitution only moves its path).
// Reconstruction: for an eliminated variable the clauses of its side with fewer literals go on a stack, the variable's
// literal first, then the unit of the other literal; for a replaced variable y equal to the literal r, the clauses
// y or not r and not y or r, y's literal first. el_replay reads the stack from the end and makes the first literal of
// every clause the assignment falsifies true: a model of what is left becomes one of the original clauses.
// Every clause left is implied by the original ones, so an assignment satisfying those satisfies what is left.
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EL_DEAD 1u                 // header flags; the size is the header >> EL_SHIFT
#define EL_QUEUED 2u               // waiting for the backward check
#define EL_SHIFT 2
#define EL_FILL UINT32_MAX         // the word a removed literal leaves; no header has this value

static const int el_len = 100;         // the longest resolvent
static const int el_pairs = 2000;      // pairs of clauses tried for one variable, beyond its clauses
static const int el_occ = 100;         // the most clauses either literal of an eliminated variable may be in, unless the other is in none
static const double el_effort = 20;    // the work limit: literals read and written per literal and clause of the formula
static const uint64_t el_floor = 20000000, el_cap = 500000000;   // and at least, at most this many
static const double el_subshare = 0.5; // the share of the limit the backward checks may take
static const int el_yield = 1000;      // elimination stops when work equal to the formula's size removed fewer than one variable in this many
static const int el_sublen = 100;      // a clause longer than this is not read by a backward check (its signature has every bit set)
static const int el_rounds = 3;        // the substitution's rounds, each followed by the elimination
static const int64_t el_eqlits = 1 << 21;   // the substitution is made on formulas of this many literals or more
static const int64_t el_eqshare = 5;   // its first round only where it replaces one variable in this many or more

typedef struct { uint64_t at; uint32_t n, cap; } ELOcc;

typedef struct EL {
    int n, ok, kn, sub;            // variables, 0 once refuted, variables left for the kernel, clauses are queued for the backward check
    uint32_t *arena; uint64_t na, acap;
    ELOcc *occ; uint32_t *pool; uint64_t npool, pcap;   // per literal: the clauses holding it
    uint32_t *cnt;                 // per literal: the live ones
    uint8_t *val;                  // per literal: 0 false, 1 true, 2 unassigned
    uint8_t *frozen, *gone;        // per variable: never eliminated; eliminated
    int32_t *o2k, *k2o;            // the kernel's variable of an original one (-1: none), and back
    int32_t *trail; int ntrail, qhead;
    int32_t *ext; uint64_t next, extcap;                // the stack: clauses as [literals, the witness first][length]
    int32_t *heap, *hpos; int nheap; uint64_t *score;   // the variables to try, least score first
    int32_t *touched; int ntouched; uint8_t *tflag;     // variables whose counts changed since the heap was put right
    uint32_t *queue; uint64_t nq, qat, qcap;            // clauses waiting for the backward check
    uint32_t *mark, stamp;         // per literal
    int32_t *res; uint64_t nres, rescap;                // resolvents during elimination, occurrence index during subsumption
    uint64_t work, budget, sub_ticks, sub_budget;      // literals read and their limit; of them by the backward checks, and theirs
    WorkLimit limit; int cut;      // a cut discards the unfinished kernel
    uint32_t *graph;               // equivalence scratch, owned here so a cut can free it
    double deadline;              // process CPU, zero if unlimited. The caller discards the entire arena at expiry.
    int64_t live, lits, fixed, eliminated;
} EL;

#define EL_FIT(p, cap, need) do { if ((uint64_t)(need) > (uint64_t)(cap)) { (cap) = 2 * (need) + 2; \
    (p) = realloc((p), (size_t)(cap) * sizeof *(p)); assert(p); } } while (0)

static inline uint32_t el_newstamp(EL *E) {
    if (++E->stamp == 0) { memset(E->mark, 0, 2 * (size_t)E->n * sizeof *E->mark); E->stamp = 1; }
    return E->stamp;
}
static inline uint32_t el_sig(const int32_t *l, uint32_t n) {
    uint32_t s = 0;
    for (uint32_t i = 0; i < n; i++) s |= 1u << ((l[i] >> 1) & 31);
    return s;
}
static inline void el_touch(EL *E, int v) { if (!E->tflag[v]) { E->tflag[v] = 1; E->touched[E->ntouched++] = v; } }

// ---- the heap ---------------------------------------------------------------------------------------------------
static inline void el_up(EL *E, int i) {
    int32_t *h = E->heap, v = h[i]; uint64_t s = E->score[v];
    while (i > 0) { int p = (i - 1) >> 1; if (E->score[h[p]] <= s) break; h[i] = h[p]; E->hpos[h[i]] = i; i = p; }
    h[i] = v; E->hpos[v] = i;
}
static inline void el_down(EL *E, int i) {
    int32_t *h = E->heap, v = h[i]; uint64_t s = E->score[v];
    for (;;) {
        int c = 2 * i + 1;
        if (c >= E->nheap) break;
        if (c + 1 < E->nheap && E->score[h[c + 1]] < E->score[h[c]]) c++;
        if (E->score[h[c]] >= s) break;
        h[i] = h[c]; E->hpos[h[i]] = i; i = c;
    }
    h[i] = v; E->hpos[v] = i;
}
static inline int el_can(const EL *E, int v) { return !E->frozen[v] && !E->gone[v] && E->val[2 * v] == 2; }
// The touched variables' scores renewed, each put in the heap or moved in it.
static int el_flush(EL *E) {
    WORK_ADD(E, (uint64_t)E->ntouched);
    for (int i = 0; i < E->ntouched; i++) {
        if (i && ms_poll(E->deadline, i)) return 0;
        int v = E->touched[i];
        E->tflag[v] = 0;
        if (!el_can(E, v)) continue;
        E->score[v] = (uint64_t)E->cnt[2 * v] * E->cnt[2 * v + 1];
        if (E->hpos[v] < 0) { E->heap[E->nheap] = v; E->hpos[v] = E->nheap++; }
        el_up(E, E->hpos[v]); el_down(E, E->hpos[v]);
    }
    E->ntouched = 0;
    return 1;
}
static inline int el_pop(EL *E) {
    int v = E->heap[0];
    E->hpos[v] = -1;
    if (--E->nheap) { E->heap[0] = E->heap[E->nheap]; E->hpos[E->heap[0]] = 0; el_down(E, 0); }
    return v;
}

// ---- clauses ----------------------------------------------------------------------------------------------------
static void el_occ_push(EL *E, int32_t p, uint32_t c) {
    ELOcc *o = &E->occ[p];
    if (o->n == o->cap) {
        uint32_t cap = o->cap ? 2 * o->cap : 4;
        EL_FIT(E->pool, E->pcap, E->npool + cap);
        memcpy(E->pool + E->npool, E->pool + o->at, o->n * sizeof *E->pool);
        o->at = E->npool; o->cap = cap; E->npool += cap;
    }
    E->pool[o->at + o->n++] = c;
}
static inline void el_queue(EL *E, uint32_t c) {
    if (!E->sub || (E->arena[c] & EL_QUEUED)) return;
    E->arena[c] |= EL_QUEUED;
    EL_FIT(E->queue, E->qcap, E->nq + 1);
    E->queue[E->nq++] = c;
}
static uint32_t el_add(EL *E, const int32_t *lits, uint32_t n) {
    WORK_ADD(E, n);
    uint64_t need = E->na + 2 + n;
    assert(need < UINT32_MAX);
    EL_FIT(E->arena, E->acap, need);
    uint32_t c = (uint32_t)E->na, *h = E->arena + c;
    h[0] = n << EL_SHIFT; h[1] = el_sig(lits, n); memcpy(h + 2, lits, n * sizeof *lits);
    E->na = need;
    for (uint32_t i = 0; i < n; i++) { el_occ_push(E, lits[i], c); E->cnt[lits[i]]++; el_touch(E, lits[i] >> 1); }
    E->live++; E->lits += n;
    return c;
}
static void el_kill(EL *E, uint32_t c) {
    uint32_t *h = E->arena + c, n = h[0] >> EL_SHIFT; int32_t *l = (int32_t *)(h + 2);
    WORK_ADD(E, n);
    h[0] |= EL_DEAD;
    for (uint32_t i = 0; i < n; i++) { E->cnt[l[i]]--; el_touch(E, l[i] >> 1); }
    E->live--; E->lits -= n;
}
// The literal out of the clause; the clause's place in the literal's list is the caller's to remove.
static void el_drop(EL *E, uint32_t c, int32_t lit) {
    uint32_t *h = E->arena + c, n = h[0] >> EL_SHIFT, i = 0; int32_t *l = (int32_t *)(h + 2);
    while (l[i] != lit) i++;
    assert(i < n && n >= 2);
    l[i] = l[n - 1]; l[n - 1] = (int32_t)EL_FILL;
    h[0] -= 1u << EL_SHIFT; h[1] = el_sig(l, n - 1);
    E->cnt[lit]--; E->lits--; el_touch(E, lit >> 1);
}
// p true at level 0.
static inline void el_unit(EL *E, int32_t p) {
    if (E->val[p] == 0) E->ok = 0;
    else if (E->val[p] == 2) { E->val[p] = 1; E->val[p ^ 1] = 0; E->trail[E->ntrail++] = p; E->fixed++; }
}
// The trail's literals not yet seen to: the clauses holding one die, its negation leaves the others. After it no
// live clause holds an assigned variable. Returns 0 at the CPU deadline. E->ok reports a refutation.
static int el_propagate(EL *E) {
    while (E->ok && E->qhead < E->ntrail) {
        if (ms_poll(E->deadline, E->qhead)) return 0;
        int32_t p = E->trail[E->qhead++], q = p ^ 1; ELOcc *o = &E->occ[p];
        WORK_ADD(E, o->n + E->occ[q].n);
        for (uint32_t i = 0; i < o->n; i++) {
            if (i && ms_poll(E->deadline, i)) return 0;
            uint32_t c = E->pool[o->at + i]; if (!(E->arena[c] & EL_DEAD)) el_kill(E, c);
        }
        o->n = 0;
        o = &E->occ[q];
        for (uint32_t i = 0; i < o->n; i++) {
            if (i && ms_poll(E->deadline, i)) return 0;
            uint32_t c = E->pool[o->at + i], *h = E->arena + c;
            if (h[0] & EL_DEAD) continue;
            el_drop(E, c, q);
            if (h[0] >> EL_SHIFT == 1) el_unit(E, (int32_t)h[2]);   // the clause dies when that literal is seen to
            else el_queue(E, c);
        }
        assert(E->cnt[p] == 0 && E->cnt[q] == 0);
        o->n = 0;
    }
    return 1;
}

// The list of p without its dead clauses; returns its length.
static uint32_t el_clean(EL *E, int32_t p) {
    ELOcc *o = &E->occ[p]; uint32_t j = 0;
    WORK_ADD(E, o->n);
    for (uint32_t i = 0; i < o->n; i++) { uint32_t c = E->pool[o->at + i]; if (!(E->arena[c] & EL_DEAD)) E->pool[o->at + j++] = c; }
    o->n = j;
    assert(j == E->cnt[p]);
    return j;
}
static void el_ext(EL *E, const int32_t *l, uint32_t n, int32_t first) {
    WORK_ADD(E, n);
    EL_FIT(E->ext, E->extcap, E->next + n + 1);
    int32_t *w = E->ext + E->next; uint32_t k = 1;
    w[0] = first;
    for (uint32_t i = 0; i < n; i++) if (l[i] != first) w[k++] = l[i];
    w[n] = (int32_t)n; E->next += n + 1;
}

// ---- elimination ------------------------------------------------------------------------------------------------
// The variable v eliminated if its resolvents are within the bounds: 1 if it was. Called with nothing left to
// propagate, so no clause read here holds an assigned variable.
static int el_try(EL *E, int v) {
    int32_t p = 2 * v, q = p + 1;
    uint32_t np = E->cnt[p], nn = E->cnt[q];
    if ((uint64_t)np * nn > (uint64_t)el_pairs + np + nn) return 0;
    if (np && nn && (np > (uint32_t)el_occ || nn > (uint32_t)el_occ)) return 0;
    el_clean(E, p); el_clean(E, q);
    const uint32_t *P = E->pool + E->occ[p].at, *N = E->pool + E->occ[q].at;   // the pool stays until the resolvents are added
    uint64_t limit = (uint64_t)np + nn, count = 0, lp = 0, ln = 0;
    WORK_ADD(E, np + nn);
    uint32_t longest = 0;
    for (uint32_t i = 0; i < np; i++) { uint32_t k = E->arena[P[i]] >> EL_SHIFT; lp += k; if (k > longest) longest = k; }
    for (uint32_t j = 0; j < nn; j++) { uint32_t k = E->arena[N[j]] >> EL_SHIFT; ln += k; if (k > longest) longest = k; }
    if (np && nn && longest > (uint32_t)el_len + 1) return 0;   // a resolvent of it would be too long: not read at all
    E->nres = 0;
    for (int build = 0; build < 2; build++)   // counted first, written if within the bounds
        for (uint32_t i = 0; i < np; i++) {
            uint32_t *h = E->arena + P[i], n = h[0] >> EL_SHIFT, st = el_newstamp(E); int32_t *l = (int32_t *)(h + 2);
            WORK_ADD(E, n);
            for (uint32_t k = 0; k < n; k++) E->mark[l[k]] = st;
            for (uint32_t j = 0; j < nn; j++) {
                uint32_t *g = E->arena + N[j], m = g[0] >> EL_SHIFT, len = n - 1, taut = 0; int32_t *r = (int32_t *)(g + 2);
                WORK_ADD(E, m);
                for (uint32_t k = 0; k < m && !taut; k++) {
                    if (r[k] == q) continue;
                    if (E->mark[r[k] ^ 1] == st) taut = 1; else if (E->mark[r[k]] != st) len++;
                }
                if (taut) continue;
                assert(len >= 1);
                if (!build) { if (++count > limit || len > (uint32_t)el_len) return 0; continue; }
                WORK_ADD(E, len);
                EL_FIT(E->res, E->rescap, E->nres + 1 + len);
                int32_t *w = E->res + E->nres; uint32_t t = 1;
                w[0] = (int32_t)len;
                for (uint32_t k = 0; k < n; k++) if (l[k] != p) w[t++] = l[k];
                for (uint32_t k = 0; k < m; k++) if (r[k] != q && E->mark[r[k]] != st) w[t++] = r[k];
                assert(t == len + 1);
                E->nres += 1 + len;
            }
        }
    int32_t w = lp <= ln ? p : q; const uint32_t *side = w == p ? P : N; uint32_t ns = w == p ? np : nn;
    for (uint32_t i = 0; i < ns; i++) el_ext(E, (int32_t *)(E->arena + side[i] + 2), E->arena[side[i]] >> EL_SHIFT, w);
    w ^= 1; el_ext(E, &w, 1, w);
    for (uint32_t i = 0; i < np; i++) el_kill(E, P[i]);
    for (uint32_t j = 0; j < nn; j++) el_kill(E, N[j]);
    E->occ[p].n = E->occ[q].n = 0;
    E->gone[v] = 1; E->eliminated++;
    for (uint64_t at = 0; at < E->nres; at += 1 + (uint64_t)E->res[at]) {
        if (E->res[at] == 1) el_unit(E, E->res[at + 1]);
        else el_queue(E, el_add(E, E->res + at + 1, (uint32_t)E->res[at]));
    }
    return 1;
}

// ---- equivalent literals ----------------------------------------------------------------------------------------
// The literal p replaced by r in every clause holding it: a clause holding not r dies, one holding r loses p (a unit
// left is made true), any other takes r in p's place.
static void el_replace(EL *E, int32_t p, int32_t r) {
    ELOcc *o = &E->occ[p];
    for (uint32_t i = 0; i < o->n; i++) {
        uint32_t c = E->pool[E->occ[p].at + i], *h = E->arena + c, n = h[0] >> EL_SHIFT, has = 0; int32_t *l = (int32_t *)(h + 2);
        if (h[0] & EL_DEAD) continue;
        WORK_ADD(E, n);
        for (uint32_t k = 0; k < n; k++) has |= l[k] == r ? 1u : l[k] == (r ^ 1) ? 2u : 0u;
        if (has & 2) { el_kill(E, c); continue; }
        if (has) {
            el_drop(E, c, p);
            if (n == 2) el_unit(E, l[0]); else el_queue(E, c);
            continue;
        }
        uint32_t k = 0;
        while (l[k] != p) k++;
        l[k] = r; h[1] = el_sig(l, n);
        E->cnt[p]--; E->cnt[r]++; el_occ_push(E, r, c);
        el_touch(E, r >> 1); el_queue(E, c);
    }
    E->occ[p].n = 0;
    assert(E->cnt[p] == 0);
}
// One round: the classes of the live two-literal clauses' implication graph found, every variable that is not its
// class's representative replaced. Called with nothing left to propagate. Returns the variables replaced; the reads
// are charged whether the round replaces any or not.
static int64_t el_equiv(EL *E, int64_t den) {
    int n2 = 2 * E->n; uint64_t nb = 0, heads = 0;
    int64_t done = 0, can = 0;
    uint32_t *deg = E->graph = calloc((size_t)n2 + 1, sizeof *deg);
    for (uint64_t at = 0; at < E->na; ) {   // the implications: a clause a or b gives not a -> b and not b -> a
        if (ms_poll(E->deadline, heads)) goto close;
        WORK_ADD(E, 1);
        uint32_t *h = E->arena + at;
        if (*h == EL_FILL) { at++; heads++; continue; }
        uint32_t k = h[0] >> EL_SHIFT;
        if (k == 2 && !(h[0] & EL_DEAD)) { deg[h[2] ^ 1]++; deg[h[3] ^ 1]++; nb++; }
        at += 2 + k; heads++;
    }
    // a replaced variable is in two two-literal clauses: fewer than one in den of the variables gives no round
    if ((int64_t)nb * den < E->n) goto close;
    for (int p = 0, sum = 0; p <= n2; p++) { int d = (int)deg[p]; deg[p] = (uint32_t)sum; sum += d; }
    WORK_ADD(E, heads + (uint64_t)n2 + 2 * nb + (uint64_t)E->n);
    deg = E->graph = realloc(deg, (7 * (size_t)n2 + 1 + 2 * nb) * sizeof *deg);
    int32_t *to = (int32_t *)(deg + n2 + 1);
    uint32_t *fill = (uint32_t *)(to + 2 * nb); memcpy(fill, deg, (size_t)n2 * sizeof *fill);
    for (uint64_t at = 0, i = 0; at < E->na; i++) {
        if (ms_poll(E->deadline, i)) goto close;
        uint32_t *h = E->arena + at;
        if (*h == EL_FILL) { at++; continue; }
        uint32_t k = h[0] >> EL_SHIFT;
        if (k == 2 && !(h[0] & EL_DEAD)) { to[fill[h[2] ^ 1]++] = (int32_t)h[3]; to[fill[h[3] ^ 1]++] = (int32_t)h[2]; }
        at += 2 + k;
    }
    // Tarjan's components, iteratively: idx 0 unvisited; comp the component's representative literal once closed
    int32_t *idx = (int32_t *)(fill + n2), *low = idx + n2, *comp = low + n2, *st = comp + n2, *cs = st + n2;
    uint32_t *ce = fill; memset(idx, 0, (size_t)n2 * sizeof *idx);
    int nst = 0, ncs = 0, next = 0;
    uint64_t steps = 0;
    for (int s = 0; s < n2; s++) {
        if (idx[s] || deg[s] == deg[s + 1]) continue;
        cs[ncs++] = s; idx[s] = low[s] = ++next; st[nst++] = s; comp[s] = -1; ce[s] = deg[s];
        while (ncs) {
            if (ms_poll(E->deadline, steps++)) goto close;
            int v = cs[ncs - 1];
            if (ce[v] < deg[v + 1]) {
                int w = to[ce[v]++];
                if (!idx[w]) { idx[w] = low[w] = ++next; st[nst++] = w; comp[w] = -1; ce[w] = deg[w]; cs[ncs++] = w; }
                else if (comp[w] < 0 && idx[w] < low[v]) low[v] = idx[w];
                continue;
            }
            ncs--;
            if (ncs && low[v] < low[cs[ncs - 1]]) low[cs[ncs - 1]] = low[v];
            if (low[v] != idx[v]) continue;
            int at = nst, rep = -1;   // the component: the frozen variable of least index, else the variable of least index
            do { int w = st[--at]; if (rep < 0 || E->frozen[w >> 1] > E->frozen[rep >> 1] || (E->frozen[w >> 1] == E->frozen[rep >> 1] && w < rep)) rep = w; } while (st[at] != v);
            for (int j = at; j < nst; j++) comp[st[j]] = rep;
            nst = at;
        }
    }
    // Substitute only if at least one variable in den would be replaced.
    for (int v = 0; v < E->n; v++) can += idx[2 * v] && el_can(E, v) && (comp[2 * v] >> 1) != v;
    for (int v = 0; can * den >= E->n && v < E->n && E->ok; v++) {
        if (ms_poll(E->deadline, v)) goto close;
        int32_t p = 2 * v;
        if (!idx[p] || !el_can(E, v)) continue;
        if (comp[p] == comp[p ^ 1]) { E->ok = 0; break; }   // v equal to its negation: refuted
        int32_t r = comp[p];
        if ((r >> 1) == v) continue;
        int32_t a[2] = {p, r ^ 1}, b[2] = {p ^ 1, r};
        el_ext(E, a, 2, p); el_ext(E, b, 2, p ^ 1);
        el_replace(E, p, r); el_replace(E, p ^ 1, r ^ 1);
        E->gone[v] = 1; done++;
    }
close:
    free(E->graph); E->graph = NULL;
    return done;
}

// ---- backward subsumption ---------------------------------------------------------------------------------------
typedef struct { int32_t lit; uint32_t scanned, slots; } ELIndex;

static inline void el_poll(EL *E, uint32_t i) {
    if (i && ms_poll(E->deadline, i)) longjmp(E->limit.stop, 1);
}
// A clause's position in a literal's occurrence list. Keep the removed suffix in the index too, so
// swapping a clause with the last one changes only the two positions and leaves the probe chains intact.
static int32_t *el_slot(EL *E, uint32_t *list, uint32_t slots, uint32_t d) {
    uint32_t i = (uint64_t)(d * 2654435769u) * slots >> 32;
    while (E->res[i] >= 0 && list[E->res[i]] != d) {
        el_poll(E, i);
        if (++i == slots) i = 0;
    }
    return E->res + i;
}
// Index repeated deletions once finding them has cost a pass over this list.
static void el_unlink(EL *E, ELIndex *idx, int32_t lit, uint32_t d) {
    ELOcc *f = &E->occ[lit];
    uint32_t *list = E->pool + f->at, at = 0, last = f->n - 1;
    if (lit != idx->lit) *idx = (ELIndex){.lit = lit};
    if (!idx->slots && idx->scanned >= f->n) {
        idx->slots = 2 * f->n + 1;
        EL_FIT(E->res, E->rescap, (uint64_t)idx->slots);
        memset(E->res, -1, idx->slots * sizeof *E->res);
        for (uint32_t i = 0; i < f->n; i++) {
            el_poll(E, i);
            *el_slot(E, list, idx->slots, list[i]) = i;
        }
    }
    if (idx->slots) {
        int32_t *pos = el_slot(E, list, idx->slots, d);
        at = *pos;
        assert(at < f->n);
        // The charge is the skipped prefix, interruptible at any position.
        if (at > E->limit.end - E->work) { E->work = E->limit.end; longjmp(E->limit.stop, 1); }
        E->work += at;
        *el_slot(E, list, idx->slots, list[last]) = at;
        *pos = last;
    } else {
        while (list[at] != d) { WORK_ADD(E, 1); el_poll(E, ++at); }
        idx->scanned += at;
    }
    list[at] = list[last]; list[last] = d; f->n = last;
}

// The clause c against every clause holding its least occurring variable: d dies if it holds every literal of c, and
// loses a literal if it holds all of c but that one, negated. A clause shortened is queued; one left with a single
// literal makes it a unit.
static void el_backward(EL *E, uint32_t c) {
    uint32_t *h = E->arena + c, n = h[0] >> EL_SHIFT, sig = h[1]; int32_t *l = (int32_t *)(h + 2), best = l[0];
    h[0] &= ~EL_QUEUED;
    if (h[0] & EL_DEAD) return;
    WORK_ADD(E, n);
    uint32_t st = el_newstamp(E);
    for (uint32_t i = 0; i < n; i++) {
        E->mark[l[i]] = st;
        if (E->cnt[l[i]] + E->cnt[l[i] ^ 1] < E->cnt[best] + E->cnt[best ^ 1]) best = l[i];
    }
    ELIndex idx = {.lit = -1};
    for (int side = 0; side < 2 && E->ok; side++) {
        int32_t lit = best ^ side; ELOcc *o = &E->occ[lit]; uint32_t j = 0;
        WORK_ADD(E, o->n);
        for (uint32_t i = 0; i < o->n; i++) {
            el_poll(E, i);
            uint32_t d = E->pool[o->at + i], *g = E->arena + d, m = g[0] >> EL_SHIFT; int32_t *r = (int32_t *)(g + 2);
            if (g[0] & EL_DEAD) continue;
            if (d != c && m >= n && m <= (uint32_t)el_sublen && !(sig & ~g[1]) && E->ok) {
                uint32_t hits = 0, flips = 0; int32_t fl = -1;
                WORK_ADD(E, m);
                for (uint32_t k = 0; k < m; k++) {
                    if (E->mark[r[k]] == st) hits++;
                    else if (E->mark[r[k] ^ 1] == st) { flips++; fl = r[k]; }
                }
                if (hits == n) { el_kill(E, d); continue; }
                if (hits == n - 1 && flips == 1) {   // on the side of ¬best the literal is ¬best, on the other it is neither
                    el_drop(E, d, fl);
                    if (m == 2) el_unit(E, r[0]); else el_queue(E, d);
                    if (fl == lit) continue;
                    el_unlink(E, &idx, fl, d);
                }
            }
            E->pool[o->at + j++] = d;
        }
        o->n = j;
    }
}

// ---- the interface ----------------------------------------------------------------------------------------------
// The hard clauses 0..nh-1 of off/lits (no clause empty or with a variable twice) preprocessed; frozen[v] set: v is
// never eliminated (the array is kept and freed by el_free).
static EL *el_run(int n, int nh, const int32_t *off, const int32_t *lits, uint8_t *frozen, uint64_t end_ticks, double deadline) {
    EL *E = calloc(1, sizeof *E);
    E->n = n; E->ok = 1; E->frozen = frozen; E->deadline = deadline;
    size_t n1 = (size_t)n + 1;
    E->occ = calloc(2 * n1, sizeof *E->occ); E->cnt = calloc(2 * n1, sizeof *E->cnt); E->mark = calloc(2 * n1, sizeof *E->mark);
    E->val = malloc(2 * n1); memset(E->val, 2, 2 * n1);
    E->gone = calloc(n1, 1); E->tflag = calloc(n1, 1);
    E->trail = malloc(n1 * sizeof *E->trail); E->touched = malloc(n1 * sizeof *E->touched);
    E->heap = malloc(n1 * sizeof *E->heap); E->hpos = malloc(n1 * sizeof *E->hpos); E->score = calloc(n1, sizeof *E->score);
    E->o2k = malloc(n1 * sizeof *E->o2k); E->k2o = malloc(n1 * sizeof *E->k2o);
    for (int v = 0; v < n; v++) E->hpos[v] = -1;

    // the clauses of two literals or more into the arena, the units onto the trail; the lists at their exact lengths
    for (int c = 0; c < nh; c++) {
        if (ms_poll(deadline, c)) return E;
        int k = off[c + 1] - off[c];
        if (k == 1) el_unit(E, lits[off[c]]);
        else for (int32_t a = off[c]; a < off[c + 1]; a++) E->cnt[lits[a]]++;
    }
    uint64_t at = 0;
    for (int p = 0; p < 2 * n; p++) { E->occ[p].at = at; E->occ[p].cap = E->cnt[p]; at += E->cnt[p]; }
    E->npool = at; E->pcap = at + at / 4 + 16; E->pool = malloc((size_t)E->pcap * sizeof *E->pool);
    E->acap = (uint64_t)off[nh] + 2 * (uint64_t)nh + 16; E->arena = malloc((size_t)E->acap * sizeof *E->arena);
    assert(E->acap < UINT32_MAX);
    for (int c = 0; c < nh; c++) {
        if (ms_poll(deadline, c)) return E;
        uint32_t k = (uint32_t)(off[c + 1] - off[c]), ref = (uint32_t)E->na, *h = E->arena + ref; const int32_t *l = lits + off[c];
        if (k == 1) continue;
        h[0] = k << EL_SHIFT; h[1] = el_sig(l, k); memcpy(h + 2, l, k * sizeof *l);
        E->na += 2 + k; E->live++; E->lits += k;
        for (uint32_t i = 0; i < k; i++) { ELOcc *o = &E->occ[l[i]]; E->pool[o->at + o->n++] = ref; }
    }
    E->budget = (uint64_t)(el_effort * (double)(E->lits + E->live));
    if (E->budget < el_floor) E->budget = el_floor;
    if (E->budget > el_cap) E->budget = el_cap;
    E->sub_budget = (uint64_t)(el_subshare * (double)E->budget);
    E->limit.end = end_ticks;
    if (!end_ticks) { E->cut = 1; return E; }
    if (setjmp(E->limit.stop)) { E->cut = 1; return E; }
    uint64_t unit = (uint64_t)(E->lits + E->live), check_at = 0; int64_t check_removed = 0, lits0 = E->lits;

    E->sub = 0;   // the clauses the first propagation shortens are not queued for the backward check
    if (!el_propagate(E)) return E;
    E->sub = 1;
    if (E->ok) {
        for (int v = 0; v < n; v++) if (el_can(E, v)) el_touch(E, v);
    }
    int64_t open = E->ntouched;   // the variables the substitution could replace (the touch's count): it is made only if
                                  // they reach one in el_yield, and only on a formula of el_eqlits literals or more
    for (int round = 0; E->ok && round < el_rounds && E->work < E->budget; round++) {
        // a round: the substitution, then the elimination and the backward checks; the next round only if this one's
        // substitution replaced a variable
        if (!el_propagate(E)) return E;
        int64_t got = E->ok && lits0 >= el_eqlits && open * el_yield >= n ? el_equiv(E, round ? el_yield : el_eqshare) : 0;
        if (round && !got) break;
        check_at = 0;
        uint64_t polled = 0;
        while (E->ok && E->work < E->budget) {
            if (deadline && E->work >= polled) {
                if (cpu_now() >= deadline) return E;
                polled = E->work + 16384;
            }
            if (E->qhead < E->ntrail) { if (!el_propagate(E)) return E; continue; }
            if (E->qat < E->nq && E->sub_ticks < E->sub_budget) {
                uint64_t t = E->work;
                el_backward(E, E->queue[E->qat++]);
                E->sub_ticks += E->work - t;
                continue;
            }
            E->nq = E->qat = 0;
            if (E->work - E->sub_ticks >= check_at) {   // a stretch of work the size of the formula, the backward checks not counted: it must have removed one variable in el_yield
                int64_t removed = E->eliminated + E->fixed;
                if (check_at && (removed - check_removed) * el_yield < n) break;
                check_at = E->work - E->sub_ticks + unit; check_removed = removed;
            }
            if (!el_flush(E)) return E;
            if (!E->nheap) break;
            int v = el_pop(E);
            if (el_can(E, v)) el_try(E, v);
        }
        if (!got) break;
    }
    if (!el_propagate(E)) return E;

    // what the kernel gets: the variables neither fixed nor eliminated; one without a clause that is not frozen is
    // eliminated with nothing to resolve
    for (int v = 0; v < n; v++) {
        if (E->ok && el_can(E, v) && !E->cnt[2 * v] && !E->cnt[2 * v + 1]) { E->gone[v] = 1; E->eliminated++; }
        E->o2k[v] = -1;
        if (E->val[2 * v] == 2 && !E->gone[v]) { E->o2k[v] = E->kn; E->k2o[E->kn++] = v; }
    }
    return E;
}
// The working arrays freed; the values, the maps and the stack stay.
static void el_trim(EL *E) {
    free(E->arena); free(E->occ); free(E->pool); free(E->cnt); free(E->trail); free(E->heap); free(E->hpos); free(E->score);
    free(E->touched); free(E->tflag); free(E->queue); free(E->mark); free(E->res);
    E->arena = NULL; E->occ = NULL; E->pool = NULL; E->cnt = NULL; E->trail = NULL; E->heap = NULL; E->hpos = NULL; E->score = NULL;
    E->touched = NULL; E->tflag = NULL; E->queue = NULL; E->mark = NULL; E->res = NULL;
}
static void el_free(EL *E) {
    el_trim(E);
    free(E->graph); free(E->val); free(E->frozen); free(E->gone); free(E->o2k); free(E->k2o); free(E->ext); free(E);
}
// The kernel's model xk over the variables left, as values of the original variables: the fixed ones at their
// values, the eliminated ones false until el_replay.
static void el_extend(const EL *E, const uint8_t *xk, uint8_t *x) {
    for (int v = 0; v < E->n; v++) x[v] = E->o2k[v] >= 0 ? xk[E->o2k[v]] : E->val[2 * v] == 1;
}
// The eliminated variables of x set so that every original clause holds, given that the clauses left do.
static void el_replay(const EL *E, uint8_t *x) {
    for (uint64_t at = E->next; at > 0; ) {
        int32_t len = E->ext[at - 1]; const int32_t *l = E->ext + at - 1 - len; int sat = 0;
        for (int32_t k = 0; k < len && !sat; k++) sat = x[l[k] >> 1] != (l[k] & 1);
        if (!sat) x[l[0] >> 1] = !(l[0] & 1);
        at -= 1 + (uint64_t)len;
    }
}

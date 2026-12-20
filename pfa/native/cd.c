// Conflict-driven search over clauses (CDCL) after MiniSat, with Glucose's restarts and clause-database reduction:
// decide a variable, propagate the unit clauses that follow, and at a conflict learn the clause that excludes it and
// jump back to where that clause is unit. A literal is 2·variable + (1 if negated), variables from 0. The clauses live
// in one arena of 32-bit words: a header (size and flags), the literals, and for a learned clause its LBD (the number
// of decision levels among its literals) and its activity. Every clause is watched at its first two literals; a watch
// carries a blocker, another literal of the clause, and when that is true the clause is not read; a binary clause's
// watch carries the other literal and the clause is never read. The decision variable is the unassigned one of
// greatest activity, its value the preference when set (pfa_cd_prefer), else the target value, else its last value.
// Learning is to the first unique implication point with recursive minimisation. A restart comes when the mean LBD of
// the last CD_LQ learned clauses exceeds the run's mean by 1/0.8, put off while the trail is 1.4 times its recent
// mean. At growing conflict intervals, at level 0, the learned clauses are halved (greatest LBD and least activity
// first; LBD ≤ 2 and binary ones kept) and the clauses satisfied at level 0 and their false literals removed: the
// arena is copied compact and the watches rebuilt, so no clause reference outlives it.
// Chronological backtracking (Nadel and Ryvchin, SAT 2018; Möhle and Biere, SAT 2019; when: cd_back): an implied
// literal's level is the highest among the other literals of its reason, so the trail is not in level order; going
// back to a level keeps the lower-level literals above its start, moved down in order, and propagates them again; a
// conflict's level is the highest among the false clause's literals, and a false clause with one literal at that
// level is a late implication, not a conflict; the derivation walks the conflict level's literals only; literals of
// level 0 can lie anywhere on the trail and are counted, not read off its start.
// Target phases (Biere and Fleury): the values of the longest trail that propagated without conflict are kept and
// tried first; the target is forgotten at growing intervals.
// Lazy clause generation (Ohrimenko, Stuckey and Codish): a theory propagator (pfa_cd_theory) runs at every unit fixed
// point, each literal it implies and each conflict it finds explained by a clause that learning reads like any other.
// The search's clock is the work it counts (CD_W_*); the wall clock is read for the deadline alone.
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"
#include "loop.c"                 // loop_past: the one test of a step past the run's end

#define CD_NONE UINT32_MAX
#define CD_BIN 0x80000000u         // in a watch: a binary clause, the blocker is its other literal
#define CD_THEORY 0x80000000u      // in a reason or conflict: offset in the theory arena
#define CD_LAZY 0xc0000000u        // with expand: implied literal, explained from the theory's trail
#define CD_LEARNT 1u               // header flags; the size is the header >> CD_SHIFT
#define CD_DEAD 2u
#define CD_KEEP 4u                 // its LBD fell since the last reduction: spared by the next one
#define CD_SHIFT 3
#define CD_LQ 50                   // LBDs averaged for the restart
#define CD_TQ 5000                 // trail sizes averaged for its postponement
#define CD_CHRONO 100              // levels between the conflict and the jump's target past which the search goes back one level only,
#define CD_CHRONO_C 4000           // once this many conflicts have been met (Nadel and Ryvchin's C),
#define CD_CHRONO_BIG 100000       // or before them when the jump would undo more literals than this
#define CD_DEADW (1u << 20)        // a restart rebuilds the arena once its dead words pass its live ones by this many
// The work counted (S->work), the search's clock: a literal propagated, a watch visited, a clause read (in
// propagation, as a reason, in a reduction), a literal scanned in one, a literal of the derivation, a literal
// unassigned, a decision, a word of the arena copied, a variable of a pass over all of them. The unit is about a
// nanosecond, the same as the flip kernel's MS_W_*.
#define CD_W_PROP 4
#define CD_W_WATCH 2
#define CD_W_CLAUSE 30
#define CD_W_LIT 1
#define CD_W_ANA 4
#define CD_W_UNDO 6
#define CD_W_DEC 32
#define CD_W_WORD 8
#define CD_W_VAR 8
#define CD_WORK(S, K, cnt) sat_charge((S)->clock, &(S)->work, CD_W_##K * (uint64_t)(cnt))

typedef struct { uint32_t c; int32_t blk; } CDWatch;
// The watch lists: a literal's first CD_INL watches live in its list's own 64 bytes, one cache line with the count; a
// longer list moves whole to a power-of-two block cut from large chunks, given back to a free list by size when the
// list outgrows it. A list keeps its order: where it lives changes nothing the search reads or counts.
#define CD_INL 7
#define CD_WCHUNK ((size_t)1 << 22)   // watches of the largest chunk (32 MB)
typedef struct { uint32_t n, cap; union { CDWatch *a; CDWatch in[CD_INL]; } u; } CDList;   // cap 0: the watches in place
static inline CDWatch *cd_ws(CDList *w) { return w->cap ? w->u.a : w->u.in; }
_Static_assert(sizeof(CDList) == 64, "a watch list is one cache line");

typedef struct CD {
    int n, cap, ok;                // variables, variables allocated, 0 once the formula is refuted
    uint32_t *arena; uint64_t na, acap;
    CDList *W;                     // per literal p: the clauses that watch ¬p, visited when p becomes true
    void *Wraw;                    // the allocation W is aligned in
    CDWatch *wnext; size_t wleft, wgot;   // where the next block is cut, the watches left in that chunk, the watches of all chunks
    CDWatch **wchunks; size_t *wsize; int nwchunks, wchunkcap, wsizecap, wcur;   // the chunks, their sizes, the one being cut
    CDWatch *wfree[32];            // blocks given back, by the power of two of their size
    uint8_t *val;                  // per literal: 0 false, 1 true, 2 unassigned
    int32_t *level; uint32_t *reason;               // per variable: its decision level, the clause that implied it
    int32_t *trail, *lim; int ntrail, nlim, limcap, qhead;   // assigned literals in order, where each level starts
    int nassume, nzero;            // the call's assumptions, literals of level 0
    uint64_t *lstamp, stamp;       // per level: the last LBD count that saw it
    double *act, inc, decay;       // variable activities, the increment, its decay (0.8 rising to 0.95)
    int32_t *heap, *hpos; int nheap;                // unassigned variables (and some assigned) by activity
    int order;                     // the decisions are the unassigned variable of least index, no activity kept (pfa_cd_order)
    uint8_t *target; int target_len; int64_t rephase_at, rephase_k;   // the longest conflict-free trail's values (2: none), its length; when it is next forgotten
    uint8_t *phase, *pref, *seen, *model;           // last value, preferred value (2: none), marks, the last model
    int32_t *core; int ncore, corecap, keep;        // the failed assumptions of the last refuted call; set: a restart keeps the assumptions' levels
    int32_t *out, *stack, *toclear;                 // the clause being learned, minimisation's stack and marks
    int32_t *addbuf; int addcap;                    // the clause being added
    uint32_t *learnts, nlearnts, lcap; float cinc;  // learned clauses, the clause activity increment
    uint32_t lq[CD_LQ], lqn, lqi; uint64_t lqsum;   // the last LBDs
    uint32_t tq[CD_TQ], tqn, tqi; uint64_t tqsum;   // the last trail sizes at conflicts
    uint64_t lbdsum;               // over all conflicts
    uint64_t next_reduce, reduce_gap, reduce_inc, simp_at; int fixed;   // schedules; level-0 literals at the last collect
    double restart_k, block_r;
    int64_t conflicts, props;
    SatClock *clock;               // MaxSAT run, NULL for standalone calls
    uint64_t work;                 // CD_W_*
    double deadline;               // process CPU end for construction and probes, 0 without a limit
    uint64_t run_end;              // the count at the run's end as its class reads it (UINT64_MAX: none): a rebuild of the
    int spent;                     // database that cannot end before it is not begun, the call ends and spent is set
    int probe_cut;                 // the last probe (cd_propagate_until, cd_probe_counts) stopped at its work_end before its end
    uint64_t probe_need;           // then, the count its next part must be able to make (cd_probe_counts' read or lists; the read-out)
    int rp_on, rp_ok, rp_i;        // cd_propagate_keep: a probe cut with its assumptions on the trail, its ok, its next assumption
    void *pc;                      // cd_probe_counts' state between calls (CDProbe; NULL: none)
    int most;                      // the longest trail that propagated without conflict, never forgotten
    uint32_t (*theory)(struct CD *, void *); void *tctx;   // pfa_cd_theory's propagator and its context (NULL: none)
    uint32_t *reasons; uint64_t deadw, rcap;   // unwatched explanations, words used and allocated
    uint32_t *(*expand)(void *, int32_t);   // returns scratch clause valid until the next reason read
    int pause;                     // a cut leaves the trail for an identical assumption-free call
    int tlow;                      // the lowest trail place undone or moved since the theory last set it (an incremental theory's mark)
} CD;

#define CD_FIT(p, cap, need) do { if ((uint64_t)(need) > (uint64_t)(cap)) { (cap) = 2 * (need) + 2; \
    (p) = realloc((p), (size_t)(cap) * sizeof *(p)); assert(p); } } while (0)

// ---- the activity heap ------------------------------------------------------------------------------------------
static inline void cd_up(CD *S, int i) {
    int32_t *h = S->heap, v = h[i]; double a = S->act[v];
    while (i > 0) { int p = (i - 1) >> 1; if (S->act[h[p]] >= a) break; h[i] = h[p]; S->hpos[h[i]] = i; i = p; }
    h[i] = v; S->hpos[v] = i;
}
static inline void cd_down(CD *S, int i) {
    int32_t *h = S->heap, v = h[i]; double a = S->act[v];
    for (;;) {
        int c = 2 * i + 1;
        if (c >= S->nheap) break;
        if (c + 1 < S->nheap && S->act[h[c + 1]] > S->act[h[c]]) c++;
        if (S->act[h[c]] <= a) break;
        h[i] = h[c]; S->hpos[h[i]] = i; i = c;
    }
    h[i] = v; S->hpos[v] = i;
}
static inline void cd_hpush(CD *S, int v) {
    if (S->hpos[v] < 0) { S->heap[S->nheap] = v; S->hpos[v] = S->nheap++; cd_up(S, S->hpos[v]); }
}
static inline int cd_hpop(CD *S) {
    int v = S->heap[0];
    S->hpos[v] = -1;
    if (--S->nheap) { S->heap[0] = S->heap[S->nheap]; S->hpos[S->heap[0]] = 0; cd_down(S, 0); }
    return v;
}
static inline void cd_bumpvar(CD *S, int v, double by) {
    if (S->order) return;   // the fixed order: no activity
    if ((S->act[v] += by) > 1e100) {   // rescale: the order is unchanged
        for (int i = 0; i < S->n; i++) S->act[i] *= 1e-100;
        S->inc *= 1e-100;
    }
    if (S->hpos[v] >= 0) cd_up(S, S->hpos[v]);
}
static void cd_bumpclause(CD *S, uint32_t *h) {
    float a; uint32_t *slot = h + 2 + (h[0] >> CD_SHIFT);
    memcpy(&a, slot, 4); a += S->cinc; memcpy(slot, &a, 4);
    if (a > 1e20f) {
        for (uint32_t i = 0; i < S->nlearnts; i++) {
            uint32_t *g = S->arena + S->learnts[i]; g += 2 + (g[0] >> CD_SHIFT);
            memcpy(&a, g, 4); a *= 1e-20f; memcpy(g, &a, 4);
        }
        S->cinc *= 1e-20f;
    }
}

// ---- assignment -------------------------------------------------------------------------------------------------
// Prefetch a list header at enqueue and the list itself one step ahead on the trail.
#define CD_FETCH(a) __builtin_prefetch((a), 0, 1)
static inline void cd_enqueue(CD *S, int32_t p, uint32_t from, int lv) {
    S->val[p] = 1; S->val[p ^ 1] = 0;
    S->level[p >> 1] = lv; S->reason[p >> 1] = from; S->nzero += !lv;
    S->trail[S->ntrail++] = p;
    CD_FETCH(&S->W[p]);
}
static void cd_newlevel(CD *S) {
    if (S->nlim + 2 > S->limcap) {
        int had = S->limcap;
        S->limcap = 2 * had + 16;
        S->lim = realloc(S->lim, (size_t)S->limcap * sizeof *S->lim);
        S->lstamp = realloc(S->lstamp, (size_t)S->limcap * sizeof *S->lstamp);
        for (int i = had; i < S->limcap; i++) S->lstamp[i] = 0;
    }
    S->lim[S->nlim++] = S->ntrail;
}
// Back to level lev: every literal of a higher level unassigned, its value saved as the phase (not when save is 0).
// Below the start of level lev + 1 every literal is of level lev or lower; above it those that are stay, moved down
// in order, and are propagated again with whatever is enqueued next.
static void cd_cancel(CD *S, int lev, int save) {
    if (S->nlim <= lev) return;
    int cut = S->lim[lev], stay = 0;
    if (cut < S->tlow) S->tlow = cut;
    CD_WORK(S, UNDO, S->ntrail - cut);
    for (int i = S->ntrail - 1; i >= cut; i--) {
        int32_t p = S->trail[i];
        if (S->level[p >> 1] <= lev) { stay++; continue; }
        S->val[p] = S->val[p ^ 1] = 2;
        if (save) S->phase[p >> 1] = !(p & 1);
        cd_hpush(S, p >> 1);
    }
    assert(!S->expand || !stay);
    if (stay) {
        int j = cut;
        for (int i = cut; i < S->ntrail; i++) if (S->val[S->trail[i]] == 1) S->trail[j++] = S->trail[i];
        assert(j == cut + stay);
    }
    S->ntrail = cut + stay; S->qhead = cut; S->nlim = lev;
}

// ---- clauses ----------------------------------------------------------------------------------------------------
static CDWatch *cd_wblock(CD *S, int k) {   // a block of 1 << k watches
    CDWatch *b = S->wfree[k];
    if (b) { memcpy(&S->wfree[k], (void *)b, sizeof(void *)); return b; }   // the next free block is written in its first bytes
    size_t need = (size_t)1 << k;
    while (S->wleft < need) {   // the next chunk (what is left of this one is dropped), a new one after the last: twice the watches so far, at most CD_WCHUNK
        if (S->wcur + 1 >= S->nwchunks) {
            size_t sz = 2 * S->wgot + 4096;
            if (sz > CD_WCHUNK) sz = CD_WCHUNK;
            if (sz < need) sz = need;
            CD_FIT(S->wchunks, S->wchunkcap, S->nwchunks + 1); CD_FIT(S->wsize, S->wsizecap, S->nwchunks + 1);
            S->wchunks[S->nwchunks] = malloc(sz * sizeof *b); assert(S->wchunks[S->nwchunks]);
            S->wsize[S->nwchunks++] = sz; S->wgot += sz;
        }
        S->wcur++; S->wnext = S->wchunks[S->wcur]; S->wleft = S->wsize[S->wcur];
    }
    b = S->wnext; S->wnext += need; S->wleft -= need;
    return b;
}
static inline void cd_watch(CD *S, int32_t p, uint32_t c, int32_t blk) {
    CDList *w = &S->W[p];
    if (w->n == (w->cap ? w->cap : CD_INL)) {   // full: to a block of 16, then of twice the size
        int k = w->cap ? __builtin_ctz(w->cap) + 1 : 4;
        CDWatch *b = cd_wblock(S, k);
        memcpy(b, cd_ws(w), w->n * sizeof *b);
        if (w->cap) { memcpy((void *)w->u.a, &S->wfree[k - 1], sizeof(void *)); S->wfree[k - 1] = w->u.a; }
        w->u.a = b; w->cap = 1u << k;
    }
    cd_ws(w)[w->n++] = (CDWatch){c, blk};
}
static void cd_attach(CD *S, uint32_t c) {
    uint32_t *h = S->arena + c, bin = (h[0] >> CD_SHIFT) == 2 ? CD_BIN : 0; int32_t *l = (int32_t *)(h + 1);
    cd_watch(S, l[0] ^ 1, c | bin, l[1]);
    cd_watch(S, l[1] ^ 1, c | bin, l[0]);
}
static uint32_t cd_alloc(CD *S, const int32_t *lits, uint32_t n, int learnt, uint32_t lbd) {
    uint64_t need = S->na + 1 + n + (learnt ? 2 : 0);
    assert(need < CD_BIN);
    CD_FIT(S->arena, S->acap, need);
    uint32_t c = (uint32_t)S->na, *h = S->arena + c;
    h[0] = n << CD_SHIFT | (learnt ? CD_LEARNT : 0);
    memcpy(h + 1, lits, n * sizeof *lits);
    if (learnt) {
        h[1 + n] = lbd; memcpy(h + 2 + n, &S->cinc, 4);
        CD_FIT(S->learnts, S->lcap, S->nlearnts + 1);
        S->learnts[S->nlearnts++] = c;
    }
    S->na = need;
    return c;
}

// A theory (pfa_cd_theory) is a propagator called whenever unit propagation ends without conflict, the trail's values
// in S->val and their levels in S->level. It returns a clause of false literals made by cd_explain, the conflict, or
// enqueues each literal it implies by cd_implied and returns CD_NONE; propagation resumes until neither adds a literal.
// Keep explanations out of the watched clauses' cache lines. They live until the next rebuild, where they
// still count towards the work and sweep threshold. A binary watch loses its tag before it becomes a reason.
static uint32_t cd_explain(CD *S, const int32_t *lits, int n) {
    uint64_t need = S->deadw + 1 + n;
    assert(need < (S->expand ? CD_LAZY - CD_THEORY : CD_THEORY));
    CD_FIT(S->reasons, S->rcap, need);
    uint32_t c = (uint32_t)S->deadw;
    S->reasons[c] = (uint32_t)n << CD_SHIFT;
    memcpy(S->reasons + c + 1, lits, n * sizeof *lits);
    S->deadw = need;
    CD_WORK(S, LIT, n);
    return c | CD_THEORY;
}
static inline uint32_t *cd_clause(CD *S, uint32_t c) {
    return c & CD_THEORY ? S->reasons + (c ^ CD_THEORY) : S->arena + c;
}
// lits[0] implied by the clause lits, the others false: at the highest level among them.
static void cd_implied(CD *S, const int32_t *lits, int n) {
    int lv = 0;
    for (int i = 1; i < n; i++) { int u = S->level[lits[i] >> 1]; if (u > lv) lv = u; }
    cd_enqueue(S, lits[0], cd_explain(S, lits, n), lv);
}
static uint32_t cd_propagate(CD *S);
static uint32_t cd_settle(CD *S) {
    for (;;) {
        uint32_t c = cd_propagate(S);
        if (c != CD_NONE || !S->theory) return c;
        int had = S->ntrail;
        if ((c = S->theory(S, S->tctx)) != CD_NONE || S->ntrail == had) return c;
    }
}

// Each two-bit field holds one literal's value. Its first set bit identifies the first non-false literal
// in clause order, with four independent loads per test. A partial scan reads only up to its stop.
static inline uint32_t cd_replacement(const uint8_t *val, const int32_t *l, uint32_t stop) {
    uint32_t k = 2;
    for (; k + 4 <= stop; k += 4) {
        unsigned mask = val[l[k]] | (val[l[k + 1]] << 2) | (val[l[k + 2]] << 4) | (val[l[k + 3]] << 6);
        if (mask) return k + (__builtin_ctz(mask) >> 1);
    }
    while (k < stop && !val[l[k]]) k++;
    return k;
}

// Visit the clauses watching the now false literal np. Specialize the loop so a list known to fit
// incurs one clock update. Only a list that can exhaust the budget needs the individual charges.
static inline __attribute__((always_inline)) uint32_t cd_visit(CD *S, int32_t p, int limited) {
    uint8_t *val = S->val; uint32_t confl = CD_NONE;
    uint64_t cost = 0;
    int32_t np = p ^ 1; int pl = S->level[p >> 1];
    CDWatch *ws = cd_ws(&S->W[p]), *i = ws, *j = ws, *end = ws + S->W[p].n;
    while (i < end) {
        if (limited) CD_WORK(S, WATCH, 1);
        CDWatch w = *i++;
        uint8_t bv = val[w.blk];
        if (bv == 1) { *j++ = w; continue; }
        if (w.c & CD_BIN) {
            *j++ = w;
            if (bv == 0) { confl = w.c ^ CD_BIN; break; }
            cd_enqueue(S, w.blk, w.c ^ CD_BIN, pl);
            continue;
        }
        if (limited) CD_WORK(S, CLAUSE, 1); else cost += CD_W_CLAUSE;
        uint32_t *h = S->arena + w.c, size = h[0] >> CD_SHIFT; int32_t *l = (int32_t *)(h + 1);
        int32_t first = l[0] ^ l[1] ^ np;   // exactly one watch is np
        l[0] = first; l[1] = np;   // the false literal second
        w.blk = first;
        if (val[first] == 1) { *j++ = w; continue; }
        uint32_t stop = size;
        if (limited && S->clock->limit.end - S->clock->work < size)
            stop = S->clock->limit.end - S->clock->work;
        uint32_t k = cd_replacement(val, l, stop);
        if (limited) {
            CD_WORK(S, LIT, k);
            if (k == stop && stop < size) CD_WORK(S, LIT, 1);
        } else cost += CD_W_LIT * k;
        if (k < size) {   // another literal to watch
            l[1] = l[k]; l[k] = np;
            cd_watch(S, l[1] ^ 1, w.c, first);
            continue;
        }
        *j++ = w;
        if (val[first] == 0) { confl = w.c; break; }
        int lv = pl;   // the maximum level of the other literals, known when p is at the current level
        if (pl < S->nlim)
            for (k = 2; k < size; k++) { int u = S->level[l[k] >> 1]; if (u > lv) lv = u; }
        cd_enqueue(S, first, w.c, lv);
    }
    if (!limited) sat_charge(S->clock, &S->work, cost + CD_W_WATCH * (uint64_t)(i - ws));
    if (confl != CD_NONE) {
        while (i < end) *j++ = *i++;
        S->qhead = S->ntrail;
    }
    S->W[p].n = (uint32_t)(j - ws);
    return confl;
}
// Unit propagation from qhead. Return the first false clause or CD_NONE.
static uint32_t cd_propagate(CD *S) {
    while (S->qhead < S->ntrail) {
        CD_WORK(S, PROP, 1);
        int32_t p = S->trail[S->qhead++];
        S->props++;
        if (S->qhead < S->ntrail) CD_FETCH(cd_ws(&S->W[S->trail[S->qhead]]));
        // Each clause can occur only once in this list, so scanning the entire arena bounds the literal charges.
        const uint64_t bound = (CD_W_WATCH + CD_W_CLAUSE) * (uint64_t)S->W[p].n + CD_W_LIT * S->na;
        uint32_t confl = S->clock && S->clock->limit.end - S->clock->work < bound ?
                         cd_visit(S, p, 1) : cd_visit(S, p, 0);
        if (confl != CD_NONE) return confl;
    }
    return CD_NONE;
}

// ---- learning ---------------------------------------------------------------------------------------------------
static uint32_t cd_lbd(CD *S, const int32_t *l, uint32_t n) {
    uint32_t k = 0;
    S->stamp++;
    for (uint32_t i = 0; i < n; i++) {
        int lv = S->level[l[i] >> 1];
        if (S->lstamp[lv] != S->stamp) { S->lstamp[lv] = S->stamp; k++; }
    }
    return k;
}
// The reason of a propagated literal; of a binary clause with that literal first. A longer one has it first when
// propagation made it the reason, anywhere when it was a false clause with one literal at its level.
static inline uint32_t *cd_reason(CD *S, uint32_t c) {
    if (c >= CD_LAZY && S->expand) return S->expand(S->tctx, c ^ CD_LAZY);
    uint32_t *h = cd_clause(S, c); int32_t *l = (int32_t *)(h + 1);
    if (h[0] >> CD_SHIFT == 2 && S->val[l[0]] == 0) { int32_t t = l[0]; l[0] = l[1]; l[1] = t; }
    return h;
}
// Whether the false literal p of the learned clause follows from the others: every literal of its reason is in the
// clause, at level 0, or follows likewise. abs is the set of the clause's levels mod 32: a literal of another level
// cannot follow. The marks set on the way stay when it does and are taken back when it does not.
static int cd_redundant(CD *S, int32_t p, uint32_t abs, int *nclear) {
    int top = *nclear, ns = 0;
    S->stack[ns++] = p;
    while (ns) {
        uint32_t *h = cd_reason(S, S->reason[S->stack[--ns] >> 1]), size = h[0] >> CD_SHIFT; int32_t *l = (int32_t *)(h + 1);
        CD_WORK(S, CLAUSE, 1); CD_WORK(S, LIT, size);
        for (uint32_t j = 0; j < size; j++) {   // the implied literal itself is marked
            int v = l[j] >> 1;
            if (S->seen[v] || S->level[v] == 0) continue;
            if (S->reason[v] == CD_NONE || !(abs >> (S->level[v] & 31) & 1)) {
                while (*nclear > top) S->seen[S->toclear[--*nclear]] = 0;
                return 0;
            }
            S->seen[v] = 1; S->stack[ns++] = l[j]; S->toclear[(*nclear)++] = v;
        }
    }
    return 1;
}
// The clause learned from the conflict, into S->out, at the conflict's level (the current one, two of the false
// clause's literals at it): the false clause resolved with the reasons of that level's literals, last assigned first
// (the trail holds literals of lower levels among them: passed over), until one literal of that level is left (the
// first unique implication point), which goes first; then minimised; the literal of the highest remaining level
// second, that level returned as the one the clause is unit at. The variables met are bumped, the learned clauses met
// are bumped and their LBD renewed.
static uint32_t cd_analyze(CD *S, uint32_t confl, int *back, uint32_t *lbd) {
    uint8_t *seen = S->seen; int32_t *out = S->out, p = -1; uint32_t n = 1, i, k; int open = 0, idx = S->ntrail - 1, nclear = 0;
    do {
        uint32_t *h = p < 0 ? cd_clause(S, confl) : cd_reason(S, confl), size = h[0] >> CD_SHIFT; int32_t *l = (int32_t *)(h + 1);
        CD_WORK(S, CLAUSE, 1); CD_WORK(S, ANA, size);
        if (h[0] & CD_LEARNT) {
            cd_bumpclause(S, h);
            if (h[1 + size] > 2 && (k = cd_lbd(S, l, size)) + 1 < h[1 + size]) {
                if (h[1 + size] <= 30) h[0] |= CD_KEEP;
                h[1 + size] = k;
            }
        }
        for (uint32_t j = 0; j < size; j++) {   // the literal resolved on is still marked
            int v = l[j] >> 1;
            if (seen[v] || S->level[v] == 0) continue;
            seen[v] = 1; cd_bumpvar(S, v, S->inc);
            if (S->level[v] >= S->nlim) open++; else out[n++] = l[j];
        }
        if (p >= 0) seen[p >> 1] = 0;
        while (!seen[S->trail[idx] >> 1] || S->level[S->trail[idx] >> 1] < S->nlim) idx--;
        p = S->trail[idx--]; confl = S->reason[p >> 1];
    } while (--open > 0);
    seen[p >> 1] = 0;
    out[0] = p ^ 1;
    uint32_t abs = 0;
    for (i = 1; i < n; i++) { abs |= 1u << (S->level[out[i] >> 1] & 31); S->toclear[nclear++] = out[i] >> 1; }
    for (i = k = 1; i < n; i++)
        if (S->reason[out[i] >> 1] == CD_NONE || !cd_redundant(S, out[i], abs, &nclear)) out[k++] = out[i];
    n = k;
    while (nclear) seen[S->toclear[--nclear]] = 0;
    *back = 0;
    if (n > 1) {
        for (i = 2, k = 1; i < n; i++)
            if (S->level[out[i] >> 1] > S->level[out[k] >> 1]) k = i;
        int32_t t = out[1]; out[1] = out[k]; out[k] = t;
        *back = S->level[out[1] >> 1];
    }
    *lbd = cd_lbd(S, out, n);
    return n;
}

// ---- the clause database, at level 0 ----------------------------------------------------------------------------
typedef struct { uint64_t key; uint32_t c; } CDKey;
static int cd_cmp(const void *a, const void *b) {
    uint64_t x = ((const CDKey *)a)->key, y = ((const CDKey *)b)->key;
    return x < y ? -1 : x > y;
}
// Half of the learned clauses marked dead, the greatest LBD first and within one LBD the least activity. Spare binary
// clauses and those whose LBD fell. With a growing interval also spare LBD ≤ 2. A fixed interval keeps the watch
// lists short on small formulas where even low-LBD clauses can accumulate many watches per literal.
// The next reduction is a longer interval away, longer still when the clauses are good.
static void cd_reduce(CD *S) {
    uint32_t m = S->nlearnts, limit = m / 2; uint64_t round = (uint64_t)S->conflicts / S->reduce_gap + 1;
    CD_WORK(S, CLAUSE, 16 * (uint64_t)m);   // read, sorted, marked
    if (m) {
        CDKey *keys = malloc(m * sizeof *keys);
        for (uint32_t i = 0; i < m; i++) {
            uint32_t c = S->learnts[i], *h = S->arena + c, size = h[0] >> CD_SHIFT;
            keys[i] = (CDKey){(uint64_t)(size == 2 ? 0xffffffffu : ~h[1 + size]) << 32 | h[2 + size], c};   // a positive float's bits order as it does
        }
        qsort(keys, m, sizeof *keys, cd_cmp);
        uint32_t *mid = S->arena + keys[m / 2].c, *last = S->arena + keys[m - 1].c;
        if (S->reduce_inc && mid[1 + (mid[0] >> CD_SHIFT)] <= 3) S->reduce_gap += 1000;
        if (S->reduce_inc && last[1 + (last[0] >> CD_SHIFT)] <= 5) S->reduce_gap += 1000;
        for (uint32_t i = 0; i < m; i++) {
            uint32_t *h = S->arena + keys[i].c, size = h[0] >> CD_SHIFT;
            if (size > 2 && (!S->reduce_inc || h[1 + size] > 2) && !(h[0] & CD_KEEP) && i < limit) h[0] |= CD_DEAD;
            else { if (h[0] & CD_KEEP) limit++; h[0] &= ~CD_KEEP; }
        }
        free(keys);
    }
    S->reduce_gap += S->reduce_inc;
    S->next_reduce = S->reduce_inc ? round * S->reduce_gap : S->conflicts + S->reduce_gap;
}
// The arena copied without the dead clauses, the clauses satisfied at level 0 and the literals false there, and the
// watches rebuilt from the copy. At level 0 after propagation a clause not satisfied has no assigned literal left
// after this, so any two of its literals can be watched, and no reason is ever read again: they are cleared.
static void cd_collect(CD *S) {
    assert(S->nlim == 0 && S->qhead == S->ntrail);
    uint32_t *old = S->arena; uint64_t end = S->na;
    CD_WORK(S, WORD, end + S->deadw); CD_WORK(S, VAR, 2 * S->n + S->ntrail);
    S->arena = malloc((size_t)(end + 1) * sizeof *old); S->acap = end + 1; S->na = 0; S->nlearnts = 0;
    for (int p = 0; p < 2 * S->n; p++) S->W[p].n = S->W[p].cap = 0;   // every list in place again, the chunks cut from their start
    memset(S->wfree, 0, sizeof S->wfree); S->wcur = -1; S->wnext = NULL; S->wleft = 0;
    for (uint64_t at = 0; at < end; ) {
        uint32_t *h = old + at, n = h[0] >> CD_SHIFT, learnt = h[0] & CD_LEARNT, k = 0, sat = 0; int32_t *l = (int32_t *)(h + 1);
        at += 1 + n + (learnt ? 2 : 0);
        if (h[0] & CD_DEAD) continue;
        for (uint32_t i = 0; i < n && !sat; i++) {
            uint8_t v = S->val[l[i]];
            if (v == 1) sat = 1; else if (v == 2) l[k++] = l[i];
        }
        if (sat) continue;
        assert(k >= 2);
        uint32_t c = (uint32_t)S->na, *g = S->arena + c;
        g[0] = k << CD_SHIFT | (h[0] & (CD_LEARNT | CD_KEEP));
        memcpy(g + 1, l, k * sizeof *l);
        if (learnt) { g[1 + k] = h[1 + n] < k ? h[1 + n] : k; g[2 + k] = h[2 + n]; S->learnts[S->nlearnts++] = c; }
        S->na += 1 + k + (learnt ? 2 : 0);
        cd_attach(S, c);
    }
    free(old);
    for (int i = 0; i < S->ntrail; i++) S->reason[S->trail[i] >> 1] = CD_NONE;
    S->fixed = S->ntrail; S->simp_at = (uint64_t)S->props + S->na; S->deadw = 0;
}

// ---- the interface ----------------------------------------------------------------------------------------------
static void cd_reserve(CD *S, int cap) {
    {   // the lists on cache-line boundaries: a list is one line
        void *raw = calloc(2 * (size_t)cap + 1, sizeof *S->W);
        CDList *W = (CDList *)(((uintptr_t)raw + 63) & ~(uintptr_t)63);
        if (S->cap) memcpy(W, S->W, 2 * (size_t)S->cap * sizeof *W);
        free(S->Wraw); S->Wraw = raw; S->W = W;
    }
    S->val = realloc(S->val, 2 * (size_t)cap);
#define CD_VAR(a, extra) S->a = realloc(S->a, ((size_t)cap + extra) * sizeof *S->a)
    CD_VAR(level, 0); CD_VAR(reason, 0); CD_VAR(trail, 0); CD_VAR(act, 0); CD_VAR(heap, 0); CD_VAR(hpos, 0);
    CD_VAR(phase, 0); CD_VAR(target, 0); CD_VAR(pref, 0); CD_VAR(seen, 0); CD_VAR(model, 0); CD_VAR(out, 1); CD_VAR(stack, 0); CD_VAR(toclear, 0);
#undef CD_VAR
    S->cap = cap;
}
int pfa_cd_new_var(CD *S) {
    if (S->n == S->cap) cd_reserve(S, 2 * S->cap + 16);
    int v = S->n++;
    S->val[2 * v] = S->val[2 * v + 1] = 2;
    S->level[v] = 0; S->reason[v] = CD_NONE; S->act[v] = S->order ? -(double)v : 0; S->hpos[v] = -1;
    S->phase[v] = 0; S->target[v] = 2; S->pref[v] = 2; S->seen[v] = 0; S->model[v] = 0;
    cd_hpush(S, v);
    return v;
}
static CD *cd_new(int nvars, double deadline) {
    CD *S = calloc(1, sizeof *S);
    S->ok = 1; S->inc = 1; S->decay = 0.8; S->cinc = 1;
    S->wcur = -1;
    S->rephase_at = 1000; S->rephase_k = 1;
    S->reduce_gap = S->next_reduce = 2000; S->reduce_inc = 300; S->restart_k = 0.8; S->block_r = 1.4;
    S->run_end = UINT64_MAX;
    S->deadline = deadline;
    cd_reserve(S, nvars + 16);
    cd_newlevel(S); S->nlim = 0;   // lim and lstamp allocated
    while (S->n < nvars && !ms_poll(deadline, S->n)) pfa_cd_new_var(S);
    return S;
}
CD *pfa_cd_new(int nvars) { return cd_new(nvars, 0); }
static void cd_probe_free(CD *S);
void pfa_cd_free(CD *S) {
    for (int i = 0; i < S->nwchunks; i++) free(S->wchunks[i]);
    free(S->wchunks); free(S->wsize); free(S->Wraw);
    free(S->val); free(S->level); free(S->reason); free(S->trail); free(S->lim); free(S->lstamp);
    free(S->act); free(S->heap); free(S->hpos); free(S->phase); free(S->target); free(S->pref); free(S->seen); free(S->model);
    cd_probe_free(S);
    free(S->out); free(S->stack); free(S->toclear); free(S->learnts); free(S->arena); free(S->reasons); free(S->addbuf); free(S->core); free(S);
}

// A clause added at level 0, between solves: repeated literals once, a clause with a variable both ways or with a
// literal true at level 0 dropped, the literals false at level 0 left out, a unit enqueued and propagated.
// Returns 0 once the formula is refuted.
int pfa_cd_add(CD *S, const int32_t *lits, int n) {
    assert(S->nlim == 0);
    if (!S->ok) return 0;
    CD_FIT(S->addbuf, S->addcap, n);
    int32_t *buf = S->addbuf; int k = 0, drop = 0;
    for (int i = 0; i < n; i++) {   // seen: 1 + the sign the variable is in the clause with
        int32_t p = lits[i]; int v = p >> 1;
        assert(p >= 0 && v < S->n);
        if (S->val[p] == 1 || S->seen[v] == 2 - (p & 1)) drop = 1;
        else if (S->val[p] == 2 && !S->seen[v]) { S->seen[v] = 1 + (p & 1); buf[k++] = p; }
    }
    for (int i = 0; i < k; i++) S->seen[buf[i] >> 1] = 0;
    if (drop) return 1;
    if (k == 0) return S->ok = 0;
    if (k == 1) { cd_enqueue(S, buf[0], CD_NONE, 0); return S->ok = cd_propagate(S) == CD_NONE; }
    if (S->clock) WORK_ADD(S->clock, 4 * CD_W_WORD * (uint64_t)(k + 1));   // loading into the arena
    cd_attach(S, cd_alloc(S, buf, (uint32_t)k, 0, 0));
    return 1;
}
// The propagator called at every unit fixed point of pfa_cd_solve (see cd_explain); NULL: none.
void pfa_cd_theory(CD *S, uint32_t (*theory)(CD *, void *), void *ctx) { S->theory = theory; S->tctx = ctx; }
// The value each of the first n variables is first tried at, on every decision until changed; 2: the last value it had.
void pfa_cd_prefer(CD *S, const uint8_t *val, int n) { assert(n <= S->n); memcpy(S->pref, val, (size_t)n); }
// The saved values of the first n variables set from val, the target forgotten: the next decisions start there.
void pfa_cd_rephase(CD *S, const uint8_t *val, int n) {
    assert(n <= S->n);
    for (int v = 0; v < n; v++) S->phase[v] = val[v], S->target[v] = 2;
    S->target_len = 0; CD_WORK(S, VAR, n);
}

// The level to go back to from a conflict at the current level whose clause is unit at level jump: one level only
// when the jump is longer than CD_CHRONO levels and does not end among the assumptions' levels. Not in the first
// CD_CHRONO_C conflicts unless the jump would undo more than CD_CHRONO_BIG literals.
static inline int cd_back(const CD *S, int jump) {
    if (S->conflicts < CD_CHRONO_C && S->ntrail - S->lim[jump] <= CD_CHRONO_BIG) return jump;
    return jump >= S->nassume && S->nlim - jump > CD_CHRONO ? S->nlim - 1 : jump;
}
// Back to level 0 and what is left there from above propagated; 0 if that refutes the formula.
static int cd_home(CD *S) {
    cd_cancel(S, 0, 1);
    if (cd_propagate(S) != CD_NONE) S->ok = 0;
    return S->ok;
}

// The assumption p was found false at its turn: p and the assumptions its negation follows from, into S->core. The
// trail is walked from its end over the marked literals: a decision is an assumption (no other decision stands while
// the assumptions are being placed), an implied literal marks the others of its reason; level 0 needs no assumption.
static void cd_final(CD *S, int32_t p) {
    CD_FIT(S->core, S->corecap, S->nlim + 2);
    S->ncore = 0; S->core[S->ncore++] = p;
    if (S->level[p >> 1] == 0) return;
    int open = 1; S->seen[p >> 1] = 1;
    for (int i = S->ntrail - 1; i >= 0 && open; i--) {
        int32_t q = S->trail[i]; int v = q >> 1;
        if (!S->seen[v]) continue;
        S->seen[v] = 0; open--;
        if (S->reason[v] == CD_NONE) { S->core[S->ncore++] = q; continue; }
        uint32_t *h = cd_reason(S, S->reason[v]), size = h[0] >> CD_SHIFT; int32_t *l = (int32_t *)(h + 1);
        CD_WORK(S, CLAUSE, 1); CD_WORK(S, ANA, size);
        for (uint32_t j = 0; j < size; j++) { int u = l[j] >> 1; if (u != v && S->level[u] > 0 && !S->seen[u]) { S->seen[u] = 1; open++; } }
    }
    assert(open == 0);
}
// The failed assumptions of the last call that returned 0, a core: their count (0: refuted without any) and the literals.
int pfa_cd_core(CD *S, const int32_t **out) { *out = S->core; return S->ncore; }

// The ordered search: with on = 1 every decision is the unassigned variable of least index and no activity is kept,
// the activities and their increment saved into keep[n + 1]; with 0 the decisions are by activity again, those in
// keep. Suited to encodings that number the model's variables before those that follow from them. Called at level 0;
// the learned clauses, the phases and the target stay.
void pfa_cd_order(CD *S, int on, double *keep) {
    assert(S->nlim == 0);
    if (on) { memcpy(keep, S->act, (size_t)S->n * sizeof *keep); keep[S->n] = S->inc; }
    S->order = on; S->inc = on ? 1 : keep[S->n]; S->nheap = 0;
    for (int v = 0; v < S->n; v++) { S->act[v] = on ? -(double)v : keep[v]; S->hpos[v] = -1; }
    for (int v = 0; v < S->n; v++) if (S->val[2 * v] == 2) cd_hpush(S, v);
    CD_WORK(S, VAR, 2 * S->n);
}

// The lucky assignments (Biere's lucky phases, as in CaDiCaL): decisions without search. One pass decides every
// unassigned variable in index order, forward or backward, at one value, propagating after each; when that conflicts
// the variable takes the other value, once, and the pass is given up if that conflicts too. A Horn pass first
// decides, for every original clause not yet satisfied, its first unassigned literal of one sign, and then the rest
// at the other value. work_end: the count past which a pass is given up, -1 returned (UINT64_MAX: none); the count
// checked includes undoing the pass's trail.
#define CD_FITS(S, cost, end) ((S)->work <= (end) && (end) - (S)->work >= (cost))
#define CD_UNDO0(S) ((S)->nlim ? CD_W_UNDO * (uint64_t)((S)->ntrail - (S)->lim[0]) : 0)   // cd_cancel(S, 0, .)'s count
static int cd_lucky_pass(CD *S, int backward, int value, uint64_t work_end) {
    if (!CD_FITS(S, CD_W_VAR * (uint64_t)S->n, work_end)) return -1;
    CD_WORK(S, VAR, S->n);
    for (int k = 0; k < S->n; k++) {
        int v = backward ? S->n - 1 - k : k;
        if (S->val[2 * v] != 2) continue;
        if (S->work + CD_UNDO0(S) > work_end) { cd_cancel(S, 0, 0); return -1; }
        cd_newlevel(S); cd_enqueue(S, 2 * v + !value, CD_NONE, S->nlim); CD_WORK(S, DEC, 1);
        if (cd_propagate(S) == CD_NONE) continue;
        cd_cancel(S, S->nlim - 1, 0);   // a conflict: the other value for this variable, once
        cd_newlevel(S); cd_enqueue(S, 2 * v + value, CD_NONE, S->nlim); CD_WORK(S, DEC, 1);
        if (cd_propagate(S) != CD_NONE) { cd_cancel(S, 0, 0); return 0; }
    }
    return 1;
}
static int cd_lucky_horn(CD *S, int negative, uint64_t work_end) {
    if (!CD_FITS(S, CD_W_WORD * S->na, work_end)) return -1;
    CD_WORK(S, WORD, S->na);
    for (uint64_t at = 0; at < S->na; ) {
        if (S->work + CD_UNDO0(S) > work_end) { cd_cancel(S, 0, 0); return -1; }
        uint32_t *h = S->arena + at, n = h[0] >> CD_SHIFT; int32_t *l = (int32_t *)(h + 1), pick = -1; int sat = 0;
        at += 1 + n + ((h[0] & CD_LEARNT) ? 2 : 0);
        if (h[0] & (CD_DEAD | CD_LEARNT)) continue;
        for (uint32_t i = 0; i < n && !sat; i++) {
            if (S->val[l[i]] == 1) sat = 1;
            else if (S->val[l[i]] == 2 && (l[i] & 1) == negative && pick < 0) pick = l[i];
        }
        if (sat) continue;
        if (pick < 0) { cd_cancel(S, 0, 0); return 0; }
        cd_newlevel(S); cd_enqueue(S, pick, CD_NONE, S->nlim); CD_WORK(S, DEC, 1);
        if (cd_propagate(S) != CD_NONE) { cd_cancel(S, 0, 0); return 0; }
    }
    return cd_lucky_pass(S, 0, !negative, work_end);
}
// 1 with a model (pfa_cd_model) if one of the lucky assignments satisfies the formula, 0 otherwise; which: 1 forward
// false, 2 forward true, 3 backward false, 4 backward true, 5 negative Horn, 6 positive Horn. At level 0, nothing kept.
// Given up once the count passes work_end (a pass given up is no assignment, and no later one is made).
static int cd_lucky_until(CD *S, int *which, uint64_t work_end) {
    assert(S->nlim == 0);
    if (!S->ok || cd_propagate(S) != CD_NONE) return 0;
    for (int k = 1; k <= 6; k++) {
        int ok = k <= 4 ? cd_lucky_pass(S, k > 2, !(k & 1), work_end) : cd_lucky_horn(S, k == 5, work_end);
        if (ok < 0) return 0;
        if (!ok) continue;
        if (!CD_FITS(S, CD_W_VAR * (uint64_t)S->n + CD_UNDO0(S), work_end)) { cd_cancel(S, 0, 0); return 0; }   // the model's copy
        for (int u = 0; u < S->n; u++) S->model[u] = S->val[2 * u];
        CD_WORK(S, VAR, S->n);
        cd_cancel(S, 0, 0);
        if (which) *which = k;
        return 1;
    }
    return 0;
}

// 1 with a model (pfa_cd_model), 0 if refuted under the assumptions (for good when there are none), -1 at a limit:
// max_conflicts more conflicts (< 0: none), S->work at work_end (0: none), the deadline, a process CPU time (cpu_now; 0: none;
// it ends the run, it decides nothing). The assumptions are the first decisions, one level each; one found false
// there refutes, and the assumptions that made it false are the call's core (pfa_cd_core). Ends at level 0 except
// when paused at a limit. The learned clauses, activities and phases stay for the next call.
// The run's end (S->run_end, set by the class): the call ends, as at its limit, once its count plus the undoing of
// the trail (CD_UNDO0) would pass it; checked at the limit's check and after each conflict. work_end and the deadline
// are checked there too (a run of conflicts with no decision between them can be long on a large formula), work_end
// without the undo.
#define CD_PAST(S) loop_past((S)->work, (S)->run_end, CD_UNDO0(S))
int pfa_cd_solve(CD *S, const int32_t *assume, int nassume, int64_t max_conflicts, uint64_t work_end, double deadline) {
    assert(S->pause ? !nassume : !S->nlim);
    if (!S->ok) return 0;
    int64_t stop = max_conflicts < 0 ? INT64_MAX : S->conflicts + max_conflicts;
    double t_end = deadline;
    if (!work_end) work_end = UINT64_MAX;
    uint64_t ticks = 0; int64_t timed = S->props;   // the clock is read every 256 decisions and conflicts or 2^18 propagations, whichever comes first
#define CD_LATE() (S->work >= work_end || CD_PAST(S) || (t_end && (!(++ticks & 255) || S->props - timed > 1 << 18) && (timed = S->props, cpu_now() > t_end)))
    S->nassume = nassume; CD_WORK(S, VAR, nassume); S->ncore = 0;
    for (;;) {
        uint32_t confl = cd_settle(S);
        if (confl != CD_NONE) {
            // the conflict's level cl: the highest among the false clause's literals; how many are at it (when one:
            // `late`), the highest level below it
            uint32_t *h = cd_clause(S, confl), size = h[0] >> CD_SHIFT; int32_t *l = (int32_t *)(h + 1), late = -1; int cl = 0, below = 0, cnt = 0;
            for (uint32_t i = 0; i < size; i++) {
                int u = S->level[l[i] >> 1];
                if (u > cl) { below = cl; cl = u; cnt = 1; late = l[i]; }
                else if (u == cl) cnt++;
                else if (u > below) below = u;
            }
            if (cl == 0) { cd_cancel(S, 0, 1); return S->ok = 0; }
            // the target: the values of the longest trail that propagated without conflict (the levels below this one);
            // a variable without a forced value is first tried at its target value. Forgotten at growing intervals.
            int len = S->lim[S->nlim - 1];
            if (len > S->most) S->most = len;
            if (len > S->target_len) {
                CD_WORK(S, VAR, len);
                for (int i = 0; i < len; i++) S->target[S->trail[i] >> 1] = !(S->trail[i] & 1);
                S->target_len = len;
            }
            if (cnt == 1) {   // not a conflict: the clause implied its one literal of level cl at the level `below`
                // A lazy reason points into the theory log. Jump directly to the asserting level so
                // backtracking always removes a suffix, including every pointer into the part undone.
                cd_cancel(S, S->expand ? below : cl - 1, 1);
                cd_enqueue(S, late, confl, below);
                continue;
            }
            int ntrail = S->ntrail;
            cd_cancel(S, cl, 1);
            S->conflicts++;
            if (S->conflicts >= S->rephase_at) {
                CD_WORK(S, VAR, S->n);
                for (int v = 0; v < S->n; v++) { if (S->target[v] != 2) S->phase[v] = S->target[v]; S->target[v] = 2; }
                S->target_len = 0; S->rephase_at = S->conflicts + 1000 * ++S->rephase_k;
            }
            if (S->conflicts % 5000 == 0 && S->decay < 0.95) S->decay += 0.01;
            // the trail's recent mean; a trail well above it late in the run puts the restart off
            if (S->tqn == CD_TQ) S->tqsum -= S->tq[S->tqi]; else S->tqn++;
            S->tq[S->tqi] = (uint32_t)ntrail; S->tqsum += (uint32_t)ntrail; S->tqi = (S->tqi + 1) % CD_TQ;
            if (S->conflicts > 10000 && S->lqn == CD_LQ && ntrail > S->block_r * ((double)S->tqsum / S->tqn))
                S->lqn = S->lqi = 0, S->lqsum = 0;
            int back; uint32_t lbd, n = cd_analyze(S, confl, &back, &lbd);
            cd_cancel(S, S->expand ? back : cd_back(S, back), 1);
            if (n == 1) cd_enqueue(S, S->out[0], CD_NONE, 0);
            else { uint32_t c = cd_alloc(S, S->out, n, 1, lbd); cd_attach(S, c); cd_enqueue(S, S->out[0], c, back); }
            S->inc /= S->decay; S->cinc /= 0.999f;
            if (S->lqn == CD_LQ) S->lqsum -= S->lq[S->lqi]; else S->lqn++;
            S->lq[S->lqi] = lbd; S->lqsum += lbd; S->lqi = (S->lqi + 1) % CD_LQ; S->lbdsum += lbd;
            if (CD_LATE()) return S->pause || cd_home(S) ? -1 : 0;
            continue;
        }
        if (S->conflicts >= stop || CD_LATE()) return S->pause || cd_home(S) ? -1 : 0;
        int due = (uint64_t)S->conflicts >= S->next_reduce, swept = S->deadw > S->na + CD_DEADW;
        if (due || swept || (S->lqn == CD_LQ && (double)S->lqsum / CD_LQ * S->restart_k > (double)S->lbdsum / (double)S->conflicts)) {
            S->lqn = S->lqi = 0; S->lqsum = 0;
            int full = due || swept || (S->nzero > S->fixed && (uint64_t)S->props >= S->simp_at);
            cd_cancel(S, full || !S->keep ? 0 : S->nassume, 1);   // with keep the assumptions are not placed again after a restart
            if (full) {
                if (cd_propagate(S) != CD_NONE) return S->ok = 0;
                // the reduction and the rebuild, their counts known here (cd_reduce, cd_collect): not begun when they
                // cannot end before the run's end; the call ends at its limit and the kernel is spent
                uint64_t cost = (due ? CD_W_CLAUSE * 16 * (uint64_t)S->nlearnts : 0) + CD_W_WORD * (S->na + S->deadw) + CD_W_VAR * (2 * (uint64_t)S->n + (uint64_t)S->ntrail);
                if (loop_past(S->work, S->run_end, cost)) { S->spent = 1; return cd_home(S) ? -1 : 0; }
                if (due) cd_reduce(S);
                cd_collect(S);
            }
            continue;   // what stayed above the start of the level is propagated first
        }
        int32_t next = -1;
        while (S->nlim < nassume && next < 0) {
            int32_t p = assume[S->nlim];
            if (S->val[p] == 1) cd_newlevel(S);   // already true: a level of its own, empty
            else if (S->val[p] == 0) { cd_final(S, p); cd_home(S); return 0; }
            else next = p;
        }
        if (next < 0) {
            int v = -1;
            while (S->nheap && v < 0) { int u = cd_hpop(S); if (S->val[2 * u] == 2) v = u; }
            if (v < 0) {   // every variable assigned
                CD_WORK(S, VAR, S->n);
                for (int u = 0; u < S->n; u++) S->model[u] = S->val[2 * u];
                cd_home(S);
                return 1;
            }
            CD_WORK(S, DEC, 1);
            next = 2 * v + !(S->pref[v] != 2 ? S->pref[v] : S->target[v] != 2 ? S->target[v] : S->phase[v]);
        }
        cd_newlevel(S);
        cd_enqueue(S, next, CD_NONE, S->nlim);
    }
#undef CD_LATE
}
void pfa_cd_model(CD *S, uint8_t *val) { memcpy(val, S->model, (size_t)S->n); }

// Unit propagation of the assumptions from level 0, nothing kept: the values as 0/1, 2 unassigned (the literals fixed
// at level 0 included). Returns 0 on a conflict, the values then being those at the conflict.
// cd_propagate_until: no assumption is placed once the count, plus the read-out and the undo, would pass work_end;
// what is propagated by then is returned, no conflict by then reading as none (probe_cut set).
// cd_propagate_keep: the same, but a cut with keep set leaves the placed assumptions on the trail (the place kept in
// S->rp_*), and the next call with the same assumptions resumes there, making the same steps as one uncut call. The
// kernel must not be used in between.
static int cd_propagate_keep(CD *S, const int32_t *assume, int nassume, uint8_t *val_out, uint64_t work_end, int keep) {
    int ok, i;
    if (S->rp_on) { ok = S->rp_ok; i = S->rp_i; S->rp_on = 0; }
    else { assert(S->nlim == 0); ok = S->ok; i = 0; }
    for (; i < nassume && ok && S->work + CD_UNDO0(S) + CD_W_VAR * (uint64_t)(S->n + nassume) <= work_end; i++) {
        if (ms_poll(S->deadline, i)) break;
        int32_t p = assume[i];
        if (S->val[p] == 0) ok = 0;
        else if (S->val[p] == 2) { cd_newlevel(S); cd_enqueue(S, p, CD_NONE, S->nlim); ok = cd_propagate(S) == CD_NONE; }
    }
    S->probe_cut = ok && i < nassume;
    S->probe_need = CD_UNDO0(S) + CD_W_VAR * (uint64_t)(S->n + nassume);   // what the call must be able to end with
    if (S->probe_cut && keep) { S->rp_on = 1; S->rp_ok = ok; S->rp_i = i; return 1; }
    for (int v = 0; v < S->n; v++) val_out[v] = S->val[2 * v];
    CD_WORK(S, VAR, S->n + nassume);
    cd_cancel(S, 0, 0);
    return ok;
}
static int cd_propagate_until(CD *S, const int32_t *assume, int nassume, uint8_t *val_out, uint64_t work_end) { return cd_propagate_keep(S, assume, nassume, val_out, work_end, 0); }
// The same propagation's answer by counter-based propagation, the watches, the trail and the values untouched: 1 if
// the assumptions in order (after the literals of level 0) meet no conflict, 0 if they do. Every arena clause not
// satisfied at level 0 is read (dead ones too, until a rebuild) and keeps a count of its literals not false; a clause
// whose count falls to 1 is read for the literal left. Linear in the formula; the answer equals the watches' since a
// conflict does not depend on propagation order. Counted with the kernel's weights. Given up, reading as no conflict,
// once the count passes work_end (UINT64_MAX: none); its two reads of the arena are not begun when their counts would
// pass it (probe_cut set, probe_need the next part's count). The state is kept in S->pc so the next call resumes where
// this one stopped, making the same steps as one uncut call; it is freed when the probe ends, and with the kernel.
typedef struct { int phase, ok, i, draining, qh, qt; uint32_t nc; uint64_t nocc; uint32_t *ostart, *occ, *cref, *cnt, *fill; uint8_t *val; int32_t *q; } CDProbe;
static void cd_probe_free(CD *S) {
    CDProbe *P = S->pc; if (!P) return;
    free(P->ostart); free(P->occ); free(P->cref); free(P->cnt); free(P->fill); free(P->val); free(P->q); free(P); S->pc = NULL;
}
// A probe cut and kept (either form) that its owner will not take up again: its assumptions taken off the trail
// (cd_cancel's own count), its state freed. Nothing when none is kept.
static void cd_probe_drop(CD *S) {
    if (S->rp_on) { S->rp_on = 0; cd_cancel(S, 0, 0); }
    cd_probe_free(S);
}
static int cd_probe_counts(CD *S, const int32_t *assume, int nassume, uint64_t work_end) {
    assert(S->nlim == 0);
    S->probe_cut = 0; S->probe_need = 0;
    if (!S->ok) return 0;
    CDProbe *P = S->pc;
    uint64_t scanned = 0;
    if (!P) {   // the clauses not satisfied at level 0, and their literals not false
        uint64_t first = CD_W_WORD * S->na + CD_W_VAR * 2 * (uint64_t)S->n;
        if (S->work > work_end || work_end - S->work < first) { S->probe_need = first; return S->probe_cut = 1; }
        CD_WORK(S, WORD, S->na); CD_WORK(S, VAR, 2 * (uint64_t)S->n);   // the first read, and the counts zeroed
        P = S->pc = calloc(1, sizeof *P);
        P->ostart = calloc(2 * (size_t)S->n + 1, sizeof *P->ostart);
        for (uint64_t at = 0; at < S->na; ) {
            if (ms_poll(S->deadline, scanned++)) goto expired;
            uint32_t *h = S->arena + at, n = h[0] >> CD_SHIFT; int32_t *l = (int32_t *)(h + 1); int sat = 0;
            at += 1 + n + ((h[0] & CD_LEARNT) ? 2 : 0);
            for (uint32_t i = 0; i < n && !sat; i++) sat = S->val[l[i]] == 1;
            if (sat) continue;
            P->nc++;
            for (uint32_t i = 0; i < n; i++) if (S->val[l[i]] == 2) { P->ostart[l[i] + 1]++; P->nocc++; }
        }
        P->phase = 1;
    }
    if (P->phase == 1) {   // the second read, the arrays, the lists
        uint64_t build = CD_W_WORD * S->na + CD_W_VAR * 6 * (uint64_t)S->n + CD_W_WATCH * P->nocc;
        if (S->work > work_end || work_end - S->work < build) { S->probe_need = build; return S->probe_cut = 1; }
        CD_WORK(S, WORD, S->na); CD_WORK(S, VAR, 6 * (uint64_t)S->n); CD_WORK(S, WATCH, P->nocc);
        uint32_t *ostart = P->ostart;
        for (int p = 0; p < 2 * S->n; p++) ostart[p + 1] += ostart[p];
        P->occ = malloc((P->nocc + 1) * sizeof *P->occ); P->cref = malloc(((size_t)P->nc + 1) * sizeof *P->cref); P->cnt = malloc(((size_t)P->nc + 1) * sizeof *P->cnt);
        P->fill = malloc(2 * (size_t)S->n * sizeof *P->fill); memcpy(P->fill, ostart, 2 * (size_t)S->n * sizeof *P->fill);
        P->val = malloc(2 * (size_t)S->n); memcpy(P->val, S->val, 2 * (size_t)S->n);
        P->q = malloc(((size_t)S->n + 1) * sizeof *P->q); P->ok = 1;
        uint32_t nc = 0;
        for (uint64_t at = 0; at < S->na; ) {
            if (ms_poll(S->deadline, scanned++)) goto expired;
            uint32_t c = (uint32_t)at, *h = S->arena + at, n = h[0] >> CD_SHIFT, k = 0; int32_t *l = (int32_t *)(h + 1), last = -1; int sat = 0;
            at += 1 + n + ((h[0] & CD_LEARNT) ? 2 : 0);
            for (uint32_t i = 0; i < n && !sat; i++) sat = S->val[l[i]] == 1;
            if (sat) continue;
            for (uint32_t i = 0; i < n; i++) if (S->val[l[i]] == 2) { P->occ[P->fill[l[i]]++] = nc; k++; last = l[i]; }
            P->cref[nc] = c; P->cnt[nc++] = k;
            if (k == 0) P->ok = 0;   // false at level 0: not after the kernel's propagation, read as the watches would
            else if (k == 1 && P->val[last] == 2) { P->val[last] = 1; P->val[last ^ 1] = 0; P->q[P->qt++] = last; }
        }
        P->phase = 2;
    }
    uint32_t *ostart = P->ostart, *occ = P->occ, *cref = P->cref, *cnt = P->cnt; uint8_t *val = P->val; int32_t *q = P->q;
    int ok = P->ok, cut = 0;
    for (;;) {   // each assumption placed, then its propagation: the order of one uncut call
        if (P->draining) {
            while (P->qh < P->qt && ok) {
                if (S->work > work_end) { cut = 1; break; }
                int32_t f = q[P->qh++] ^ 1;   // false now
                CD_WORK(S, PROP, 1); CD_WORK(S, WATCH, ostart[f + 1] - ostart[f]);
                for (uint32_t j = ostart[f]; j < ostart[f + 1] && ok; j++) {
                    if (ms_poll(S->deadline, j)) goto expired;
                    uint32_t c = occ[j];
                    if (--cnt[c] > 1) continue;
                    uint32_t *h = S->arena + cref[c], n = h[0] >> CD_SHIFT; int32_t *l = (int32_t *)(h + 1), u = -1; int sat = 0;
                    CD_WORK(S, LIT, n);
                    for (uint32_t i = 0; i < n && !sat; i++) { if (val[l[i]] == 1) sat = 1; else if (val[l[i]] == 2) u = l[i]; }
                    if (sat) continue;
                    if (u < 0) ok = 0;   // every literal false: the conflict
                    else { val[u] = 1; val[u ^ 1] = 0; q[P->qt++] = u; }
                }
            }
            if (cut) break;
            P->draining = 0;
        }
        if (!ok || P->i >= nassume) break;
        int32_t p = assume[P->i++];
        if (val[p] == 0) { ok = 0; break; }
        if (val[p] == 1) continue;
        val[p] = 1; val[p ^ 1] = 0; q[P->qt++] = p;
        P->draining = 1;
    }
    P->ok = ok;
    if (cut) { S->probe_cut = 1; return 1; }
    cd_probe_free(S);
    return ok;
expired:
    cd_probe_free(S);
    return S->probe_cut = 1;
}

// Minimum cuts and bipartite matchings shared across problem classes: WFlow, a Dinic maximum flow with a single-path
// ceiling mode (weighted cover's presolve, crossover and region move; treedepth's separators; project scheduling's cut;
// hypergraph partitioning's flow refinement), the maximum weight independent set of a bipartite graph by a minimum cut
// (wflow_mwis), the exact cut of an Ising component whose bonds can all be satisfied (uhps_spin_cut), and the maximum
// matching of a bipartite graph with Konig's maximum independent set (bipartite_mis: cover's region move and crossover,
// treedepth's Hall move).
#ifndef UHPS_FLOW_C
#define UHPS_FLOW_C
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

// Minimum cut workspace. The caller charges construction separately from cut traversals.
// end > 0: wflow_cut gives up at that process CPU time with cut 0 (no cut); cut 1 when it ends with one.
// tend > 0: wflow_cut's traversals stay below tend; it stops before the one that would reach it, with cut 0 and tstop 1
// (F's arcs, levels and in[] then hold nothing to read). tend 0 (as calloc leaves it): no such limit.
typedef struct { long ncap, acap; int *aoff, *ato, *rev, *lev, *it, *qu, *stk, *arc; int64_t *cap; double end; int cut; uint64_t tend; int tstop; } WFlow;

static void wflow_room(WFlow *F, int N, int M) {
    if (N + 1L > F->ncap) {
        F->ncap = 2L * (N + 1L);
        F->aoff = realloc(F->aoff, (F->ncap + 1) * sizeof(int)); F->lev = realloc(F->lev, F->ncap * sizeof(int));
        F->it = realloc(F->it, F->ncap * sizeof(int)); F->qu = realloc(F->qu, F->ncap * sizeof(int));
        F->stk = realloc(F->stk, F->ncap * sizeof(int)); F->arc = realloc(F->arc, F->ncap * sizeof(int));
    }
    if (M > F->acap) {
        F->acap = 2L * M;
        F->ato = realloc(F->ato, F->acap * sizeof(int)); F->rev = realloc(F->rev, F->acap * sizeof(int));
        F->cap = realloc(F->cap, F->acap * sizeof(int64_t));
    }
}

static void wflow_free(WFlow *F) { free(F->aoff); free(F->ato); free(F->rev); free(F->lev); free(F->it); free(F->qu); free(F->stk); free(F->arc); free(F->cap); }

// A complete cut marks the residual source side in lev. Dinic charges each traversal.
// With a ceiling use a single shortest path per search, newest arcs first, charging
// the level reset and discoveries. A flow at the ceiling gives no cut.
static inline uint64_t wflow_search(WFlow *F, int N, int s, int t, int64_t ceiling) {
    uint64_t trav = 0;
    const uint64_t tlast = F->tend ? F->tend - 1 : UINT64_MAX;   // trav == tlast: no traversal more
    #define WF_TRAV() do { if (trav == tlast) { F->tstop = 1; return trav; } trav++; } while (0)
    const int64_t INF = INT64_MAX / 4;
    F->cut = 0; F->tstop = 0;
    int64_t flow = 0;
    for (long path = 0;;) {
        if (F->end > 0 && cpu_now() >= F->end) return trav;
        uint64_t before = trav;
        for (int x = 0; x < N; x++) F->lev[x] = -1;
        int qh = 0, qt = 0; F->qu[qt++] = s; F->lev[s] = 0;
        while (qh < qt && (!ceiling || F->lev[t] < 0)) {
            int x = F->qu[qh++];
            for (int i = F->aoff[x]; i < F->aoff[x + 1]; i++) {
                if (!ceiling) WF_TRAV();
                int a = ceiling ? F->aoff[x + 1] - 1 - (i - F->aoff[x]) : i, y = F->ato[a];
                if (F->cap[a] <= 0 || F->lev[y] >= 0) continue;
                F->lev[y] = F->lev[x] + 1; F->qu[qt++] = y;
                if (ceiling) F->it[y] = a;
            }
        }
        if (ceiling) {
            trav += N + qt;
            if (flow >= ceiling) return trav;
        }
        if (F->lev[t] < 0) {
            // The failed level search visits exactly the source side. Reuse
            // its marks and charge that traversal for extracting the cut.
            if (!ceiling) {
                if (trav - before > tlast - trav) { F->tstop = 1; return tlast; }
                trav += trav - before;
            }
            for (int x = 0; x < N; x++) F->lev[x] = F->lev[x] >= 0;
            F->cut = 1;
            return trav;
        }
        if (!ceiling) memcpy(F->it, F->aoff, N * sizeof(int));
        for (;;) {
            if (F->end > 0 && !(++path & 63) && cpu_now() >= F->end) return trav;
            int sp = 0, x = s;
            if (ceiling) {
                for (x = t; x != s; x = F->ato[F->rev[F->it[x]]]) F->arc[sp++] = F->it[x];
            } else while (x != t) {
                int a = F->it[x], found = 0;
                for (; a < F->aoff[x + 1]; a++) { WF_TRAV(); int y = F->ato[a]; if (F->cap[a] > 0 && F->lev[y] == F->lev[x] + 1) { found = 1; break; } }
                F->it[x] = a;
                if (!found) { F->lev[x] = -2; if (sp == 0) break; x = F->stk[--sp]; F->it[x]++; continue; }
                F->stk[sp] = x; F->arc[sp++] = a; x = F->ato[a];
            }
            if (!ceiling && x != t) break;
            int64_t f = ceiling ? ceiling : INF;
            for (int i = 0; i < sp; i++) if (F->cap[F->arc[i]] < f) f = F->cap[F->arc[i]];
            for (int i = 0; i < sp; i++) { F->cap[F->arc[i]] -= f; F->cap[F->rev[F->arc[i]]] += f; }
            if (ceiling) { flow += f; break; }
        }
    }
    #undef WF_TRAV
}

static uint64_t wflow_cut(WFlow *F, int N, int s, int t) { return wflow_search(F, N, s, t, 0); }

static void wflow_arc(WFlow *F, int x, int y, int64_t c, int64_t back) {
    int p = F->it[x]++, r = F->it[y]++;
    F->ato[p] = y; F->cap[p] = c; F->rev[p] = r;
    F->ato[r] = x; F->cap[r] = back; F->rev[r] = p;
}

// Enumerate the same arc pairs twice, counting the rows then filling them in order.
static void wflow_pass(WFlow *F, int N, int fill) {
    if (!fill) { memset(F->lev, 0, N * sizeof(int)); return; }
    F->aoff[0] = 0;
    for (int x = 0; x < N; x++) F->aoff[x + 1] = F->aoff[x] + F->lev[x];
    memcpy(F->it, F->aoff, N * sizeof(int));
}

static inline void wflow_edge(WFlow *F, int fill, int x, int y, int64_t c, int64_t back) {
    if (fill) wflow_arc(F, x, y, c, back);
    else { F->lev[x]++; F->lev[y]++; }
}

// A maximum weight independent set is the reachable left side and the unreachable right side.
// Each edge runs from side 1 to side 2. Only left rows have entries in ladj.
static uint64_t wflow_mwis(WFlow *F, int n, const char *side, const int64_t *w, const int *loff, const int *ladj, char *in) {
    int s = n, t = n + 1, N = n + 2;
    wflow_room(F, N, 2 * (n + loff[n]));
    // Cutting either whole side costs less than INT64_MAX. Each residual pair sums to its initial capacity.
    for (int pass = 0; pass < 2; pass++) {
        wflow_pass(F, N, pass);
        for (int i = 0; i < n; i++) {
            if (side[i] != 1) { wflow_edge(F, pass, i, t, w[i], 0); continue; }
            wflow_edge(F, pass, s, i, w[i], 0);
            for (int j = loff[i]; j < loff[i + 1]; j++) wflow_edge(F, pass, i, ladj[j], INT64_MAX, 0);
        }
    }
    uint64_t trav = wflow_cut(F, N, s, t);
    if (F->cut) for (int i = 0; i < n; i++) in[i] = (side[i] == 1) == (F->lev[i] == 1);
    return trav;
}

// A residual bond can reach twice its capacity. Scale by an exact power of
// two and refuse any term that would lose a bit.
static int spin_arc(WFlow *f, int x, int y, double value, int shift, int bond) {
    double w = ldexp(fabs(value), shift);
    if (!(w < 0x1p62) || w != trunc(w) || (!w && value)) return 0;
    wflow_arc(f, x, y, w, bond ? w : 0);
    return 1;
}

// Change signs so every bond prefers agreement. In these coordinates the excess
// over satisfying every term is twice the cut, with fields as terminal arcs.
// Zero in out leaves a frustrated or unfinished component to the walk.
int uhps_spin_cut(int n, const int64_t *off, const int *col, const double *J, const double *h, double end, int *out) {
    int *q = malloc(n * sizeof(int)), *at = malloc(n * sizeof(int)), *deg = malloc(n * sizeof(int));
    WFlow f = {.end = end};
    int fixed = 0;
    for (int root = 0; root < n; root++) if (!out[root]) {
        if (end && cpu_now() >= end) break;
        int k = 1, ok = 1, pos = 0, neg = 0;
        long arcs = 0;
        double high = 0;
        q[0] = root; out[root] = 1;
        for (int i = 0; i < k; i++) {
            if (end && !(i & 255) && cpu_now() >= end) { ok = 0; break; }
            int x = q[i];
            at[x] = i; deg[i] = 1;
            pos += h[x] * out[x] > 0; neg += h[x] * out[x] < 0;
            if (fabs(h[x]) > high) high = fabs(h[x]);
            for (long a = off ? off[x] : (long)x*n, b = off ? off[x+1] : (long)(x+1)*n; a < b; a++) {
                if (!J[a]) continue;
                int y = col ? col[a] : a - (long)x*n;
                if (x == y) continue;
                int sign = J[a] < 0 ? out[x] : -out[x];
                if (!out[y]) { out[y] = sign; q[k++] = y; }
                else if (out[y] != sign) ok = 0;
                if (!ok && k == n) break;
                deg[i]++;
                if (ok && fabs(J[a]) > high) high = fabs(J[a]);
            }
            if (!ok && k == n) break;
            arcs += deg[i] + 1L;
        }
        if (arcs > INT_MAX || !isfinite(high)) ok = 0;
        if (ok && pos && neg) {
            int shift = 61 - ilogb(high);
            wflow_room(&f, k+2, arcs);
            f.aoff[0] = 0;
            for (int i = 0; i < k; i++) f.aoff[i+1] = f.aoff[i] + deg[i];
            f.aoff[k+1] = f.aoff[k] + neg; f.aoff[k+2] = arcs;
            memcpy(f.it, f.aoff, (k+2)*sizeof(int));
            for (int i = 0; i < k && ok; i++) {
                if (end && !(i & 255) && cpu_now() >= end) { ok = 0; break; }
                int x = q[i], plus = h[x] * out[x] < 0;
                ok = spin_arc(&f, plus ? k : i, plus ? i : k+1, h[x], shift, 0);
                for (long a = off ? off[x] : (long)x*n, b = off ? off[x+1] : (long)(x+1)*n; a < b; a++) {
                    int y = col ? col[a] : a - (long)x*n;
                    if (y > x && J[a] && !spin_arc(&f, i, at[y], J[a], shift, 1)) { ok = 0; break; }
                }
            }
            if (ok) { wflow_cut(&f, k+2, k, k+1); ok = f.cut; }
        }
        for (int i = 0; i < k; i++) {
            if (!ok) out[q[i]] = 2;
            else if (pos && (!neg || !f.lev[i])) out[q[i]] *= -1;
        }
        if (ok) fixed += k;
    }
    for (int i = 0; i < n; i++) if (out[i] == 2) out[i] = 0;
    free(q); free(at); free(deg); wflow_free(&f);
    return fixed;
}

#define MATCH_INF (1 << 30)

// Matching, DFS and BFS scratch share one allocation.
typedef struct {
    int *mate, *dist, *it, *queue, *stack;
    char *side, *in;
} Matching;

static Matching matching_open(int n) {
    int *p = malloc(5L * (n + 1L) * sizeof(int));
    return (Matching){p, p + n, p + 2L * n, p + 3L * n, p + 4L * n, malloc(n + 1L), malloc(n + 1L)};
}

static void matching_close(Matching m) { free(m.mate); free(m.side); free(m.in); }

// A matching's limit under a run's end (common.c's cap). With work, the walk's count: layered phases, each checked
// first with the rest of the solve at its most (fixed beside the traversals) and abandoned past cap traversals, counted
// in phases. Without work: unlayered DFS rounds, each reserving one edge scan against the traversals made.
typedef struct {
    const uint64_t *work; double *phases; uint64_t fixed, cap;
    int *capped; long end;
} MatchLimit;

// Label alternating paths from the free left vertices. No free right reached means
// a maximum matching, with the reached left and unreached right forming a maximum independent set.
static int match_levels(int V, const int *off, const int *nbr, Matching m, uint64_t *trav) {
    int qh = 0, qt = 0, found = 0;
    memset(m.in, 0, V);
    for (int a = 0; a < V; a++) if (m.side[a] == 1) {
        m.dist[a] = m.mate[a] < 0 ? 0 : MATCH_INF;
        if (!m.dist[a]) { m.in[a] = 1; m.queue[qt++] = a; }
    }
    while (qh < qt) {
        int a = m.queue[qh++];
        for (int i = off[a]; i < off[a + 1]; i++) {
            int j = nbr[i]; (*trav)++;
            if (m.side[j] != 2 || m.in[j]) continue;
            m.in[j] = 1;
            int b = m.mate[j];
            if (b < 0) found = 1;
            else if (!m.in[b]) { m.in[b] = 1; m.dist[b] = m.dist[a] + 1; m.queue[qt++] = b; }
        }
    }
    return found;
}

// Warm start greedily, then augment with layered phases or unlayered DFS rounds.
// Only the layered search charges the greedy, breadth-first and alternating scans.
// Return the minimum cover size and mark its complement in m.in, or -1 on refusal.
static int bipartite_mis(int V, const int *off, const int *nbr, Matching m, uint64_t *traversed, const MatchLimit *limit) {
    int layered = !limit || limit->work;
    int *mate = m.mate, *dist = m.dist, *itp = m.it, *sk = m.stack;
    char *side = m.side, *z = m.in;
    uint64_t trav = *traversed;
    for (int a = 0; a < V; a++) if (side[a] == 1 && mate[a] < 0) {
        for (int i = off[a]; i < off[a + 1]; i++) {
            int j = nbr[i]; trav += layered;
            if (side[j] == 1) abort();
            if (side[j] == 2 && mate[j] < 0) { mate[a] = j; mate[j] = a; break; }
        }
    }
    for (;;) {
        int found = 0;
        if (!layered) {
            if (!cap_try(trav, off[V], limit->end, limit->capped)) { *traversed = trav; return -1; }
            memset(dist, 0, V * sizeof(int));   // each right vertex reached once per round
        } else {
            if (limit) {
                uint64_t cost = (trav + 4 * (uint64_t)off[V]) * (MEM_SEQ + 2 * MEM_LINE) + limit->fixed;
                if (!cap_try(*limit->work, cost, limit->end, limit->capped) || trav > limit->cap) { *traversed = trav; return -1; }
                (*limit->phases)++;
            }
            uint64_t before = trav;
            found = match_levels(V, off, nbr, m, &trav);
            if (!found) { trav += trav - before; break; }   // same scan charged for reachability
        }
        for (int a = 0; a < V; a++) if (side[a] == 1) itp[a] = off[a];
        for (int a0 = 0; a0 < V; a0++) {
            if (side[a0] != 1 || mate[a0] >= 0) continue;
            int sp = 0; sk[sp++] = a0;
            while (sp > 0) {
                int x = sk[sp - 1];
                if (itp[x] == off[x + 1]) { dist[x] = MATCH_INF; sp--; continue; }
                int j = nbr[itp[x]++]; trav++;
                if (side[j] != 2 || (!layered && dist[j])) continue;
                if (!layered) dist[j] = 1;
                int b = mate[j];
                if (b < 0) {   // each stack vertex takes its last edge
                    for (int t = sp - 1; t >= 0; t--) { int y = sk[t], jj = nbr[itp[y] - 1]; mate[y] = jj; mate[jj] = y; }
                    found = 1; break;
                }
                if (!layered) itp[b] = off[b];
                if (!layered || dist[b] == dist[x] + 1) sk[sp++] = b;
            }
        }
        if (!found) break;
    }
    uint64_t scans = 0;
    if (!layered && match_levels(V, off, nbr, m, &scans)) abort();
    int msize = 0;
    for (int a = 0; a < V; a++) {
        if (side[a] == 1) msize += mate[a] >= 0;
        else z[a] = side[a] == 2 && !z[a];
    }
    *traversed = trav;
    return msize;
}
#endif

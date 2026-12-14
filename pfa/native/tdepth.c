// Treedepth: a decomposition is a rooted forest on the vertices in which every edge joins a vertex and one of its
// ancestors; its depth is the most vertices on a root-to-leaf path. Built top-down by nested dissection: a connected part
// of at most `exact` vertices is solved exactly over its vertex subsets; a larger one puts a separator as a chain and the
// rest below it. The separator is the cheapest by its size over the drop of a depth model (size to a power) from the part
// to its largest remaining part, of: the cut vertex leaving the smallest largest part (DFS low points), a prefix of the
// vertices by degree, a BFS level from a far vertex kept to its vertices with a neighbour in the next, and the least
// vertex separators between narrow to wide ends of the levels (minimum cuts,
// wcover.c's Dinic). Each rebuilt forest is replaced by the elimination tree of its reverse preorder, never deeper.
// The walk is the region move (CVRP's and ATSP's): the decision form draws a vertex at the deepest level, the region is
// the subtree of its highest ancestor within a drawn size, rebuilt under fresh draws and spliced back when no deeper; and
// the Hall move: a segment of its root path and the subtree below it exchange a least vertex cover of the edges between
// them (a maximum matching), so the segment's vertices with fewer neighbours below than themselves leave the path. The
// forest is held as a preorder with subtree sizes, so a subtree is a range and a rebuild writes the same range; the
// vertices outside it keep their places. pfa_tdp_*().
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "common.c"

#define TDP_PIECE 0.125   // pendant pieces of at most this share of a part are built after the rest
#define TDP_BIGREGION 4096   // region moves on more vertices always set pendant pieces aside (else peels repeat)

typedef struct {
    int n;
    const int *off, *adj;
    int *par, *pre, *pos, *sz, *lev;   // the forest: parents (-1 a root), preorder, places in it, subtree sizes, depths (a root 1)
    int *cnt, h;                       // vertices per depth; the depth
    int *bpar, bh;                     // the best forest's parents and depth
    int *tpar, *tsz, *tlev, *tpre;     // a rebuild's
    int *buf, *job, *q, *dist, *in, *seen, ist, sst;
    int *lc, *kc;                      // a BFS's vertices per level and those with a neighbour in the next
    int *deep, nd, dirty;              // the vertices at the deepest level
    int *mid, *sd, *sepm, sepst, *fsep, fst;   // a band's vertices' places in the flow network; the best separator's and the cut's stamps
    int *ad, *as, *am, *ax, *ait;      // the cut vertices' DFS: low points, subtree sizes, the sizes cut off (sum, largest), iterators
    double *sc;                        // a level's price
    int *rk, *uf, *co, *ch, *in2, ist2;   // the elimination tree's ranks, union-find, children; the region's stamps
    int exact, *loc;                   // parts of at most this many vertices solved exactly; their local indices
    int *ha, hcap;                     // the Hall move's edges
    int piece;                         // 1: a build sets pendant pieces aside (the first build, large regions, half the rest)
    uint32_t enb[32];                  // a small part's neighbourhoods as bits
    unsigned char *ex, *ea;            // its depths per vertex subset and the best top vertex
    int rounds, bands, big;            // BFS rounds per separator, minimum cuts per round (one past big vertices)
    WFlow F;
    int rmin, lb;
    double noise, gamma;
    uint64_t rng;
    long work, kicks, accepted, improved, wcap, hwork;   // hwork: the Hall moves' share of the work
    long ew0, ewf, eb;                 // the current start's work at its start and at its last fall, the work it cost
    int eh, fresh;                     // the current start's least depth; 1: the walk started from its own build
    double cpu_end;
    int late;
    long cend;                         // a slice's end in counted work (common.c's cap; LONG_MAX outside a slice)
    int capped;                        // a step refused at cend: the call unwinds, charging nothing more
} Dp;

// cost more counted work fits under cend; a refusal sets capped, and every check after it in the call fails
static inline int dp_fits(Dp *D, long cost) {
    if (D->capped) return 0;
    if (cap_fits(D->work, cost, D->cend)) return 1;
    D->capped = 1;
    return 0;
}

static long dp_vol(const Dp *D, const int *v, int c) {   // the list entries of v[0 .. c)
    long s = 0;
    for (int i = 0; i < c; i++) s += D->off[v[i] + 1] - D->off[v[i]];
    return s;
}

static int dp_late(Dp *D) {
    if (D->late) return 1;
    if (D->work >= D->wcap) return D->late = 1;
    if (D->cpu_end == 0) return 0;
    return D->late = cpu_now() >= D->cpu_end;
}

// whether the CPU deadline is past (a separator's cuts and hubs are skipped then, a cut under way given up, a
// region's rebuild dropped)
static int dp_past(Dp *D) { return D->cpu_end > 0 && cpu_now() >= D->cpu_end; }

// BFS within the vertices stamped `in`, skipping x, from s: q gets the order, dist the levels; returns the count (cut
// short when capped)
static int dp_bfs(Dp *D, int s, int x) {
    int st = ++D->sst, a = 0, b = 0;
    D->seen[s] = st; D->dist[s] = 0; D->q[b++] = s;
    while (a < b) {
        int v = D->q[a++];
        if (!dp_fits(D, D->off[v + 1] - D->off[v])) return b;
        for (int i = D->off[v]; i < D->off[v + 1]; i++) {
            int u = D->adj[i];
            if (D->in[u] != D->ist || D->seen[u] == st || u == x) continue;
            D->seen[u] = st; D->dist[u] = D->dist[v] + 1; D->q[b++] = u;
        }
        D->work += D->off[v + 1] - D->off[v];
    }
    return b;
}

// the least vertex separator between the vertices of side 0 and of side 2 in sd (a minimum cut on side 1, each vertex
// split by an arc of 1, the cut nearest side 0); its vertices stamped in fsep; *a the low side's size. 0 when the CPU
// deadline ends the cut first, or capped
static int dp_flow(Dp *D, const int *v, int c, int *a) {
    int nm = 0, M = 0, low = 0, ns = 0, nt = 0;
    for (int i = 0; i < c; i++) {
        int u = v[i], du = D->sd[u];
        if (du == 0) { low++; continue; }
        if (du == 2) continue;
        if (!dp_fits(D, D->off[u + 1] - D->off[u])) return 0;
        D->mid[u] = nm++;
        int hs = 0, ht = 0;
        for (int j = D->off[u]; j < D->off[u + 1]; j++) {
            int w = D->adj[j];
            if (D->in[w] != D->ist) continue;
            int dw = D->sd[w];
            if (dw == 0) hs = 1; else if (dw == 2) ht = 1; else M += 2;
        }
        M += 2 * (1 + hs + ht); ns += hs; nt += ht;
        D->work += D->off[u + 1] - D->off[u];
    }
    int N = 2 * nm + 2, s = 2 * nm, t = s + 1;
    // Dinic's traversals: the flow f is at most the vertices beside either side; a phase augments at least once and
    // reads at most 2M + N besides N per path, the last two searches M each
    long f = ns < nt ? ns : nt;
    if (!dp_fits(D, f * (2L * M + 2L * N) + 2L * M)) return 0;
    WFlow *F = &D->F;
    wflow_room(F, N, M);
    int *deg = F->lev, *fill = F->it;
    for (int x = 0; x < N; x++) deg[x] = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (pass) {
            F->aoff[0] = 0;
            for (int x = 0; x < N; x++) F->aoff[x + 1] = F->aoff[x] + deg[x];
            for (int x = 0; x < N; x++) fill[x] = F->aoff[x];
        }
        #define DP_ARC(x, y, cp) do { if (!pass) { deg[x]++; deg[y]++; } else { int p_ = fill[x]++, r_ = fill[y]++; \
            F->ato[p_] = y; F->cap[p_] = cp; F->ato[r_] = x; F->cap[r_] = 0; F->rev[p_] = r_; F->rev[r_] = p_; } } while (0)
        for (int i = 0; i < c; i++) {
            int u = v[i], du = D->sd[u];
            if (du != 1) continue;
            int x = 2 * D->mid[u], hs = 0, ht = 0;
            DP_ARC(x, x + 1, 1);
            for (int j = D->off[u]; j < D->off[u + 1]; j++) {
                int w = D->adj[j];
                if (D->in[w] != D->ist) continue;
                int dw = D->sd[w];
                if (dw == 0) hs = 1; else if (dw == 2) ht = 1; else DP_ARC(x + 1, 2 * D->mid[w], INT64_MAX / 4);
            }
            if (hs) DP_ARC(s, x, INT64_MAX / 4);
            if (ht) DP_ARC(x + 1, t, INT64_MAX / 4);
        }
        #undef DP_ARC
    }
    F->end = D->cpu_end;
    D->work += (long)wflow_cut(F, N, s, t);
    if (!F->cut) return 0;
    int k = 0, st = ++D->fst;
    for (int i = 0; i < c; i++) {
        int u = v[i], du = D->sd[u];
        if (du != 1) continue;
        int x = 2 * D->mid[u];
        if (F->lev[x] && !F->lev[x + 1]) { D->fsep[u] = st; k++; }
        else if (F->lev[x + 1]) low++;
    }
    *a = low;
    return k;
}

// a separator's price: of k vertices leaving a largest part of l of c, its size over what it takes off the depth's model
// of a part's size x, x^g (g 0: log x)
static double dp_price(const Dp *D, int k, int l, int c) {
    return D->gamma > 0 ? k / (pow(c, D->gamma) - pow(l, D->gamma)) : k / log((double)c / (l > 0 ? l : 1));
}

// the vertex whose removal leaves the smallest largest part (a DFS's low points: a child's subtree is cut off when it
// reaches no higher than the vertex); returns that part's size, *best the vertex (ties at random)
static int dp_cut_vertex(Dp *D, const int *v, int c, int *best) {
    int st = ++D->sst, sp = 0, t = 0, r = v[0], bl = c, ties = 0;
    int *disc = D->dist, *low = D->ad, *sub = D->as, *sum = D->am, *big = D->ax, *it = D->ait, *stk = D->q;
    D->seen[r] = st; disc[r] = low[r] = t++; sub[r] = 1; sum[r] = big[r] = 0; it[r] = D->off[r]; stk[sp++] = r;
    while (sp) {
        int u = stk[sp - 1];
        if (it[u] < D->off[u + 1]) {
            int w = D->adj[it[u]++];
            if (D->in[w] != D->ist) continue;
            if (D->seen[w] != st) {
                D->seen[w] = st; disc[w] = low[w] = t++; sub[w] = 1; sum[w] = big[w] = 0; it[w] = D->off[w]; stk[sp++] = w;
            } else if (disc[w] < low[u]) low[u] = disc[w];
            continue;
        }
        D->work += D->off[u + 1] - D->off[u];
        if (--sp == 0) break;
        int p = stk[sp - 1];
        sub[p] += sub[u];
        if (low[u] < low[p]) low[p] = low[u];
        if (low[u] >= disc[p]) { sum[p] += sub[u]; if (sub[u] > big[p]) big[p] = sub[u]; }
    }
    for (int i = 0; i < c; i++) {
        int u = v[i], l = c - 1 - sum[u] > big[u] ? c - 1 - sum[u] : big[u];
        if (l < bl) { bl = l; *best = u; ties = 1; }
        else if (l == bl && rng_below(&D->rng, ++ties) == 0) *best = u;
    }
    return bl;
}

// the hubs: removing the k vertices of most degree in the part leaves a largest part of l(k), for every k at once by
// adding the vertices back from the least degree (union-find); returns the k of the least price (in *price), the
// vertices by degree in co
static int dp_hubs(Dp *D, const int *v, int c, double *price) {
    int *dg = D->rk, *ord = D->co, *uf = D->uf, *cs = D->ch, *bk = D->lc, md = 0, L = 0, bk_ = 0;
    for (int i = 0; i < c; i++) {
        int u = v[i], d = 0;
        for (int j = D->off[u]; j < D->off[u + 1]; j++) d += D->in[D->adj[j]] == D->ist;
        dg[u] = d; if (d > md) md = d;
        D->loc[u] = -1;
        D->work += D->off[u + 1] - D->off[u];
    }
    for (int d = 0; d <= md + 1; d++) bk[d] = 0;
    for (int i = 0; i < c; i++) bk[md - dg[v[i]] + 1]++;
    for (int d = 0; d <= md; d++) bk[d + 1] += bk[d];
    for (int i = 0; i < c; i++) ord[bk[md - dg[v[i]]]++] = v[i];
    double bp = 1e300;
    for (int i = c - 1; i >= 1; i--) {   // ord[i] back; ord[0 .. i) removed
        int u = ord[i];
        D->loc[u] = i; uf[i] = i; cs[i] = 1;
        for (int j = D->off[u]; j < D->off[u + 1]; j++) {
            int w = D->adj[j];
            if (D->in[w] != D->ist || D->loc[w] < 0) continue;
            int a = uf_find(uf, i), b = uf_find(uf, D->loc[w]);
            if (a == b) continue;
            if (cs[a] < cs[b]) { int t = a; a = b; b = t; }
            uf[b] = a; cs[a] += cs[b];
        }
        int r = cs[uf_find(uf, i)];
        if (r > L) L = r;
        double p = dp_price(D, i, L, c);
        if (p < bp) { bp = p; bk_ = i; }
        D->work += D->off[u + 1] - D->off[u];
    }
    *price = bp;
    return bk_;
}

// a connected part v[0 .. c) (stamped `in`): its separator written first in v, its size returned. Candidates priced by
// size over what they take off the largest remaining part: the best cut vertex, and per round (TD_ROUNDS, BFS levels
// from a far vertex of a random start) the best level kept to its vertices with a neighbour in the next (levels within
// the noise share drawn at random) and the least separator of a band about the middle by a minimum cut; past the CPU
// deadline the best so far. Capped: returns c, the part unwound
static int dp_separator(Dp *D, int *v, int c) {
    if (c <= 2) return c;
    long vol = dp_vol(D, v, c);
    if (!dp_fits(D, vol)) return c;   // the cut vertex's DFS reads each list once
    int h = -1, hl = dp_cut_vertex(D, v, c, &h);
    double best = dp_price(D, 1, hl, c);
    int bst = 0;   // the best candidate's stamp in sepm; 0 the cut vertex
    for (int round = 0; round < D->rounds; round++) {
        dp_bfs(D, v[rng_below(&D->rng, c)], -1);
        if (D->capped) return c;
        int f = D->q[c - 1];
        dp_bfs(D, f, -1);
        if (D->capped) return c;
        int md = D->dist[D->q[c - 1]];
        if (md < 2) break;
        if (!dp_fits(D, vol)) return c;
        for (int d = 0; d <= md; d++) D->lc[d] = D->kc[d] = 0;
        for (int i = 0; i < c; i++) {
            int u = D->q[i], du = D->dist[u], up = 0;
            D->lc[du]++;
            for (int j = D->off[u]; j < D->off[u + 1] && !up; j++) {
                int w = D->adj[j];
                if (D->in[w] == D->ist && D->dist[w] == du + 1) up = 1;
            }
            D->kc[du] += up;
            D->work += D->off[u + 1] - D->off[u];
        }
        double lb = 1e300; int L = -1, ties = 0, below = D->lc[0];
        double *sc = D->sc;
        for (int d = 1; d < md; d++) {
            int above = c - below - D->lc[d], low = below + D->lc[d] - D->kc[d];
            sc[d] = dp_price(D, D->kc[d], low > above ? low : above, c);
            if (sc[d] < lb) lb = sc[d];
            below += D->lc[d];
        }
        for (int d = 1; d < md; d++)
            if (sc[d] <= lb * (1 + D->noise) && rng_below(&D->rng, ++ties) == 0) L = d;
        if (sc[L] < best) {
            best = sc[L]; bst = ++D->sepst;
            for (int i = 0; i < c; i++) {
                int u = v[i];
                if (D->dist[u] != L) continue;
                for (int j = D->off[u]; j < D->off[u + 1]; j++) {
                    int w = D->adj[j];
                    if (D->in[w] == D->ist && D->dist[w] == L + 1) { D->sepm[u] = bst; break; }
                }
            }
        }
        // bands about the middle: the levels holding the first and last share al of the vertices kept to either side,
        // for `bands` shares spread from narrow ends (an unbalanced least cut) to wide ones (a balanced cut)
        double u0 = rng_unit(&D->rng);
        int nb = c > D->big ? 1 : D->bands;   // one cut on the largest parts, so the first build ends in time
        for (int bnd = 0; bnd < nb && !dp_past(D); bnd++) {
            double al = 0.02 + 0.38 * (bnd + u0) / nb;
            int lo = 0, hi = md, cum = D->lc[0], fa = 0;
            while (lo + 1 <= md && cum + D->lc[lo + 1] <= al * c) cum += D->lc[++lo];
            for (cum = D->lc[md]; hi - 1 >= 0 && cum + D->lc[hi - 1] <= al * c; ) cum += D->lc[--hi];
            if (hi - lo < 2) continue;
            for (int i = 0; i < c; i++) { int du = D->dist[v[i]]; D->sd[v[i]] = du <= lo ? 0 : du >= hi ? 2 : 1; }
            int fk = dp_flow(D, v, c, &fa), fb = c - fa - fk;
            if (D->capped) return c;
            double fs = dp_price(D, fk, fa > fb ? fa : fb, c);
            if (fk >= 1 && fs < best) {
                best = fs; bst = ++D->sepst;
                for (int i = 0; i < c; i++) if (D->fsep[v[i]] == D->fst) D->sepm[v[i]] = bst;
            }
        }
    }
    double hp;
    int hk = 0;
    if (!dp_past(D)) {
        if (!dp_fits(D, 2 * vol)) return c;   // each list read at most twice
        hk = dp_hubs(D, v, c, &hp);
    }
    if (hk >= 1 && hp < best) {
        best = hp; bst = ++D->sepst;
        for (int i = 0; i < hk; i++) D->sepm[D->co[i]] = bst;
    }
    if (bst == 0) {   // the cut vertex alone
        for (int i = 0; i < c; i++) if (v[i] == h) { v[i] = v[0]; v[0] = h; break; }
        return 1;
    }
    int k = 0;
    for (int i = 0; i < c; i++) { int u = v[i]; if (D->sepm[u] == bst) { v[i] = v[k]; v[k++] = u; } }
    return k;
}

// past the budget: a DFS tree of the stamped part from r under p (its other edges join a vertex and an ancestor), written
// to tpre from np in visiting order; returns the new np
static int dp_dfs(Dp *D, int r, int p, int np) {
    int st = ++D->sst, sp = 0, *stk = D->q, *it = D->ait;
    D->seen[r] = st; D->tpar[r] = p; D->tpre[np++] = r; it[r] = D->off[r]; stk[sp++] = r;
    while (sp) {
        int u = stk[sp - 1];
        if (it[u] == D->off[u + 1]) { sp--; continue; }
        if (!dp_fits(D, 1)) return np;
        int w = D->adj[it[u]++];
        D->work++;
        if (D->in[w] != D->ist || D->seen[w] == st) continue;
        D->seen[w] = st; D->tpar[w] = u; D->tpre[np++] = w; it[w] = D->off[w]; stk[sp++] = w;
    }
    return np;
}

// the least depth of the connected vertex set S (bits of the part's local indices): 1 + the least over its vertices v of
// the deepest part of S - v; memo in ex, the vertex in ea (capped: 64, nothing memoised)
static int dp_ex(Dp *D, uint32_t S) {
    if (D->ex[S]) return D->ex[S];
    int best = 64, arg = __builtin_ctz(S);
    if (S & (S - 1)) {
        for (uint32_t f = S; f; f &= f - 1) {
            if (!dp_fits(D, 4)) return 64;
            D->work += 4;   // v's count, taken before its parts' (nothing reads it between)
            int v = __builtin_ctz(f), worst = 0;
            uint32_t R = S & ~(1u << v);
            while (R && 1 + worst < best) {
                uint32_t c = R & -R, fr = c;
                while (fr) { int u = __builtin_ctz(fr); fr &= fr - 1; uint32_t g = D->enb[u] & R & ~c; c |= g; fr |= g; }
                R &= ~c;
                int t = dp_ex(D, c);
                if (D->capped) return 64;
                if (t > worst) worst = t;
            }
            if (1 + worst < best) { best = 1 + worst; arg = v; }
        }
    } else best = 1;
    D->ex[S] = best; D->ea[S] = arg;
    return best;
}

// a connected part v[0 .. c) of at most 20 vertices (stamped `in`, tpar[v[0]] its parent) solved exactly: tpar per vertex,
// the vertices written to tpre from np with each after its ancestors; returns the new np
static int dp_exact(Dp *D, const int *v, int c, int np) {
    for (int i = 0; i < c; i++) D->loc[v[i]] = i;
    for (int i = 0; i < c; i++) {
        uint32_t b = 0;
        if (!dp_fits(D, D->off[v[i] + 1] - D->off[v[i]])) return np;
        for (int j = D->off[v[i]]; j < D->off[v[i] + 1]; j++) { int w = D->adj[j]; if (D->in[w] == D->ist) b |= 1u << D->loc[w]; }
        D->enb[i] = b;
        D->work += D->off[v[i] + 1] - D->off[v[i]];
    }
    memset(D->ex, 0, (size_t)1 << c);
    uint32_t stk[64]; int spar[64], sp = 0;
    stk[sp] = (c == 32 ? 0xffffffffu : (1u << c) - 1); spar[sp++] = D->tpar[v[0]];
    while (sp) {
        sp--;
        uint32_t S = stk[sp]; int pa = spar[sp];
        while (S) {   // each part of S under pa
            uint32_t cc = S & -S, fr = cc;
            while (fr) { int u = __builtin_ctz(fr); fr &= fr - 1; uint32_t g = D->enb[u] & S & ~cc; cc |= g; fr |= g; }
            S &= ~cc;
            dp_ex(D, cc);
            if (D->capped) return np;
            int a = D->ea[cc], u = v[a];
            D->tpar[u] = pa; D->tpre[np++] = u;
            if (cc & ~(1u << a)) { stk[sp] = cc & ~(1u << a); spar[sp++] = u; }
        }
    }
    return np;
}

// the rebuilt forest tpre[0 .. k) under p of depth pl <- the elimination tree of its reverse preorder (Liu's union-find:
// each vertex's parent the first later one adjacent to its subtree), each parent then an ancestor in the old forest, so
// no deeper: a separator vertex no part below needs leaves that part's path. Returns the deepest level (capped: pl)
static int dp_liu(Dp *D, int k, int p, int pl) {
    int *rk = D->rk, *uf = D->uf, *co = D->co, *ch = D->ch, *st = D->q, deepest = pl;
    for (int i = 0; i < k; i++) rk[D->tpre[i]] = k - 1 - i;   // the elimination order: leaves first
    for (int i = 0; i < k; i++) { uf[i] = i; co[i] = 0; }
    co[k] = 0;
    for (int j = 0; j < k; j++) {   // in elimination order: the vertex of rank j
        int v = D->tpre[k - 1 - j];
        if (!dp_fits(D, D->off[v + 1] - D->off[v])) return pl;
        D->tpar[v] = p;
        for (int a = D->off[v]; a < D->off[v + 1]; a++) {
            int u = D->adj[a];
            if (D->in2[u] != D->ist2 || rk[u] >= j) continue;
            int r = uf_find(uf, rk[u]);
            if (r != j) { uf[r] = j; D->tpar[D->tpre[k - 1 - r]] = v; }
        }
        D->work += D->off[v + 1] - D->off[v];
    }
    if (!dp_fits(D, 3L * k)) return pl;
    int nr = 0;
    for (int i = 0; i < k; i++) { int v = D->tpre[i]; if (D->tpar[v] == p) nr++; else co[rk[D->tpar[v]] + 1]++; }
    for (int i = 0; i < k; i++) co[i + 1] += co[i];
    int *fill = D->uf;
    for (int i = 0; i < k; i++) fill[i] = co[i];
    int t = 0;
    for (int i = k - 1; i >= 0; i--) {   // children lists by rank; the roots on the stack
        int v = D->tpre[i];
        if (D->tpar[v] == p) st[t++] = v; else ch[fill[rk[D->tpar[v]]]++] = v;
    }
    (void)nr;
    int np = 0;
    for (int i = 0; i < t; i++) D->tlev[st[i]] = pl + 1;
    while (t) {
        int v = st[--t];
        D->tpre[np++] = v;
        if (D->tlev[v] > deepest) deepest = D->tlev[v];
        for (int i = co[rk[v]]; i < co[rk[v] + 1]; i++) { D->tlev[ch[i]] = D->tlev[v] + 1; st[t++] = ch[i]; }
    }
    for (int i = k - 1; i >= 0; i--) {   // sizes from the leaves up
        int v = D->tpre[i]; D->tsz[v] = 1;
        for (int j = co[rk[v]]; j < co[rk[v] + 1]; j++) D->tsz[v] += D->tsz[ch[j]];
    }
    D->work += 3 * k;
    return deepest;
}

// pendant pieces of a connected part v[0 .. c): of a DFS from a vertex of most degree, the maximal subtrees a cut vertex
// cuts off of at most TDP_PIECE of the part. v <- the rest, then the pieces (each contiguous); the pieces' roots in lc,
// their sizes in as, their cut vertices in am; returns the count, *core the rest's size
static int dp_pieces(Dp *D, int *v, int c, int *core) {
    int r = 0;
    for (int i = 1; i < c; i++) if (D->off[v[i] + 1] - D->off[v[i]] > D->off[v[r] + 1] - D->off[v[r]]) r = i;
    int st = ++D->sst, sp = 0, t = 0, *disc = D->dist, *low = D->ad, *sub = D->as, *pa = D->am, *it = D->ait;
    int *stk = D->q, *ord = D->kc, *mark = D->sd, *roots = D->lc;
    r = v[r];
    D->seen[r] = st; disc[r] = low[r] = t; ord[t++] = r; sub[r] = 1; pa[r] = -1; it[r] = D->off[r]; stk[sp++] = r;
    while (sp) {
        int u = stk[sp - 1];
        if (it[u] < D->off[u + 1]) {
            int w = D->adj[it[u]++];
            if (D->in[w] != D->ist) continue;
            if (D->seen[w] != st) {
                D->seen[w] = st; disc[w] = low[w] = t; ord[t++] = w; sub[w] = 1; pa[w] = u; it[w] = D->off[w]; stk[sp++] = w;
            } else if (disc[w] < low[u]) low[u] = disc[w];
            continue;
        }
        D->work += D->off[u + 1] - D->off[u];
        if (--sp == 0) break;
        int p = stk[sp - 1];
        sub[p] += sub[u];
        if (low[u] < low[p]) low[p] = low[u];
    }
    int lim = (int)(TDP_PIECE * c), np = 0, k = 0;
    mark[r] = -1;
    for (int i = 1; i < c; i++) {   // in preorder: a piece's vertices follow its root
        int u = ord[i], p = pa[u];
        if (mark[p] >= 0) mark[u] = mark[p];
        else if (low[u] >= disc[p] && sub[u] <= lim) { mark[u] = np; roots[np++] = u; }
        else mark[u] = -1;
    }
    if (!np) return 0;
    for (int i = 0; i < c; i++) if (mark[ord[i]] < 0) v[k++] = ord[i];
    *core = k;
    for (int i = 0; i < c; i++) if (mark[ord[i]] >= 0) v[k++] = ord[i];
    return np;
}

// a forest on set[0 .. k) under parent p of depth pl, by nested dissection: tpar, tsz, tlev per vertex, tpre its
// preorder; returns its deepest level. A connected part's pendant pieces are built after the rest, so the elimination
// tree hangs each under its cut vertex rather than putting the cut vertex above the rest. A part that would start
// below level lim, or past the CPU deadline when lim < n (a region's), stops the build, which returns lim + 1 (the
// elimination tree could still be shallower); so does a step refused at the slice's end (capped)
static int dp_build(Dp *D, const int *set, int k, int p, int pl, int lim) {
    int *buf = D->buf, *job = D->job, nj = 0, np = 0;
    memcpy(buf, set, sizeof(int) * k);
    D->ist2++;
    for (int i = 0; i < k; i++) D->in2[set[i]] = D->ist2;
    job[0] = 0; job[1] = k; job[2] = p; job[3] = pl; job[4] = 0; nj = 1;
    while (nj) {
        if (D->capped) return lim + 1;
        nj--;
        int s = job[5 * nj], c = job[5 * nj + 1], jp = job[5 * nj + 2], jl = job[5 * nj + 3], conn = job[5 * nj + 4];
        int *v = buf + s;
        D->ist++;
        for (int i = 0; i < c; i++) D->in[v[i]] = D->ist;
        if (!conn) {   // split into parts, each a job (the last first, so they come off in order)
            int st0 = D->sst + 1, t = 0;
            int *tmp = D->tpre + np;   // free room past the preorder written so far
            for (int i = 0; i < c; i++) {
                int u = v[i];
                if (D->seen[u] >= st0 && D->seen[u] <= D->sst) continue;
                int b = dp_bfs(D, u, -1);
                if (D->capped) return lim + 1;
                memcpy(tmp + t, D->q, sizeof(int) * b);
                job[5 * nj] = s + t; job[5 * nj + 1] = b; job[5 * nj + 2] = jp; job[5 * nj + 3] = jl; job[5 * nj + 4] = 1; nj++;
                t += b;
            }
            memcpy(v, tmp, sizeof(int) * c);
            continue;
        }
        if (jl >= lim) return lim + 1;
        if (c <= D->exact) { D->tpar[v[0]] = jp; np = dp_exact(D, v, c, np); continue; }
        if (lim < D->n && dp_past(D)) return lim + 1;   // a region's rebuild past the CPU deadline is dropped
        if (dp_late(D)) { np = dp_dfs(D, v[0], jp, np); continue; }
        if (D->piece && !dp_fits(D, dp_vol(D, v, c))) return lim + 1;   // the pieces' DFS reads each list once
        int core, pn = D->piece ? dp_pieces(D, v, c, &core) : 0;
        if (pn) {   // the pieces' jobs below the rest's, so they come off after the rest's whole build
            for (int j = 0, at = s + core; j < pn; j++) {
                int u = D->lc[j];
                job[5 * nj] = at; job[5 * nj + 1] = D->as[u]; job[5 * nj + 2] = D->am[u]; job[5 * nj + 3] = jl; job[5 * nj + 4] = 1; nj++;
                at += D->as[u];
            }
            job[5 * nj] = s; job[5 * nj + 1] = core; job[5 * nj + 2] = jp; job[5 * nj + 3] = jl; job[5 * nj + 4] = 1; nj++;
            continue;
        }
        int m = dp_separator(D, v, c), last = jp;
        if (D->capped) return lim + 1;
        for (int i = 0; i < m; i++) {
            int u = v[i];
            D->tpar[u] = last; D->tsz[u] = c - i; D->tlev[u] = jl + 1 + i;
            D->tpre[np++] = u;
            last = u;
        }
        if (c > m) { job[5 * nj] = s + m; job[5 * nj + 1] = c - m; job[5 * nj + 2] = last; job[5 * nj + 3] = jl + m; job[5 * nj + 4] = 0; nj++; }
    }
    return dp_liu(D, k, p, pl);
}

// the forest <- the rebuild of the range [p0, p0 + k) of the preorder
static void dp_splice(Dp *D, int p0, int k) {
    for (int i = 0; i < k; i++) {
        int u = D->pre[p0 + i];
        D->cnt[D->lev[u]]--;
    }
    for (int i = 0; i < k; i++) {
        int u = D->tpre[i];
        D->par[u] = D->tpar[u]; D->sz[u] = D->tsz[u]; D->lev[u] = D->tlev[u];
        D->cnt[D->lev[u]]++;
        D->pre[p0 + i] = u; D->pos[u] = p0 + i;
    }
    while (D->h < D->n && D->cnt[D->h + 1]) D->h++;
    while (D->h > 0 && !D->cnt[D->h]) D->h--;
    D->dirty = 1;
}

static void dp_check(Dp *D) {
    if (D->h < D->bh) { D->bh = D->h; memcpy(D->bpar, D->par, sizeof(int) * D->n); D->improved++; }
}

// the forest <- parents x: preorder, sizes and depths from it
static void dp_from(Dp *D, const int *x) {
    int n = D->n, *co = D->buf, *ch = D->job, *st = D->q, k = 0;   // children's offsets and lists, a stack
    memset(co, 0, sizeof(int) * (n + 1));
    for (int v = 0; v < n; v++) if (x[v] >= 0) co[x[v] + 1]++;
    for (int v = 0; v < n; v++) co[v + 1] += co[v];
    int *fill = D->dist;
    for (int v = 0; v < n; v++) fill[v] = co[v];
    for (int v = 0; v < n; v++) if (x[v] >= 0) ch[fill[x[v]]++] = v;
    memset(D->cnt, 0, sizeof(int) * (n + 2));
    for (int r = 0; r < n; r++) {
        if (x[r] >= 0) continue;
        int t = 0; st[t++] = r; D->lev[r] = 1;
        while (t) {
            int v = st[--t];
            D->par[v] = x[v]; D->pre[k] = v; D->pos[v] = k++; D->cnt[D->lev[v]]++;
            for (int i = co[v]; i < co[v + 1]; i++) { D->lev[ch[i]] = D->lev[v] + 1; st[t++] = ch[i]; }
        }
    }
    for (int i = n - 1; i >= 0; i--) {   // sizes from the leaves up
        int v = D->pre[i]; D->sz[v] = 1;
        for (int j = co[v]; j < co[v + 1]; j++) D->sz[v] += D->sz[ch[j]];
    }
    D->h = 0;
    for (int v = 0; v < n; v++) if (D->lev[v] > D->h) D->h = D->lev[v];
    D->dirty = 1;
    D->work += 2 * n;
}

// the degeneracy: the largest least degree met when removing a least-degree vertex at a time
static int dp_degeneracy(Dp *D) {
    int n = D->n, lb = 0, md = 0, *dg = D->tsz, *bh = D->buf, *bn = D->job, *bp = D->q, *out = D->tlev;
    for (int d = 0; d <= n; d++) bh[d] = -1;
    for (int v = 0; v < n; v++) {
        dg[v] = D->off[v + 1] - D->off[v]; out[v] = 0;
        bp[v] = -1; bn[v] = bh[dg[v]]; if (bh[dg[v]] >= 0) bp[bh[dg[v]]] = v; bh[dg[v]] = v;
    }
    for (int r = 0; r < n; r++) {
        while (bh[md] < 0) md++;
        int v = bh[md];
        if (md > lb) lb = md;
        bh[md] = bn[v]; if (bn[v] >= 0) bp[bn[v]] = -1;
        out[v] = 1;
        for (int i = D->off[v]; i < D->off[v + 1]; i++) {
            int u = D->adj[i];
            if (out[u]) continue;
            if (bp[u] >= 0) bn[bp[u]] = bn[u]; else bh[dg[u]] = bn[u];
            if (bn[u] >= 0) bp[bn[u]] = bp[u];
            dg[u]--;
            bp[u] = -1; bn[u] = bh[dg[u]]; if (bh[dg[u]] >= 0) bp[bh[dg[u]]] = u; bh[dg[u]] = u;
            if (dg[u] < md) md = dg[u];
        }
    }
    D->work += n + D->off[n];
    return lb;
}

// a walk's room for n vertices (its separators also serve treewidth.c on smaller graphs)
static Dp *dp_open(int n, const int *off, const int *adj, uint64_t seed, int rounds, int exact, double noise, double gamma,
                   int bands, int big) {
    Dp *D = calloc(1, sizeof(Dp));
    D->gamma = gamma; D->bands = bands < 1 ? 1 : bands; D->big = big;
    D->n = n; D->off = off; D->adj = adj; D->rounds = rounds < 1 ? 1 : rounds; D->noise = noise;
    D->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&D->rng);
    D->par = malloc(sizeof(int) * n); D->pre = malloc(sizeof(int) * n); D->pos = malloc(sizeof(int) * n);
    D->sz = malloc(sizeof(int) * n); D->lev = malloc(sizeof(int) * n); D->cnt = calloc(n + 2, sizeof(int));
    D->bpar = malloc(sizeof(int) * n); D->tpar = malloc(sizeof(int) * n); D->tsz = malloc(sizeof(int) * n);
    D->tlev = malloc(sizeof(int) * n); D->tpre = malloc(sizeof(int) * 2 * n); D->buf = malloc(sizeof(int) * (n + 1));
    D->job = malloc(sizeof(int) * 5 * (n + 1)); D->q = malloc(sizeof(int) * n); D->dist = malloc(sizeof(int) * n);
    D->in = calloc(n, sizeof(int)); D->seen = calloc(n, sizeof(int)); D->lc = malloc(sizeof(int) * (n + 1));
    D->kc = malloc(sizeof(int) * (n + 1)); D->deep = malloc(sizeof(int) * n);
    D->mid = malloc(sizeof(int) * n); D->sepm = calloc(n, sizeof(int)); D->fsep = calloc(n, sizeof(int)); D->sd = malloc(sizeof(int) * n); D->sc = malloc(sizeof(double) * (n + 1));
    D->ad = malloc(sizeof(int) * n); D->as = malloc(sizeof(int) * n); D->am = malloc(sizeof(int) * n);
    D->ax = malloc(sizeof(int) * n); D->ait = malloc(sizeof(int) * n);
    D->rk = malloc(sizeof(int) * n); D->uf = malloc(sizeof(int) * (n + 1)); D->co = malloc(sizeof(int) * (n + 1));
    D->ch = malloc(sizeof(int) * n); D->in2 = calloc(n, sizeof(int)); D->loc = malloc(sizeof(int) * n);
    D->exact = exact < 0 ? 0 : exact > 20 ? 20 : exact;
    D->ex = malloc((size_t)1 << D->exact); D->ea = malloc((size_t)1 << D->exact);
    D->cend = LONG_MAX;
    return D;
}

// the forest <- the first build of the whole graph under fresh draws; it starts the walk anew
static void dp_start(Dp *D) {
    int n = D->n;
    long w0 = D->work;
    int *all = D->deep;
    for (int v = 0; v < n; v++) all[v] = v;
    rng_shuffle(&D->rng, all, n);
    D->piece = 1;
    dp_build(D, all, n, -1, 0, n);
    if (D->capped) return;   // the forest as it was
    memset(D->cnt, 0, sizeof(int) * (n + 2));
    for (int i = 0; i < n; i++) {
        int u = D->tpre[i];
        D->par[u] = D->tpar[u]; D->sz[u] = D->tsz[u]; D->lev[u] = D->tlev[u];
        D->pre[i] = u; D->pos[u] = i; D->cnt[D->lev[u]]++;
    }
    D->h = 0;
    for (int v = 0; v < n; v++) if (D->lev[v] > D->h) D->h = D->lev[v];
    D->dirty = 1;
    D->eb = D->work - w0; D->ew0 = D->ewf = D->work; D->eh = D->h;
}

// a walk from the forest of parents x, or from the first build when x is NULL
void *pfa_tdp_new(int n, const int *off, const int *adj, uint64_t seed, int rmin, int rounds, int exact, double noise,
                  double gamma, int bands, double cpu_end, long wcap, const int *x) {
    Dp *D = dp_open(n, off, adj, seed, rounds, exact, noise, gamma, bands, n);   // every part gets all its cuts
    D->rmin = rmin < 2 ? 2 : rmin;
    D->cpu_end = cpu_end; D->wcap = wcap;
    D->lb = dp_degeneracy(D) + 1;
    if (n == 0) D->lb = 0;
    if (x) dp_from(D, x);
    else { D->fresh = 1; dp_start(D); }
    D->bh = n + 1;
    dp_check(D);
    return D;
}

static void dp_free(Dp *D) {
    free(D->par); free(D->pre); free(D->pos); free(D->sz); free(D->lev); free(D->cnt); free(D->bpar); free(D->tpar);
    free(D->tsz); free(D->tlev); free(D->tpre); free(D->buf); free(D->job); free(D->q); free(D->dist); free(D->in);
    free(D->seen); free(D->lc); free(D->kc); free(D->deep); free(D->mid); free(D->sepm); free(D->fsep); free(D->sd); wflow_free(&D->F);
    free(D->sc); free(D->ad); free(D->as); free(D->am); free(D->ax); free(D->ait);
    free(D->rk); free(D->uf); free(D->co); free(D->ch); free(D->in2); free(D->loc); free(D->ex); free(D->ea); free(D->ha);
    free(D);
}

void pfa_tdp_free(void *h) { dp_free(h); }

long pfa_tdp_work(void *h) { return ((Dp *)h)->work; }

// books: kicks, accepted, new bests, work, the lower bound
void pfa_tdp_books(void *h, int64_t *out) {
    Dp *D = h;
    out[0] = D->kicks; out[1] = D->accepted; out[2] = D->improved; out[3] = D->work; out[4] = D->lb;
}

long pfa_tdp_best(void *h, int *out) {
    Dp *D = h;
    memcpy(out, D->bpar, sizeof(int) * D->n);
    return D->bh;
}

// the Hall move on the root path of x: of a segment P of it (b down to a's parent) and a's subtree T0, a maximum
// matching of P into its neighbours in T0 (Kuhn's augmenting paths) leaves P2, the P vertices alternating paths reach
// from the unmatched ones, with fewer neighbours M in T0 than themselves (M and P - P2 a least vertex cover of the P-T0
// edges). b's subtree is rebuilt as the elimination tree of the order M, P - P2, P2, the rest by preorder: P2 leaves
// T0's path and M joins the top, so the path through T0 shortens by |P2| - |M|. Spliced back when no deeper
static void dp_hall(Dp *D, int x) {
    int *path = D->kc, L = D->lev[x];
    if (!dp_fits(D, L)) return;
    for (int u = x, i = L - 1; i >= 0; i--, u = D->par[u]) path[i] = u;
    D->work += L;
    if (L < 2) return;
    int ia = 1 + rng_below(&D->rng, L - 1);   // a = path[ia], P = path[ib .. ia), its length uniform or log-uniform in [1, ia]
    int ib = ia - (rng_below(&D->rng, 2) ? 1 + rng_below(&D->rng, ia) : (int)exp(rng_unit(&D->rng) * log(ia + 1.0)));
    if (ib < 0) ib = 0;
    if (ib >= ia) ib = ia - 1;
    int k = ia - ib, *P = path + ib, a = path[ia], lo = D->pos[a], hi = lo + D->sz[a];
    int *lofs = D->ad, *mL = D->as, *mR = D->am, *stk = D->ax, *it = D->ait, *via = D->sd, *rv = D->lc, *rl = D->dist;
    int st = ++D->ist, nr = 0, ne = 0;
    for (int j = 0; j < k; j++) {   // P's edges into T0, T0's ends numbered as met
        int u = P[j];
        if (!dp_fits(D, D->off[u + 1] - D->off[u])) return;
        lofs[j] = ne;
        if (ne + D->off[u + 1] - D->off[u] > D->hcap) { D->hcap = 2 * (ne + D->off[u + 1] - D->off[u]); D->ha = realloc(D->ha, sizeof(int) * D->hcap); }
        for (int e = D->off[u]; e < D->off[u + 1]; e++) {
            int w = D->adj[e];
            if (D->pos[w] < lo || D->pos[w] >= hi) continue;
            if (D->in[w] != st) { D->in[w] = st; D->mid[w] = nr; rv[nr] = w; mR[nr++] = -1; }
            D->ha[ne++] = D->mid[w];
        }
        D->work += D->off[u + 1] - D->off[u];
    }
    lofs[k] = ne;
    int un = 0;
    for (int j = 0; j < k; j++) {   // greedy, then rounds of augmenting paths until none
        mL[j] = -1;
        for (int e = lofs[j]; e < lofs[j + 1]; e++) if (mR[D->ha[e]] < 0) { mL[j] = D->ha[e]; mR[D->ha[e]] = j; break; }
    }
    for (int found = 1; found; ) {   // a round reads each edge at most once
        if (!dp_fits(D, ne)) return;
        int vs = ++D->sst;
        found = 0;
        for (int j = 0; j < k; j++) {
            if (mL[j] >= 0) continue;
            int sp = 1;
            stk[0] = j; it[j] = lofs[j];
            while (sp) {
                int u = stk[sp - 1];
                if (it[u] == lofs[u + 1]) { sp--; continue; }
                int r = D->ha[it[u]++];
                D->work++;
                if (D->seen[rv[r]] == vs) continue;
                D->seen[rv[r]] = vs; via[sp - 1] = r;
                if (mR[r] < 0) {
                    for (int i = sp - 1; i >= 0; i--) { mR[via[i]] = stk[i]; mL[stk[i]] = via[i]; }
                    found++; break;
                }
                stk[sp++] = mR[r]; it[mR[r]] = lofs[mR[r]];
            }
        }
    }
    int t = 0, vs = ++D->sst;
    for (int j = 0; j < k; j++) { rl[j] = mL[j] < 0; if (rl[j]) { stk[t++] = j; un++; } }
    if (!un) return;
    int sM = ++D->sepst, s1 = ++D->sepst, s2 = ++D->sepst;
    while (t) {   // alternating paths from the unmatched
        int u = stk[--t];
        for (int e = lofs[u]; e < lofs[u + 1]; e++) {
            int r = D->ha[e];
            if (D->seen[rv[r]] == vs) continue;
            D->seen[rv[r]] = vs; D->sepm[rv[r]] = sM;
            if (!rl[mR[r]]) { rl[mR[r]] = 1; stk[t++] = mR[r]; }
        }
    }
    for (int j = 0; j < k; j++) D->sepm[P[j]] = rl[j] ? s2 : s1;
    int b = P[0], p0 = D->pos[b], K = D->sz[b], m = 0;
    if (!dp_fits(D, 2L * K)) return;
    D->ist2++;
    for (int i = 0; i < K; i++) D->in2[D->pre[p0 + i]] = D->ist2;
    for (int i = 0; i < K; i++) if (D->sepm[D->pre[p0 + i]] == sM) D->tpre[m++] = D->pre[p0 + i];
    for (int j = 0; j < k; j++) if (!rl[j]) D->tpre[m++] = P[j];
    for (int j = 0; j < k; j++) if (rl[j]) D->tpre[m++] = P[j];
    for (int i = 0; i < K; i++) { int u = D->pre[p0 + i], s = D->sepm[u]; if (s != sM && s != s1 && s != s2) D->tpre[m++] = u; }
    D->work += 2 * K;
    int p = D->par[b], d = dp_liu(D, K, p, p >= 0 ? D->lev[p] : 0);
    if (D->capped) return;
    if (d <= D->h) { dp_splice(D, p0, K); D->accepted++; dp_check(D); }
}

// moves until `left` more counted work, the depth at the lower bound or the budget: a Hall move while the Hall moves
// have spent at most half the walk's work, else a region move. A walk from its own build whose depth has not fallen for
// twice the work its last fall and its build took starts again from a fresh first build; returns the best depth. No
// step past the run's end (common.c's cap): a move that would pass it is dropped and the slice returns
long pfa_tdp_slice(void *h, long left) {
    Dp *D = h;
    int n = D->n;
    long until = D->work + (left > 0 ? left : 1), wk0 = D->work;
    D->cend = cap_open(D->work); D->capped = 0;
    while (D->work < until && D->bh > D->lb && !dp_late(D)) {
        if (D->h < D->eh) { D->eh = D->h; D->ewf = D->work; }
        if (D->fresh && D->work - D->ewf > 2 * (D->ewf - D->ew0 + D->eb)) {
            dp_start(D);
            if (D->capped) break;
            dp_check(D);
            continue;
        }
        if (D->dirty) {
            if (!dp_fits(D, n)) break;
            D->nd = 0;
            for (int v = 0; v < n; v++) if (D->lev[v] == D->h) D->deep[D->nd++] = v;
            D->dirty = 0; D->work += n;
        }
        int x = D->deep[rng_below(&D->rng, D->nd)];
        D->kicks++;
        if (2 * D->hwork <= D->work) {
            long w0 = D->work;
            dp_hall(D, x);
            D->hwork += D->work - w0;
            if (D->capped) break;
            continue;
        }
        double R = D->rmin * exp(rng_unit(&D->rng) * log((double)n / D->rmin + 1.0));   // log-uniform in [rmin, n]
        int a = x;
        while (D->par[a] >= 0 && D->sz[D->par[a]] <= R) a = D->par[a];
        if (D->sz[a] < 2) continue;
        int p = D->par[a], pl = p >= 0 ? D->lev[p] : 0, p0 = D->pos[a], k = D->sz[a];
        D->piece = k > TDP_BIGREGION || rng_below(&D->rng, 2);
        int d = dp_build(D, D->pre + p0, k, p, pl, D->h);
        if (D->capped) break;
        if (d <= D->h) {
            dp_splice(D, p0, k);
            D->accepted++;
            dp_check(D);
        }
    }
    cap_close(D->work - wk0);
    D->cend = LONG_MAX; D->capped = 0;
    return D->bh;
}

// the forest <- parents x when its depth w is below the walk's best; returns whether taken
int pfa_tdp_take(void *h, const int *x, long w) {
    Dp *D = h;
    if (w >= D->bh) return 0;
    dp_from(D, x);
    dp_check(D);
    return 1;
}

// the depth of the forest of parents x when every edge joins a vertex and an ancestor; -1 when not a forest, -2 when an
// edge does not
long pfa_tdp_check(int n, const int *off, const int *adj, const int *x) {
    int *co = calloc(n + 1, sizeof(int)), *ch = malloc(sizeof(int) * (n + 1)), *st = malloc(sizeof(int) * (n + 1));
    int *pos = malloc(sizeof(int) * (n + 1)), *sz = malloc(sizeof(int) * (n + 1)), *lev = malloc(sizeof(int) * (n + 1));
    int *pre = malloc(sizeof(int) * (n + 1)), k = 0;
    long res = 0;
    for (int v = 0; v < n; v++) { if (x[v] < -1 || x[v] >= n) { res = -1; goto done; } if (x[v] >= 0) co[x[v] + 1]++; }
    for (int v = 0; v < n; v++) co[v + 1] += co[v];
    for (int v = 0; v < n; v++) st[v] = co[v];
    for (int v = 0; v < n; v++) if (x[v] >= 0) ch[st[x[v]]++] = v;
    for (int r = 0; r < n; r++) {
        if (x[r] >= 0) continue;
        int t = 0; st[t++] = r; lev[r] = 1;
        while (t) {
            int v = st[--t];
            pre[k] = v; pos[v] = k++;
            if (lev[v] > res) res = lev[v];
            for (int i = co[v]; i < co[v + 1]; i++) { lev[ch[i]] = lev[v] + 1; st[t++] = ch[i]; }
        }
    }
    if (k < n) { res = -1; goto done; }   // a cycle of parents
    for (int i = n - 1; i >= 0; i--) {
        int v = pre[i]; sz[v] = 1;
        for (int j = co[v]; j < co[v + 1]; j++) sz[v] += sz[ch[j]];
    }
    for (int v = 0; v < n; v++)
        for (int i = off[v]; i < off[v + 1]; i++) {
            int u = adj[i], a = lev[u] < lev[v] ? u : v, b = a == u ? v : u;
            if (u == v || pos[b] < pos[a] || pos[b] >= pos[a] + sz[a]) { res = -2; goto done; }
        }
done:
    free(co); free(ch); free(st); free(pos); free(sz); free(lev); free(pre);
    return res;
}

// The kernel's neighbour sets: open addressing with linear probing (KS_EMPTY, KS_DUMMY a removed member), a table
// at half fill rebuilt at four times its members. The kernel reads a set's members in no order but its two members'
// sorted, so its result does not depend on the tables.
typedef struct { long at; int mask, fill, used; } Ks;   // at: the table's place in the pool, -1 untouched
typedef struct { int *pool; long np, cap; Ks *s; } Kp;
#define KS_EMPTY (-1)
#define KS_DUMMY (-2)

static long ks_alloc(Kp *P, long size) {
    if (P->np + size > P->cap) {
        while (P->np + size > P->cap) P->cap *= 2;
        P->pool = realloc(P->pool, sizeof(int) * P->cap);
    }
    long at = P->np;
    P->np += size;
    for (long i = 0; i < size; i++) P->pool[at + i] = KS_EMPTY;
    return at;
}

static inline size_t ks_slot(int x, size_t mask) { return ((size_t)(unsigned)x * 2654435761u) & mask; }

static void ks_resize(Kp *P, Ks *s) {
    long size = 8, old = s->at, om = s->mask;
    while (size <= 4L * s->used) size <<= 1;
    long at = ks_alloc(P, size);
    int *t = P->pool + at;
    for (long i = 0; i <= om; i++) {
        int x = P->pool[old + i];
        if (x < 0) continue;
        size_t j = ks_slot(x, size - 1);
        while (t[j] != KS_EMPTY) j = (j + 1) & (size - 1);
        t[j] = x;
    }
    s->at = at; s->mask = (int)(size - 1); s->fill = s->used;
}

static void ks_add(Kp *P, Ks *s, int x) {
    size_t mask = s->mask, j = ks_slot(x, mask);
    int *t = P->pool + s->at;
    long free = -1;
    for (; t[j] != KS_EMPTY; j = (j + 1) & mask) {
        if (t[j] == x) return;
        if (t[j] == KS_DUMMY && free < 0) free = (long)j;
    }
    if (free >= 0) t[free] = x;
    else { t[j] = x; s->fill++; }
    s->used++;
    if (2 * s->fill >= s->mask + 1) ks_resize(P, s);
}

static void ks_discard(Kp *P, Ks *s, int x) {
    size_t mask = s->mask, j = ks_slot(x, mask);
    int *t = P->pool + s->at;
    for (; t[j] != KS_EMPTY; j = (j + 1) & mask)
        if (t[j] == x) { t[j] = KS_DUMMY; s->used--; return; }
}

// v's set, built from its row of adj on first use
static Ks *ks_of(Kp *P, const int *off, const int *adj, int v) {
    Ks *s = &P->s[v];
    if (s->at < 0) {
        s->at = ks_alloc(P, 8); s->mask = 7; s->fill = s->used = 0;
        for (int i = off[v]; i < off[v + 1]; i++) ks_add(P, s, adj[i]);
    }
    return s;
}

// the two members of a set of two, the smaller first
static void ks_two(Kp *P, Ks *s, int *a, int *b) {
    int *t = P->pool + s->at, k = 0, m[2];
    for (int i = 0; k < 2; i++) if (t[i] >= 0) m[k++] = t[i];
    *a = m[0] < m[1] ? m[0] : m[1]; *b = m[0] < m[1] ? m[1] : m[0];
}

// treedepth()'s kernel, to its fixpoint (the vertices of degree 1 or 2 on a stack, by index, popped from the end; a
// degree-2 vertex's chain walked first toward its smaller neighbour, its two tips pushed in that order): a leaf peeled
// while its tree keeps a vertex, a chain of degree-2 vertices between two others taken out and its ends joined (an edge
// already there lowers both degrees), a cycle of degree-2 vertices kept.
// out[v] = 1 for the vertices taken out; ke gets the kernel's edges (each once, at most off[n] ints). Returns the number
// of kernel edges, -1 when no vertex is out.
long pfa_td_kernel(int n, const int *off, const int *adj, unsigned char *out, int *ke) {
    Kp P = {malloc(sizeof(int) * 1024), 0, 1024, malloc(sizeof(Ks) * (n + 1))};
    unsigned char *cyc = calloc(n + 1, 1);
    long sc = 1024, sp = 0, cc = 1024, nout = 0;
    int *stk = malloc(sizeof(int) * sc), *chain = malloc(sizeof(int) * cc);
    for (int v = 0; v < n; v++) {
        P.s[v].at = -1;
        int d = off[v + 1] - off[v];
        if (d >= 1 && d <= 2) {
            if (sp == sc) stk = realloc(stk, sizeof(int) * (sc *= 2));
            stk[sp++] = v;
        }
    }
#define TDK_PUSH(u) do { if (sp == sc) stk = realloc(stk, sizeof(int) * (sc *= 2)); stk[sp++] = (u); } while (0)
    while (sp) {
        int v = stk[--sp];
        if (out[v] || cyc[v]) continue;
        Ks *s = ks_of(&P, off, adj, v);
        if (s->used < 1 || s->used > 2) continue;
        if (s->used == 1) {   // a leaf: its one neighbour loses it
            int u = -1, *t = P.pool + s->at;
            for (int i = 0; u < 0; i++) if (t[i] >= 0) { u = t[i]; t[i] = KS_DUMMY; }
            s->used = 0;
            ks_discard(&P, ks_of(&P, off, adj, u), v);
            out[v] = 1; nout++;
            TDK_PUSH(u);
            continue;
        }
        long len = 0;
        int tips[2], w[2];
        chain[len++] = v;
        ks_two(&P, s, &w[0], &w[1]);
        for (int k = 0; k < 2; k++) {
            int prev = v, cur = w[k];
            for (;;) {
                Ks *c = ks_of(&P, off, adj, cur);
                if (c->used != 2 || cur == v) break;
                if (len == cc) chain = realloc(chain, sizeof(int) * (cc *= 2));
                chain[len++] = cur;
                int x, y;
                ks_two(&P, c, &x, &y);
                int nx = x == prev ? y : x;
                prev = cur; cur = nx;
            }
            tips[k] = cur;
            if (k == 0 && cur == v) break;   // a cycle of degree-2 vertices: the walk came back
        }
        if (tips[0] == v) {
            for (long i = 0; i < len; i++) cyc[chain[i]] = 1;
            continue;
        }
        if (P.s[tips[0]].used == 1 || P.s[tips[1]].used == 1) {   // a dangling path: peeled from its leaf
            TDK_PUSH(tips[0]); TDK_PUSH(tips[1]);
            continue;
        }
        for (long i = 0; i < len; i++) {
            int u = chain[i], *t;
            Ks *c = &P.s[u];
            out[u] = 1; nout++;
            for (int j = 0; j <= c->mask; j++) {
                t = P.pool + c->at;
                int x = t[j];
                if (x >= 0 && (x == tips[0] || x == tips[1])) ks_discard(&P, &P.s[x], u);
            }
            c->used = 0;
        }
        if (tips[0] != tips[1]) {
            ks_add(&P, &P.s[tips[0]], tips[1]);
            ks_add(&P, &P.s[tips[1]], tips[0]);
        }
        TDK_PUSH(tips[0]); TDK_PUSH(tips[1]);
    }
#undef TDK_PUSH
    long m = -1;
    if (nout) {
        m = 0;
        for (int v = 0; v < n; v++) {
            if (out[v]) continue;
            if (P.s[v].at >= 0) {
                int *t = P.pool + P.s[v].at;
                for (int j = 0; j <= P.s[v].mask; j++)
                    if (t[j] >= 0 && (P.s[t[j]].at < 0 || t[j] > v)) { ke[2 * m] = v; ke[2 * m + 1] = t[j]; m++; }
            } else
                for (int i = off[v]; i < off[v + 1]; i++)
                    if (adj[i] > v && P.s[adj[i]].at < 0) { ke[2 * m] = v; ke[2 * m + 1] = adj[i]; m++; }
        }
    }
    free(P.pool); free(P.s); free(cyc); free(stk); free(chain);
    return m;
}

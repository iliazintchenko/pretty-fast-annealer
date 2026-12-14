// Minimum (weighted) connected dominating set: the lightest vertex set D with every vertex in D or next to one of
// its members and D's induced subgraph connected. The walk keeps D connected at every state: a member leaves only
// when it is no cut vertex of D's subgraph (Tarjan's low points over D, read before each removal), a vertex enters
// only when it neighbours D. Vertices left undominated carry failure weights pw (covers' edge weights: +1 each step
// a vertex stays undominated, all halved when their mean passes CDS_PWMAX); gain (pw dominated on entering) and
// loss (pw left undominated on leaving) are kept as D changes. The decision form below the record (dom.c's,
// colouring's fixed k): at a dominating D the best is recorded and the member of least loss per unit of its own
// weight leaves; else a swap: a neighbour of D next to a drawn undominated vertex enters, the one of most gain per
// weight (none next to it: the nearest neighbour of D by breadth-first search), then while D is not lighter than
// the best the removable member of least loss per weight leaves (CDS_SAMPLE members drawn when D is larger), read
// with the newcomer in, so a cut vertex it bypasses may leave; then up to CDS_ADDS - 1 more enter while D stays
// lighter than the best. A vertex a swap took out may not re-enter on the next step, one that entered may not leave
// for CDS_TABU steps plus a draw up to CDS_TABU. After CDS_STALL steps without a new best the walk restarts from the
// best with the weights reset (covers' and colouring's restarts). Cut vertices of the graph lie in every connected
// dominating set and never leave (fix). The start: the greedy from the vertex of most closed neighbours per weight,
// each step the neighbour of D dominating most new vertices per weight, then members whose leaving uncovers nothing
// taken out, heaviest first. Work counts adjacency entries read. A slice makes no step past the run's end (common.c's
// cap): each unit of counted work is checked first (a vertex's entry or leaving at most its closed neighbourhood's
// lists, setw), and a refusal ends the slice where it stands; a new best is saved only where
// it fits. pfa_cds_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CDS_TABU 1
#define CDS_SAMPLE 64
#define CDS_STALL 20000
#define CDS_PWMAX 64
#define CDS_ADDS 4
#define CDS_TICK (1 << 16)   // work between reads of the CPU deadline

typedef struct {
    int V;
    const int64_t *off;
    const int32_t *adj;
    const double *w;
    const int32_t *fix;
    char *in, *cut;
    int *D, *pos, nd;            // members
    int *U, *upos, nu;           // undominated vertices
    int *F, *fpos, nf;           // vertices outside D next to it
    int *dc, *ad;                // members in each closed neighbourhood; in each open one
    int64_t *pw, pwsum;          // failure weights
    int64_t *gain, *loss;        // pw undominated in each closed neighbourhood; pw a member alone dominates
    int64_t *tin, *tout, *age;   // step from which a vertex may enter, may leave; its last move
    int *best, nbest;
    double wd, wbest;
    int *disc, *low, *par, *stk;   // Tarjan over D; the BFS queue reuses stk
    int64_t *it;
    uint32_t *mark, stamp;
    uint64_t rng, work, step, last, restarts, tick;
    double end;                  // the process CPU deadline (0: none)
    int64_t *setw, dsum;         // the most work of v's entry or leaving (cds_set); the members' degrees summed
    long cend; int capped;       // the slice's end (cap_open; LONG_MAX outside a slice); a step refused in this slice
} CDS;

static inline uint64_t cds_rand(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// `cost` more work fits under the slice's end; else the walk is capped
static int cds_fits(CDS *R, int64_t cost) {
    if (R->capped) return 0;
    if (cap_fits((long)R->work, (long)cost, R->cend)) return 1;
    R->capped = 1;
    return 0;
}

static inline void cds_push(int *L, int *P, int *n, int v) { P[v] = *n; L[(*n)++] = v; }
static inline void cds_pop(int *L, int *P, int *n, int v) { int u = L[--(*n)]; L[P[v]] = u; P[u] = P[v]; P[v] = -1; }

static int cds_sole(CDS *R, int u, int skip) {   // a member in u's closed neighbourhood other than skip
    if (R->in[u] && u != skip) return u;
    int64_t q = R->off[u];
    for (; q < R->off[u + 1]; q++) { int y = R->adj[q]; if (R->in[y] && y != skip) break; }
    R->work += (uint64_t)(q - R->off[u]) + 1;
    return R->adj[q];
}

static void cds_spread(CDS *R, int u, int64_t d) {   // gain of u's closed neighbourhood moves by d
    R->gain[u] += d;
    for (int64_t q = R->off[u]; q < R->off[u + 1]; q++) R->gain[R->adj[q]] += d;
    R->work += (uint64_t)(R->off[u + 1] - R->off[u]) + 1;
}

static void cds_dom(CDS *R, int u, int v, int on) {   // u, in v's closed neighbourhood, as v enters (on) or leaves
    int c = R->dc[u];
    R->dc[u] += on ? 1 : -1;
    if (on && c == 0) { cds_pop(R->U, R->upos, &R->nu, u); cds_spread(R, u, -R->pw[u]); R->loss[v] += R->pw[u]; }
    else if (on && c == 1) R->loss[cds_sole(R, u, v)] -= R->pw[u];
    else if (!on && c == 1) {
        cds_push(R->U, R->upos, &R->nu, u); cds_spread(R, u, R->pw[u]); R->loss[v] -= R->pw[u];
    }
    else if (!on && c == 2) R->loss[cds_sole(R, u, v)] += R->pw[u];
}

static void cds_set(CDS *R, int v, int on) {   // v enters (on) or leaves D
    int d = on ? 1 : -1;
    R->in[v] = (char)on; R->wd += d * R->w[v]; R->age[v] = (int64_t)R->step; R->dsum += d * (R->off[v + 1] - R->off[v]);
    if (on) { cds_push(R->D, R->pos, &R->nd, v); if (R->fpos[v] >= 0) cds_pop(R->F, R->fpos, &R->nf, v); }
    else { cds_pop(R->D, R->pos, &R->nd, v); if (R->ad[v] > 0) cds_push(R->F, R->fpos, &R->nf, v); }
    cds_dom(R, v, v, on);
    for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) {
        int u = R->adj[q];
        cds_dom(R, u, v, on);
        R->ad[u] += d;
        if (!R->in[u]) {
            if (on && R->ad[u] == 1) cds_push(R->F, R->fpos, &R->nf, u);
            if (!on && R->ad[u] == 0) cds_pop(R->F, R->fpos, &R->nf, u);
        }
    }
    R->work += (uint64_t)(R->off[v + 1] - R->off[v]) + 1;
}

static void cds_rescore(CDS *R) {   // gain and loss from the failure weights; stops where the walk is capped
    memset(R->gain, 0, sizeof(int64_t) * R->V); memset(R->loss, 0, sizeof(int64_t) * R->V);
    for (int u = 0; u < R->V; u++) {
        if (R->dc[u] <= 1 && !cds_fits(R, R->off[u + 1] - R->off[u] + 1)) return;
        if (R->dc[u] == 0) cds_spread(R, u, R->pw[u]);
        else if (R->dc[u] == 1) R->loss[cds_sole(R, u, -1)] += R->pw[u];
    }
}

// cut[] on D's members: the cut vertices of D's subgraph (iterative Tarjan); returns the members reached
static int cds_cuts(CDS *R) {
    for (int i = 0; i < R->nd; i++) { int v = R->D[i]; R->disc[v] = -1; R->cut[v] = 0; }
    if (R->nd == 0) return 0;
    int root = R->D[0], sp = 0, t = 0, rch = 0;
    R->disc[root] = R->low[root] = t++; R->par[root] = -1; R->it[root] = R->off[root]; R->stk[sp++] = root;
    while (sp > 0) {
        int v = R->stk[sp - 1];
        if (R->it[v] < R->off[v + 1]) {
            int x = R->adj[R->it[v]++];
            R->work++;
            if (!R->in[x]) continue;
            if (R->disc[x] < 0) {
                R->par[x] = v; R->disc[x] = R->low[x] = t++; R->it[x] = R->off[x]; R->stk[sp++] = x;
                if (v == root) rch++;
            } else if (x != R->par[v] && R->disc[x] < R->low[v]) R->low[v] = R->disc[x];
        } else {
            sp--;
            int p = R->par[v];
            if (p >= 0) {
                if (R->low[v] < R->low[p]) R->low[p] = R->low[v];
                if (R->par[p] >= 0 && R->low[v] >= R->disc[p]) R->cut[p] = 1;
            }
        }
    }
    R->cut[root] = rch > 1;
    return t;
}

// the removable member (not fixed, not a cut vertex, free to leave unless `any`) of least loss per weight; -1: none
// (or capped)
static int cds_pick_out(CDS *R, int any) {
    if (R->nd <= 1 || !cds_fits(R, R->dsum)) return -1;
    cds_cuts(R);
    int64_t st = (int64_t)R->step;
    int pick = -1, all = R->nd <= CDS_SAMPLE, n = all ? R->nd : CDS_SAMPLE;
    double bs = 0;
    int o = (int)(cds_rand(&R->rng) % (uint64_t)R->nd);
    for (int d = 0; d < n; d++) {
        int v = all ? R->D[(o + d) % R->nd] : R->D[cds_rand(&R->rng) % (uint64_t)R->nd];
        if (R->fix[v] || R->cut[v] || (!any && R->tout[v] > st)) continue;
        double s = (double)R->loss[v] / R->w[v];
        if (pick < 0 || s < bs || (s == bs && R->age[v] < R->age[pick])) { pick = v; bs = s; }
    }
    return pick;
}

static int cds_bfs(CDS *R, int u) {   // the nearest vertex outside D next to it, from u; -1: none (or capped)
    if (++R->stamp == 0) { memset(R->mark, 0, sizeof(uint32_t) * R->V); R->stamp = 1; }
    int h = 0, t = 0;
    R->stk[t++] = u; R->mark[u] = R->stamp;
    while (h < t) {
        int v = R->stk[h++];
        if (!R->in[v] && R->ad[v] > 0) return v;
        if (!cds_fits(R, R->off[v + 1] - R->off[v] + 1)) return -1;
        for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) {
            int x = R->adj[q];
            if (R->mark[x] != R->stamp) { R->mark[x] = R->stamp; R->stk[t++] = x; }
        }
        R->work += (uint64_t)(R->off[v + 1] - R->off[v]) + 1;
    }
    return -1;
}

// a neighbour of D lighter than room next to a drawn undominated vertex, most gain per weight (a tabu one when no
// other; none: the nearest by breadth-first search); -1: none lighter than room (or capped)
static int cds_pick_in(CDS *R, double room) {
    int u = R->U[cds_rand(&R->rng) % (uint64_t)R->nu], pick = -1, tabu = -1;
    int64_t st = (int64_t)R->step;
    double bs = -1, ts = -1;
    if (!cds_fits(R, R->off[u + 1] - R->off[u] + 1)) return -1;
    for (int64_t q = R->off[u]; q < R->off[u + 1]; q++) {
        int v = R->adj[q];
        if (R->ad[v] == 0 || R->w[v] >= room) continue;
        double s = (double)R->gain[v] / R->w[v];
        if (R->tin[v] > st) { if (s > ts) { ts = s; tabu = v; } continue; }
        if (s > bs || (s == bs && R->age[v] < R->age[pick])) { pick = v; bs = s; }
    }
    R->work += (uint64_t)(R->off[u + 1] - R->off[u]) + 1;
    if (pick < 0) pick = tabu;
    if (pick < 0) { pick = cds_bfs(R, u); if (pick >= 0 && R->w[pick] >= room) pick = -1; }
    return pick;
}

static void cds_record(CDS *R) {
    if (R->nu || R->wd >= R->wbest || !cds_fits(R, R->nd)) return;
    R->wbest = R->wd; R->nbest = R->nd;
    memcpy(R->best, R->D, sizeof(int) * R->nd);
    R->last = R->step;
    R->work += (uint64_t)R->nd;
}

static void cds_trim(CDS *R) {   // members whose leaving uncovers nothing taken out, heaviest first
    for (;;) {
        cds_cuts(R);
        int pick = -1;
        for (int i = 0; i < R->nd; i++) {
            int v = R->D[i];
            if (R->fix[v] || R->cut[v] || R->nd <= 1) continue;
            int red = R->dc[v] >= 2;
            for (int64_t q = R->off[v]; q < R->off[v + 1] && red; q++) red = R->dc[R->adj[q]] >= 2;
            R->work += (uint64_t)(R->off[v + 1] - R->off[v]) + 1;
            if (red && (pick < 0 || R->w[v] > R->w[pick])) pick = v;
        }
        if (pick < 0) return;
        cds_set(R, pick, 0);
    }
}

static void cds_greedy(CDS *R) {   // from the vertex of most closed neighbours per weight
    int s = 0;
    for (int v = 1; v < R->V; v++)
        if ((double)(R->off[v + 1] - R->off[v] + 1) / R->w[v] > (double)(R->off[s + 1] - R->off[s] + 1) / R->w[s])
            s = v;
    R->work += (uint64_t)R->V;
    cds_set(R, s, 1);
    while (R->nu) {
        int pick = -1; double bs = -1;
        for (int i = 0; i < R->nf; i++) {
            int v = R->F[i];
            double sc = (double)R->gain[v] / R->w[v];
            if (sc > bs) { bs = sc; pick = v; }
        }
        cds_set(R, pick, 1);
    }
    cds_trim(R);
}

static void cds_restart(CDS *R) {   // from the best, the failure weights reset; stops where the walk is capped
    while (R->nd) { if (!cds_fits(R, R->setw[R->D[R->nd - 1]])) return; cds_set(R, R->D[R->nd - 1], 0); }
    for (int i = 0; i < R->nbest; i++) { if (!cds_fits(R, R->setw[R->best[i]])) return; cds_set(R, R->best[i], 1); }
    for (int v = 0; v < R->V; v++) R->pw[v] = 1;
    R->pwsum = R->V;
    cds_rescore(R);
    R->last = R->step; R->restarts++;
}

// V vertices (a connected graph), CSR adjacency (off, adj), weights w > 0, fix 1 on the vertices every set holds; the
// slices stop at process CPU end (0: none)
void *pfa_cds_open(int V, const int64_t *off, const int32_t *adj, const double *w, const int32_t *fix,
                   uint64_t seed, double end) {
    CDS *R = calloc(1, sizeof(CDS));
    R->V = V; R->off = off; R->adj = adj; R->w = w; R->fix = fix; R->rng = seed; R->end = end;
    R->in = calloc(V, 1); R->cut = calloc(V, 1);
    R->D = malloc(sizeof(int) * V); R->pos = malloc(sizeof(int) * V);
    R->U = malloc(sizeof(int) * V); R->upos = malloc(sizeof(int) * V);
    R->F = malloc(sizeof(int) * V); R->fpos = malloc(sizeof(int) * V);
    R->dc = calloc(V, sizeof(int)); R->ad = calloc(V, sizeof(int));
    R->pw = malloc(sizeof(int64_t) * V); R->gain = calloc(V, sizeof(int64_t)); R->loss = calloc(V, sizeof(int64_t));
    R->tin = calloc(V, sizeof(int64_t)); R->tout = calloc(V, sizeof(int64_t));
    R->age = calloc(V, sizeof(int64_t)); R->best = malloc(sizeof(int) * V);
    R->disc = malloc(sizeof(int) * V); R->low = malloc(sizeof(int) * V); R->par = malloc(sizeof(int) * V);
    R->stk = malloc(sizeof(int) * V); R->it = malloc(sizeof(int64_t) * V); R->mark = calloc(V, sizeof(uint32_t));
    for (int v = 0; v < V; v++) { R->pos[v] = R->fpos[v] = -1; R->upos[v] = v; R->U[v] = v; R->pw[v] = 1; }
    R->setw = malloc(sizeof(int64_t) * V); R->cend = LONG_MAX;   // v's own list, and a spread or a search of each list in its closed neighbourhood
    for (int v = 0; v < V; v++) {
        R->setw[v] = 2 * (off[v + 1] - off[v] + 1);
        for (int64_t q = off[v]; q < off[v + 1]; q++) R->setw[v] += off[adj[q] + 1] - off[adj[q]] + 1;
    }
    R->nu = V; R->pwsum = V; R->wbest = 1e300;
    cds_rescore(R);
    cds_greedy(R);
    cds_record(R);
    return R;
}

void pfa_cds_close(void *p) {
    CDS *R = p;
    free(R->in); free(R->cut); free(R->D); free(R->pos); free(R->U); free(R->upos); free(R->F); free(R->fpos);
    free(R->dc); free(R->ad); free(R->pw); free(R->gain); free(R->loss); free(R->tin); free(R->tout); free(R->age);
    free(R->best);
    free(R->disc); free(R->low); free(R->par); free(R->stk); free(R->it); free(R->mark); free(R->setw); free(R);
}

uint64_t pfa_cds_work(void *p) { return ((CDS *)p)->work; }

// steps until `left` more work is counted or the deadline (read every CDS_TICK work), none past the run's end
// (common.c's cap: once refused, the slice ends); returns the best set's weight
double pfa_cds_slice(void *p, uint64_t left) {
    CDS *R = p;
    uint64_t end = R->work + left, w0 = R->work;
    R->cend = cap_open((long)R->work); R->capped = 0;
    double eps = 1e-9 * (R->wbest < 1e300 ? R->wbest : 1.0);
    while (R->work < end && !R->capped) {
        if (R->end > 0 && R->work >= R->tick) {
            R->tick = R->work + CDS_TICK;
            if (cpu_now() >= R->end) break;
        }
        R->step++;
        if (R->step - R->last > CDS_STALL) cds_restart(R);
        if (R->capped) break;
        int64_t st = (int64_t)R->step;
        if (R->nu == 0) {   // dominating: recorded, then a member leaves
            cds_record(R);
            int v = cds_pick_out(R, 0);
            if (v < 0) v = cds_pick_out(R, 1);
            if (v >= 0) { if (!cds_fits(R, R->setw[v])) break; cds_set(R, v, 0); R->tin[v] = st + 1; continue; }
            if (R->capped || !cds_fits(R, 1)) break;
            R->work++;   // every member fixed or a cut vertex: a drawn neighbour of D enters
            if (R->nf == 0) continue;
            int x = R->F[cds_rand(&R->rng) % (uint64_t)R->nf];
            if (!cds_fits(R, R->setw[x])) break;
            cds_set(R, x, 1); R->tout[x] = st + CDS_TABU;
            continue;
        }
        // a swap: a neighbour of D enters first, whatever its weight, then members leave, each priced with it in,
        // while D is not lighter than the best; then more enter while D stays lighter
        int x = cds_pick_in(R, 1e300);
        if (x < 0 || !cds_fits(R, R->setw[x])) break;
        cds_set(R, x, 1);
        R->tout[x] = st + CDS_TABU + (int64_t)(cds_rand(&R->rng) % (CDS_TABU + 1));
        while (R->wd >= R->wbest - eps) {
            int v = cds_pick_out(R, 0);
            if (v < 0) v = cds_pick_out(R, 1);
            if (v < 0 || !cds_fits(R, R->setw[v])) break;
            cds_set(R, v, 0); R->tin[v] = st + 2;
        }
        for (int a = 1; !R->capped && R->nu > 0 && a < CDS_ADDS; a++) {
            x = cds_pick_in(R, R->wbest - eps - R->wd);
            if (x < 0 || !cds_fits(R, R->setw[x])) break;
            cds_set(R, x, 1);
            R->tout[x] = st + CDS_TABU + (int64_t)(cds_rand(&R->rng) % (CDS_TABU + 1));
        }
        if (R->capped) break;
        for (int i = 0; i < R->nu; i++) {
            if (!cds_fits(R, R->off[R->U[i] + 1] - R->off[R->U[i]] + 1)) break;
            R->pw[R->U[i]]++; cds_spread(R, R->U[i], 1);
        }
        if (R->capped) break;
        R->pwsum += R->nu;
        if (R->pwsum > (int64_t)CDS_PWMAX * R->V) {
            R->pwsum = 0;
            for (int u = 0; u < R->V; u++) { R->pw[u] = (R->pw[u] + 1) / 2; R->pwsum += R->pw[u]; }
            cds_rescore(R);
            if (R->capped) break;
        }
        if (R->nu == 0) cds_record(R);
    }
    cap_close((long)(R->work - w0));
    return R->wbest;
}

// steps, restarts, members, undominated vertices
void pfa_cds_books(void *p, int64_t *b) {
    CDS *R = p;
    b[0] = (int64_t)R->step; b[1] = (int64_t)R->restarts; b[2] = R->nd; b[3] = R->nu;
}

// the best set: 1 on its members
void pfa_cds_best(void *p, int32_t *x) {
    CDS *R = p;
    memset(x, 0, sizeof(int32_t) * R->V);
    for (int i = 0; i < R->nbest; i++) x[R->best[i]] = 1;
}

// the cut vertices of a graph (iterative Tarjan from vertex 0): 1 in cut; returns the vertices reached
int pfa_cds_cuts(int V, const int64_t *off, const int32_t *adj, int32_t *cut) {
    CDS R = {0};
    R.V = V; R.off = off; R.adj = adj;
    R.in = malloc(V); R.cut = calloc(V, 1); R.D = malloc(sizeof(int) * V);
    R.disc = malloc(sizeof(int) * V); R.low = malloc(sizeof(int) * V); R.par = malloc(sizeof(int) * V);
    R.stk = malloc(sizeof(int) * V); R.it = malloc(sizeof(int64_t) * V);
    memset(R.in, 1, V);
    for (int v = 0; v < V; v++) R.D[v] = v;
    R.nd = V;
    int t = cds_cuts(&R);
    for (int v = 0; v < V; v++) cut[v] = R.cut[v];
    free(R.in); free(R.cut); free(R.D); free(R.disc); free(R.low); free(R.par); free(R.stk); free(R.it);
    return t;
}

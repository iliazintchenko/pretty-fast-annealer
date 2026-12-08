// The loop around the colouring kernel: the HEAD duet of Moalic and Gondran (two parents, each generation two children
// by GPX in the two parent orders, each searched by TabuCol, two elites), as the shared loop's first state and move,
// and a loop over them with a wall limit.
#include "common.c"
#include "loop.c"


// Vertices matched between two colourings under a greedy matching of their classes (HEAD's Solution::proxi).
static int col_proxi(int V, int k, const int *a, const int *b, int *work) {
    int *M = work;                                   // k*k counts, k*k marks
    for (int i = 0; i < k * k; i++) M[i] = 0;
    for (int v = 0; v < V; v++) M[a[v] * k + b[v]]++;
    int prox = 0;
    for (int c = 0; c < k; c++) {
        int best = -1, bi = -1, bj = -1;
        for (int i = 0; i < k; i++)
            for (int j = 0; j < k; j++)
                if (M[i * k + j] > best) { best = M[i * k + j]; bi = i; bj = j; }
        prox += best;
        for (int i = 0; i < k; i++) { M[bi * k + i] = -1; M[i * k + bj] = -1; }
    }
    return prox;
}

// The duet under one budget of kernel iterations. Each TabuCol call runs L = min(E/8, V^2/32) iterations, halved
// when col_half is set, clamped to [1000, 1000 V].
static int col_half = 0;
void pfa_colour_half(int h) { col_half = h; }
// The duet is stalled when its two parents are 99 % the same under a greedy matching of their colour classes, or when
// COL_PATIENCE generations in a row have not lowered the best. Its fresh start: the elite of the other slot replaces a
// parent (the elite swap), and if the parents and both elites are still all within 1 %, one parent is replaced by a
// random colouring and searched (the kick).
// The state is the caller's: pop, four colourings of V (the two parents, then the two elites), fit, their conflicts,
// and st, six words: the generator, the generation, the current elite, the length, the generation of the best, the
// stall (parents 99 % the same after the last generation).
// pfa_colour_start fills them from the seed and returns the best conflicts, the best colouring in best_out.
long pfa_colour_start(int V, int k, const int *off, const int *nbr, uint64_t seed, int *pop, long *fit, uint64_t *st, int *best_out) {
    uint64_t rng = (seed << 1) | 1;
    for (int i = 0; i < 4; i++) { pfa_colour_random(V, k, rng_next(&rng), pop + (size_t)i * V); fit[i] = pfa_colour_conflicts(V, off, nbr, pop + (size_t)i * V); }
    memcpy(best_out, pop, V * sizeof(int));
    const long floor_L = 1000, cap_L = 1000L * V;
    long L = off[V] / 16;                                // an eighth of the edges (off[V] counts each twice) ...
    if (L > (long)V * V / 32) L = (long)V * V / 32;      // ... saturating at half density: a thirty-second of the vertex pairs
    if (col_half) L /= 2;
    if (L < floor_L) L = floor_L;
    if (L > cap_L) L = cap_L;
    st[0] = rng; st[1] = 0; st[2] = 0; st[3] = (uint64_t)L; st[4] = 0; st[5] = 0;
    return fit[0];
}

// The move: one generation from the pool, the best so far given and the best after it returned (best_out replaced when
// it fell); st[5] the duet's stall after it. count: kernel iterations, elite swaps and kicks, each added to.
long pfa_colour_gen(int V, int k, const int *off, const int *nbr, int *pop_, long *fit, uint64_t *st, long best, int *best_out, double *count) {
    uint64_t rng = st[0];
    long gen = (long)st[1] + 1, L = (long)st[3];
    int elite = (int)st[2], seuil = (int)(0.99 * V);
    int *pop[4], *child[2], *tmp = malloc(V * sizeof(int)), *work = malloc((size_t)k * k * sizeof(int));
    long cfit[2];
    for (int i = 0; i < 4; i++) pop[i] = pop_ + (size_t)i * V;
    for (int i = 0; i < 2; i++) child[i] = malloc(V * sizeof(int));
    col_target = fit[0] < fit[1] ? fit[0] : fit[1];
    for (int i = 0; i < 2; i++) {
        double s[8];
        pfa_colour_gpx(V, k, pop[0], pop[1], i, rng_next(&rng), tmp);
        cfit[i] = pfa_colour_tabu(V, k, off, nbr, tmp, L, rng_next(&rng), child[i], s);
        count[0] += s[0];
    }
    for (int i = 0; i < 2; i++) {
        if (cfit[i] < best) { best = cfit[i]; st[4] = (uint64_t)gen; memcpy(best_out, child[i], V * sizeof(int)); }
        memcpy(pop[i], child[i], V * sizeof(int)); fit[i] = cfit[i];
        if (cfit[i] <= fit[2 + elite]) { memcpy(pop[2 + elite], child[i], V * sizeof(int)); fit[2 + elite] = cfit[i]; }
    }
    st[5] = col_proxi(V, k, pop[0], pop[1], work) >= seuil;
    st[0] = rng; st[1] = (uint64_t)gen;
    free(child[0]); free(child[1]); free(tmp); free(work);
    return best;
}

// Class elimination (route elimination's move on colour classes; col_elim > 0): the smallest class of col emptied (ties
// at random) and its vertices, in random order, each put in the class where it has the fewest neighbours (ties at
// random), conflicts allowed; the emptied colour stays free for the search that follows.
static int col_elim = 0;
void pfa_colour_elim(int e) { col_elim = e; }
static void col_eliminate(int V, int k, const int *off, const int *nbr, int *col, uint64_t *rng, int *work) {
    int *size = work, *cnt = work + k;
    for (int c = 0; c < k; c++) size[c] = 0;
    for (int v = 0; v < V; v++) size[col[v]]++;
    int e = -1, ties = 0;
    for (int c = 0; c < k; c++) if (e < 0 || size[c] < size[e]) { e = c; ties = 1; } else if (size[c] == size[e] && rng_below(rng, ++ties) == 0) e = c;
    int *vs = cnt + k, n = 0;
    for (int v = 0; v < V; v++) if (col[v] == e) vs[n++] = v;
    for (int i = n - 1; i > 0; i--) { int j = rng_below(rng, i + 1), t = vs[i]; vs[i] = vs[j]; vs[j] = t; }
    for (int i = 0; i < n; i++) {
        int v = vs[i];
        for (int c = 0; c < k; c++) cnt[c] = 0;
        for (int q = off[v]; q < off[v + 1]; q++) cnt[col[nbr[q]]]++;
        int b = -1; ties = 0;
        for (int c = 0; c < k; c++) { if (c == e) continue;
            if (b < 0 || cnt[c] < cnt[b]) { b = c; ties = 1; } else if (cnt[c] == cnt[b] && rng_below(rng, ++ties) == 0) b = c; }
        col[v] = b;
    }
}

// The duet's fresh start after a stall: the elite swap, then the kick if the parents and both elites are still all
// within 1 %. With col_elim, the elite copied in has its smallest class eliminated (col_eliminate) and is searched.
// The best so far given and the best after it returned; count as for a generation.
long pfa_colour_fresh(int V, int k, const int *off, const int *nbr, int *pop_, long *fit, uint64_t *st, long best, int *best_out, double *count) {
    uint64_t rng = st[0];
    long L = (long)st[3];
    int elite = (int)st[2] ^ 1, seuil = (int)(0.99 * V);
    int *pop[4], *tmp = malloc(V * sizeof(int)), *work = malloc(((size_t)k * k + 2 * (size_t)k + V) * sizeof(int));
    for (int i = 0; i < 4; i++) pop[i] = pop_ + (size_t)i * V;
    int r = rng_below(&rng, 2);
    if (col_proxi(V, k, pop[r ^ 1], pop[2 + elite], work) >= seuil) r ^= 1;
    memcpy(pop[r], pop[2 + elite], V * sizeof(int)); fit[r] = fit[2 + elite];
    fit[2 + elite] = 1L << 60;
    count[1]++;
    if (col_elim && k > 1) {   // the elite with a class eliminated, searched
        double s[8];
        memcpy(tmp, pop[r], V * sizeof(int));
        col_eliminate(V, k, off, nbr, tmp, &rng, work);
        col_target = -1;
        fit[r] = pfa_colour_tabu(V, k, off, nbr, tmp, L, rng_next(&rng), pop[r], s);
        count[0] += s[0];
        if (fit[r] < best) { best = fit[r]; st[4] = st[1]; memcpy(best_out, pop[r], V * sizeof(int)); }
    }
    if (col_proxi(V, k, pop[0], pop[1], work) >= seuil) {
        int all = 1;
        for (int e = 2; e < 4 && all; e++) all = col_proxi(V, k, pop[0], pop[e], work) >= seuil;
        if (all) {
            int q = rng_below(&rng, 2);
            double s[8];
            pfa_colour_random(V, k, rng_next(&rng), tmp);
            col_target = -1;
            fit[q] = pfa_colour_tabu(V, k, off, nbr, tmp, L, rng_next(&rng), pop[q], s);
            count[0] += s[0];
            if (fit[q] < best) { best = fit[q]; st[4] = st[1]; memcpy(best_out, pop[q], V * sizeof(int)); }
            count[2]++;
        }
    }
    st[0] = rng; st[2] = (uint64_t)elite; st[5] = 0;
    free(tmp); free(work);
    return best;
}

// The generations without a lower best that make the duet's stall (the loop's patience).
#define COL_PATIENCE 10
int pfa_colour_patience(void) { return COL_PATIENCE; }

// The loop with a wall limit: the duet's generations under loop.c until it stalls, the fresh start, again, until a
// legal colouring, the budget of kernel iterations or the seconds. stats: kernel iterations, generations, best
// conflicts, seconds, elite swaps, generation of the best, kicks, the length, 0, the length again.
typedef struct { int V, k; const int *off, *nbr; int *pop; long fit[4]; uint64_t st[6]; long best; int *best_out; double count[3], t0, seconds; } ColRun;
static uint64_t colrun_clock(void *c) { return (uint64_t)((ColRun *)c)->count[0]; }
static int colrun_stop(void *c) { ColRun *R = c; return R->best <= 0 || (R->seconds > 0 && wall_now() - R->t0 >= R->seconds); }
static int colrun_stalled(void *c) { return (int)((ColRun *)c)->st[5]; }
static double colrun_slice(void *c, uint64_t until) {
    ColRun *R = c; long b0 = R->best; (void)until;
    R->best = pfa_colour_gen(R->V, R->k, R->off, R->nbr, R->pop, R->fit, R->st, R->best, R->best_out, R->count);
    return (double)(b0 - R->best);
}
long pfa_colour_run(int V, int k, const int *off, const int *nbr, long budget, double seconds, uint64_t seed,
                    int *best_out, double *stats) {
    ColRun R = {V, k, off, nbr, malloc((size_t)4 * V * sizeof(int)), {0}, {0}, 0, best_out, {0, 0, 0}, wall_now(), seconds};
    R.best = pfa_colour_start(V, k, off, nbr, seed, R.pop, R.fit, R.st, best_out);
    while (R.best > 0 && R.count[0] < (double)budget && !(seconds > 0 && wall_now() - R.t0 >= seconds)) {
        LoopMove m; Loop Lp;
        memset(&m, 0, sizeof m);
        m.name = "duet"; m.ctx = &R; m.slice = colrun_slice; m.stalled = colrun_stalled;
        loop_init(&Lp, colrun_clock, colrun_stop, &R, 1.0, (uint64_t)budget, &m, 1);
        Lp.patience = COL_PATIENCE; Lp.giveup = 1; Lp.midstop = 1;
        if (loop_run(&Lp) != LOOP_STALLED || R.best <= 0 || R.count[0] >= (double)budget) break;
        R.best = pfa_colour_fresh(V, k, off, nbr, R.pop, R.fit, R.st, R.best, best_out, R.count);
    }
    if (stats) {
        stats[0] = R.count[0]; stats[1] = (double)R.st[1]; stats[2] = (double)R.best; stats[3] = wall_now() - R.t0; stats[4] = R.count[1];
        stats[5] = (double)R.st[4]; stats[6] = R.count[2]; stats[7] = (double)R.st[3]; stats[8] = 0; stats[9] = R.st[1] ? (double)R.st[3] : 0;
    }
    free(R.pop);
    return R.best;
}

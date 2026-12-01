// The loop around the colouring kernel: the duet of Moalic and Gondran (two parents, each generation two children by GPX
// in the two parent orders, each searched by TabuCol, two elites), as the solver's one loop's first state and move,
// and a loop over them for a harness with a wall limit. HEAD's own form with a tuned length per instance
// (pfa_colour_head) is in the notes, real-world-problems/colouring/head_loop.c, for the harnesses that compare with it.
#include <time.h>
#include "loop.c"

static double col_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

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

// PFA's loop: HEAD's duet under one budget of kernel iterations, with the restart's length a quantity of the graph
// instead of a number tuned per instance. HEAD's tuned lengths on the random graphs, 3 to 70 iterations per vertex,
// are an eighth of the edges per vertex up to half density and flat past it, so the length is the smaller of E/8 and
// V^2/32: the iterations per vertex grow with the degree up to half density and then hold, within a factor of two of
// the tuned value on every random graph of HEAD's table. On the structured graphs HEAD tunes a hundred times longer
// per edge (le450_25c, R1000.5), and the loop does not follow it: six rules that read the length from the run were
// built and measured against the tuned values and none separated a call too short from a call whose descent fills it
// whatever its length, which is what the sparse random graphs do at the right length; the one that lengthened when
// the first best fell late in the call doubled the length on those graphs until they failed, and reached no success
// on the structured ones that the tuned length did not also reach.
// The duet's restarts are the one loop's stall (loop.c): the duet is stalled when its two parents are 99 % the same
// under a greedy matching of their colour classes (its own sign: nothing left to cross; stalled()), or when ten
// generations in a row have not lowered the best (the loop's patience, COL_PATIENCE). The loop then ends (giveup) and
// the duet's fresh start is the class's: the elite of the other slot replaces a parent (the elite swap), and if the
// parents and both elites are still all within 1 %, one parent is replaced by a random colouring and searched (the
// kick); then the loop again. Until round 7 of the society this was an elite swap every tenth generation whatever
// the generations did, and at 99 %, both inside the generation.
// The loop itself is the solver's one loop (the caller's: anneal.py's _drive, or pfa_colour_run below for a harness
// with a wall limit); here are its first state and its move. The state is the caller's: pop, four colourings of V (the
// two parents, then the two elites), fit, their conflicts, and st, six words: the generator, the generation, the
// current elite, the length, the generation of the best, the stall (parents 99 % the same after the last generation).
// pfa_colour_start fills them from the seed and returns the best conflicts, the best colouring in best_out.
long pfa_colour_start(int V, int k, const int *off, const int *nbr, uint64_t seed, int *pop, long *fit, uint64_t *st, int *best_out) {
    uint64_t rng = (seed << 1) | 1;
    for (int i = 0; i < 4; i++) { pfa_colour_random(V, k, col_rng(&rng), pop + (size_t)i * V); fit[i] = pfa_colour_conflicts(V, off, nbr, pop + (size_t)i * V); }
    memcpy(best_out, pop, V * sizeof(int));
    const long floor_L = 1000, cap_L = 1000L * V;
    long L = off[V] / 16;                                // an eighth of the edges (off[V] counts each twice) ...
    if (L > (long)V * V / 32) L = (long)V * V / 32;      // ... saturating at half density: a thirty-second of the vertex pairs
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
        pfa_colour_gpx(V, k, pop[0], pop[1], i, col_rng(&rng), tmp);
        cfit[i] = pfa_colour_tabu(V, k, off, nbr, tmp, L, col_rng(&rng), child[i], s);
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

// The duet's fresh start after a stall: the elite swap, then the kick if the parents and both elites are still all
// within 1 %. The best so far given and the best after it returned; count as for a generation.
long pfa_colour_fresh(int V, int k, const int *off, const int *nbr, int *pop_, long *fit, uint64_t *st, long best, int *best_out, double *count) {
    uint64_t rng = st[0];
    long L = (long)st[3];
    int elite = (int)st[2] ^ 1, seuil = (int)(0.99 * V);
    int *pop[4], *tmp = malloc(V * sizeof(int)), *work = malloc((size_t)k * k * sizeof(int));
    for (int i = 0; i < 4; i++) pop[i] = pop_ + (size_t)i * V;
    int r = col_rnd(&rng, 2);
    if (col_proxi(V, k, pop[r ^ 1], pop[2 + elite], work) >= seuil) r ^= 1;
    memcpy(pop[r], pop[2 + elite], V * sizeof(int)); fit[r] = fit[2 + elite];
    fit[2 + elite] = 1L << 60;
    count[1]++;
    if (col_proxi(V, k, pop[0], pop[1], work) >= seuil) {
        int all = 1;
        for (int e = 2; e < 4 && all; e++) all = col_proxi(V, k, pop[0], pop[e], work) >= seuil;
        if (all) {
            int q = col_rnd(&rng, 2);
            double s[8];
            pfa_colour_random(V, k, col_rng(&rng), tmp);
            col_target = -1;
            fit[q] = pfa_colour_tabu(V, k, off, nbr, tmp, L, col_rng(&rng), pop[q], s);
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

// The loop for a harness with a wall limit, the solver's one loop as colour() runs it: the duet's generations under
// loop.c until it stalls, the fresh start, again, until a legal colouring, the budget of kernel iterations or the
// seconds. stats: kernel iterations, generations, best conflicts, seconds, elite swaps, generation of the best,
// kicks, the length, 0, the length again (the two fields the run-read rules reported).
typedef struct { int V, k; const int *off, *nbr; int *pop; long fit[4]; uint64_t st[6]; long best; int *best_out; double count[3], t0, seconds; } ColRun;
static uint64_t colrun_clock(void *c) { return (uint64_t)((ColRun *)c)->count[0]; }
static int colrun_stop(void *c) { ColRun *R = c; return R->best <= 0 || (R->seconds > 0 && col_now() - R->t0 >= R->seconds); }
static int colrun_stalled(void *c) { return (int)((ColRun *)c)->st[5]; }
static double colrun_slice(void *c, uint64_t until) {
    ColRun *R = c; long b0 = R->best; (void)until;
    R->best = pfa_colour_gen(R->V, R->k, R->off, R->nbr, R->pop, R->fit, R->st, R->best, R->best_out, R->count);
    return (double)(b0 - R->best);
}
long pfa_colour_run(int V, int k, const int *off, const int *nbr, long budget, double seconds, uint64_t seed,
                    int *best_out, double *stats) {
    ColRun R = {V, k, off, nbr, malloc((size_t)4 * V * sizeof(int)), {0}, {0}, 0, best_out, {0, 0, 0}, col_now(), seconds};
    R.best = pfa_colour_start(V, k, off, nbr, seed, R.pop, R.fit, R.st, best_out);
    while (R.best > 0 && R.count[0] < (double)budget && !(seconds > 0 && col_now() - R.t0 >= seconds)) {
        LoopMove m; Loop Lp;
        memset(&m, 0, sizeof m);
        m.name = "duet"; m.ctx = &R; m.slice = colrun_slice; m.stalled = colrun_stalled;
        loop_init(&Lp, colrun_clock, colrun_stop, &R, 1.0, (uint64_t)budget, &m, 1);
        Lp.patience = COL_PATIENCE; Lp.giveup = 1; Lp.midstop = 1;
        if (loop_run(&Lp) != LOOP_STALLED || R.best <= 0 || R.count[0] >= (double)budget) break;
        R.best = pfa_colour_fresh(V, k, off, nbr, R.pop, R.fit, R.st, R.best, best_out, R.count);
    }
    if (stats) {
        stats[0] = R.count[0]; stats[1] = (double)R.st[1]; stats[2] = (double)R.best; stats[3] = col_now() - R.t0; stats[4] = R.count[1];
        stats[5] = (double)R.st[4]; stats[6] = R.count[2]; stats[7] = (double)R.st[3]; stats[8] = 0; stats[9] = R.st[1] ? (double)R.st[3] : 0;
    }
    free(R.pop);
    return R.best;
}

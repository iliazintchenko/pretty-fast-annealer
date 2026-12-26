// Moalic and Gondran's duet. GPX in the two parent orders followed by TabuCol.
#include "common.c"
#include "loop.c"

// Vertices matched between two colourings under a greedy matching of their classes.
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

// The duet under one budget of kernel iterations. Each TabuCol call runs L = min(E/16, V^2/64) iterations, clamped
// to [max(1000, min(4 V, 2000)), 1000 V].
// The duet is stalled when its two parents are 99 % the same under a greedy matching of their colour classes, or when
// COL_PATIENCE generations in a row have not lowered the best. Its fresh start: the elite of the other slot replaces a
// parent (the elite swap), and if the parents and both elites are still all within 1 %, one parent is replaced by a
// random colouring and searched (the kick).
// The state is the caller's: pop, four colourings of V (the two parents, then the two elites), fit, their conflicts,
// and st, seven words: the generator, the generation, the current elite, the length, the generation of the best, the
// stall (parents 99 % the same after the last generation), the crossover (0: GPX by the largest class, 1: by random
// classes; the caller's, 0 from the start).
// The race starts from the first parent. The caller keeps the best of both initial pools separately.
long uhps_colour_start(int V, int k, const int *off, const int *nbr, uint64_t seed, int *pop, long *fit, uint64_t *st, int *best_out) {
    uint64_t rng = (seed << 1) | 1;
    for (int i = 0; i < 4; i++) { uhps_colour_random(V, k, rng_next(&rng), pop + (size_t)i * V); fit[i] = uhps_colour_conflicts(V, off, nbr, pop + (size_t)i * V); }
    memcpy(best_out, pop, V * sizeof(int));
    const long floor_L = 4L * V < 1000 ? 1000 : 4L * V > 2000 ? 2000 : 4L * V, cap_L = 1000L * V;
    long L = off[V] / 32;                                // a sixteenth of the edges (off[V] counts each twice) ...
    if (L > (long)V * V / 64) L = (long)V * V / 64;      // ... saturating at half density: a sixty-fourth of the vertex pairs
    if (L < floor_L) L = floor_L;
    if (L > cap_L) L = cap_L;
    st[0] = rng; st[1] = 0; st[2] = 0; st[3] = (uint64_t)L; st[4] = 0; st[5] = 0; st[6] = 0;
    return fit[0];
}

// The move: one generation from the pool, the best so far given and the best after it returned (best_out replaced when
// it fell); st[5] the duet's stall after it. count: kernel iterations, elite swaps and kicks, each added to. A
// generation's two searches take at most 2 L iterations: it is made only if they fit under the run's end (common.c).
long uhps_colour_gen(int V, int k, const int *off, const int *nbr, int *pop_, long *fit, uint64_t *st, long best, int *best_out, double *count) {
    long L = (long)st[3];
    if (!cap_fits(0, 2 * L, cap_open(0))) return best;
    const double c0 = count[0];
    size_t w = V * sizeof(int);
    int *child = malloc(2 * w), *tmp = malloc(w), elite = 2 + (int)st[2];
    PopSimilarity p = {{pop_, w}, k, (int)(0.99 * V), malloc((size_t)k * k * sizeof(int)), col_proxi};
    long cfit[2];
    col_target = fit[0] < fit[1] ? fit[0] : fit[1];
    st[1]++;
    for (int i = 0; i < 2; i++) {
        double s[8]; int *x = child + (long)i * V;
        uhps_colour_gpx(V, k, pop_, pop_ + V, i, (int)st[6], rng_next(st), tmp);
        cfit[i] = uhps_colour_tabu(V, k, off, nbr, tmp, L, rng_next(st), x, s);
        count[0] += s[0];
        if (pop_keep(best_out, &best, x, cfit[i], w, 0)) st[4] = st[1];
        pop_keep(pop_row(p.rows, elite), fit + elite, x, cfit[i], w, 1);
    }
    memcpy(pop_, child, 2 * w); memcpy(fit, cfit, sizeof(cfit));
    st[5] = pop_clustered(p, 2);
    cap_close((long)(count[0] - c0));
    free(child); free(tmp); free(p.scratch);
    return best;
}

// Class elimination (route elimination's move on colour classes): the smallest class of col emptied (ties at random)
// and its vertices, in random order, each put in the class where it has the fewest neighbours (ties at random),
// conflicts allowed; the emptied colour stays free for the search that follows.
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
// within 1 %. With k > 1, the elite copied in has its smallest class eliminated (col_eliminate) and is searched.
// The best so far given and the best after it returned; count as for a generation.
long uhps_colour_fresh(int V, int k, const int *off, const int *nbr, int *pop_, long *fit, uint64_t *st, long best, int *best_out, double *count) {
    size_t w = sizeof(int) * V;
    int *tmp = malloc(w), *work = malloc(((size_t)k * k + 2 * (size_t)k + V) * sizeof(int));
    PopSimilarity p = {{pop_, w}, k, (int)(0.99 * V), work, col_proxi};
    st[2] ^= 1;
    int r = pop_promote(p, fit, 2 + st[2], st);
    count[1]++;
    for (int kick = k == 1; kick < 2; kick++) {
        if (kick) {
            if (!pop_clustered(p, 4)) break;
            r = rng_below(st, 2);
            uhps_colour_random(V, k, rng_next(st), tmp); count[2]++;
        } else {
            memcpy(tmp, pop_row(p.rows, r), w);
            col_eliminate(V, k, off, nbr, tmp, st, work);
        }
        double s[8]; int *x = pop_row(p.rows, r);
        col_target = -1;
        fit[r] = uhps_colour_tabu(V, k, off, nbr, tmp, (long)st[3], rng_next(st), x, s);
        count[0] += s[0];
        if (pop_keep(best_out, &best, x, fit[r], w, 0)) st[4] = st[1];
    }
    st[5] = 0;
    free(tmp); free(work);
    return best;
}

// The generations without a lower best that make the duet's stall (the loop's patience).
#define COL_PATIENCE 10
int uhps_colour_patience(void) { return COL_PATIENCE; }


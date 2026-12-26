// UHPS sparse spin kernel (included by uhps.c): the anneal of spin.c for couplings stored by row as
// (column, value) pairs, with the same schedule, fields, tabu and bookkeeping.
//   - Flipping spin i changes phi_j only for the neighbours j of i: one add or subtract per stored coupling.
//   - The next spin is drawn from a tree of sums (sums.c) with probability proportional to
//     exp(beta x_j), x_j = 4 s_j phi_j = -dE_j, the tabu penalty folded into phi as in the spin kernel. Only the
//     neighbours, the flipped spin and a spin leaving the tabu list get a new x_j.
//   - The lowest state of each half is kept up to date from a list of the spins flipped since it was last written.

// The next call's room (uhps_sparse_room: work in flips, a computation of the weights and a rejected draw at the given
// costs; room < 0: none), used once; after a call, the flips it made and whether it ended at the room.
static _Thread_local double sparse_room = -1, sparse_cb, sparse_cr;
static _Thread_local long sparse_done;
static _Thread_local int sparse_out;
void uhps_sparse_room(double room, double cb, double cr) { sparse_room = room; sparse_cb = cb; sparse_cr = cr; }
long uhps_sparse_done(void) { return sparse_done; }
int uhps_sparse_out(void) { return sparse_out; }

static inline void spin_refresh(void *ctx, int j, double x) {
    Sums *sums = ctx;
    sums->x[j] = x;
    sums_refresh(sums, j, j + 1);
}

PINNED static void sparse_loop(const int64_t *ptr, const int *idx, const double *val, double *phi, float *s, int n,
                        long nflips, double beta_start, double beta_max, double *E_io, double *best_io, float *sbest,
                        double *late_io, float *slate, double *marks, uint64_t seed, double lambda,
                        SoftTabu tabu, int *moved, Sums *sums) {
    double E = *E_io, beta = beta_start, dbeta = beta_step(beta_start, beta_max, nflips);
    uint64_t rng = seed | 1;
    double *pen = tabu.pen;
    Halves lows = halves(nflips, n, sizeof(*s), s, sbest, slate, best_io, marks, moved);
    for (int j = 0; j < n; j++) sums->x[j] = 4.0 * (double)s[j] * phi[j];
    long t = 0;
    for (; t < nflips; t++) {
        half_mark(&lows, t, E);
        beta += dbeta;
        const int i = sums_draw(sums, beta, &rng);
        if (i < 0) break;   // the call's end (a room): no flip past it
        const double si = (double)s[i];
        const double phii = phi[i] + si * pen[i];   // true local field of i
        const double dE = -4.0 * si * phii;
        E = half_move(&lows, E, dE);
        phi[i] = phii; pen[i] = 0.0; s[i] = -s[i];
        half_changed(&lows, i);
        if (tabu.size) spin_tabu(&tabu, t, i, lambda * 0.25 / beta, phi, s, spin_refresh, sums);
        for (int64_t e = ptr[i]; e < ptr[i + 1]; e++) {
            const int j = idx[e];
            phi[j] -= val[e] * si;
            sums->x[j] = 4.0 * (double)s[j] * phi[j];
        }
        sums_refresh_at(sums, idx + ptr[i], (int)(ptr[i + 1] - ptr[i]));
        spin_refresh(sums, i, 4.0 * s[i] * phi[i]);
    }
    for (int j = 0; j < n; j++) phi[j] += (double)s[j] * pen[j];   // leave the true local fields
    *E_io = E; *late_io = half_finish(&lows, t, HALF_ABSENT);
    sparse_done = t;
}

// ptr, idx, val: the couplings by row, row i in idx/val[ptr[i] .. ptr[i + 1]); seed: for the draws. No noise buffer,
// no first spin and no aspiration; everything else as uhps_anneal_spin. marks[2] gets the weights the tree computed, in
// computations of all n (sums_computed), and marks[3] the draws rejected, for the caller's clock (the work a flip's
// count does not hold).
// With a room (uhps_sparse_room) the flips stop where the next draw's most work would pass it.
PINNED void uhps_anneal_sparse_spin(const int64_t *ptr, const int *idx, const double *val, double *phi, float *s, int n,
                            long nflips, double beta_start, double beta_max, double *E_io, double *best_io,
                            float *sbest, double *late_io, float *slate, double *marks, uint64_t seed, double lambda,
                            int tenure) {
    SoftTabu tabu = soft_tabu(n, tenure, seed);
    int *moved = malloc(sizeof(int) * n);
    Sums sums;
    sums_new(&sums, n, NULL);
    sums.room = sparse_room; sums.cb = sparse_cb; sums.cr = sparse_cr; sparse_room = -1;
    sparse_loop(ptr, idx, val, phi, s, n, nflips, beta_start, beta_max, E_io, best_io, sbest, late_io, slate, marks,
                seed, lambda, tabu, moved, &sums);
    marks[2] = sums_computed(&sums); marks[3] = (double)sums.rejections;   // for the caller's clock
    sparse_out = sums.out;
    sums_free(&sums);
    soft_free(&tabu); free(moved);
}

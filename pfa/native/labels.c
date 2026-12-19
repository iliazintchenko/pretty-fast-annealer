// PFA label kernel (included by pfa.c): variables that take any of q values, with the energy
//     sum over coupled r < s of J[r, s] [x_r == x_s]  +  0.5 sum over values v of |sum over r at v of U[r]|^2,
// J sparse (CSR, no diagonal), U an n x f matrix of factors: a low-rank coupling between every two variables at the
// same value, held as one running sum per value and factor (Sig, q x f). A move of r from a to b changes the energy by
//     dE = J(r, b) - J(r, a) + U[r] . (Sig[b] - Sig[a]) + |U[r]|^2,
// J(r, v) the couplings of r to the variables at v, Sig[a] including r. The candidates of r are the values of its
// neighbours and one unused value, or while every value is held and r is not alone at its own, one held by no
// neighbour, the first from a random one on (every value when all is 1; with all 2, r moves only while alone at its value: a
// singleton joins a cluster, a cluster never sheds a member); with all's bit 4 (join), r alone at its value also has
// one value held by no neighbour, found so (its factor term alone can lower the energy only where factors of
// two variables have a negative product, which no coupling shows); r draws its next value among them and its own by
// Gumbel-max at beta, or at beta < 0 takes the lowest when it is below 0; at an infinite beta it takes the lowest, ties
// (its own value among them) drawn uniformly. The low-rank term couples every variable, so the draw is per variable,
// not over all moves at once.
//   - sweeps > 0: that many sweeps in random order (at an infinite beta in index order, as the memory holds them),
//     beta linear from b0 to b1; the state at the end of the sweep with the lowest energy is kept in best. A cap below
//     the sweeps' steps ends them there (the schedule unchanged: the run's budget cutting its last anneal).
//   - sweeps == 0: zero temperature from a queue: every variable once in random order, then each variable a neighbour
//     of which moved, until none is left or the step cap is reached.
// With cpu_end > 0 either ends once the process CPU reaches cpu_end (read at the start and every LAB_CLOCK couplings).
// With runs (starts of runs of variables, ascending, the last n), the random order is each run's in turn, beta from b0
// to b1 over each run's own sweeps: a level whose runs are uncoupled to each other (the split's, one run a value) moves
// the same in law and reads one run at a time; runs of one variable each give index order.

#include "common.c"

static inline double lab_dot(const double *a, const double *b, int f) {
    double s = 0.0;
    for (int i = 0; i < f; i++) s += a[i] * b[i];
    return s;
}

#define LAB_CLOCK (1L << 13)
#define LAB_EDGES 16   // couplings of a variable ahead whose data is prefetched

// a value's coupling sum to the variable of step seen and, with one factor, its factor sum: two records a cache line
typedef struct { long seen; double acc, sig, pad; } lab_acc;

// A Gumbel draw -log(-log(u)) for u from the 53 random bits z lies between lab_glb and lab_gub at z >> LAB_GSHIFT,
// its bucket's ends, so a candidate that cannot beat the key draws without its logs, and the stay's key is taken
// exactly only once a candidate might beat it.
#define LAB_GBITS 12
#define LAB_GSHIFT (53 - LAB_GBITS)
static double lab_glb[1 << LAB_GBITS], lab_gub[1 << LAB_GBITS];
__attribute__((constructor)) static void lab_gumbel_init(void) {
    const int k = 1 << LAB_GBITS;
    for (int j = 0; j < k; j++) {
        lab_glb[j] = j ? -log(-log((double)j / k)) : -INFINITY;
        lab_gub[j] = j < k - 1 ? -log(-log((j + 1.0) / k)) : INFINITY;
    }
}

static void lab_shuffle(int *order, int n, const int *runs, uint64_t *rng) {
    if (!runs) {
        for (int i = n - 1; i > 0; i--) { int j = (int)(rng_next(rng) % (uint64_t)(i + 1)), t = order[i]; order[i] = order[j]; order[j] = t; }
        return;
    }
    for (int k = 0; runs[k] < n; k++)
        for (int s = runs[k], i = runs[k + 1] - 1; i > s; i--) {
            int j = s + (int)(rng_next(rng) % (uint64_t)(i - s + 1)), t = order[i]; order[i] = order[j]; order[j] = t;
        }
}

// x: n values in 0 .. q - 1 (updated in place); Sig, cnt: per value sums of U and counts (updated in place); E_io: the
// energy, updated; best, best_io: the lowest state at a sweep's end, or the end, and its energy (sweeps > 0); runs:
// NULL or as above. Returns the steps.
long pfa_labels(int n, const int *ptr, const int *idx, const double *w, int f, const double *U, int q, int *x,
                double *Sig, int *cnt, int sweeps, double b0, double b1, uint64_t seed, int all, const int *runs, long cap,
                double *E_io, int *best, double *best_io, double cpu_end) {
    uint64_t rng = seed | 1;
    const int join = all & 4;   // a variable alone at its value also draws one value held by no neighbour
    all &= 3;
    const int lone = all == 2;
    if (lone) all = 0;
    lab_acc *va = aligned_alloc(64, (sizeof(lab_acc) * q + 63) & ~(size_t)63);
    int *list = malloc(sizeof(int) * (all ? q : n + 1));
    int *empty = malloc(sizeof(int) * q), *order = malloc(sizeof(int) * n);
    char *queued = calloc(n, 1);
    double *uu = malloc(sizeof(double) * n);
    int top = 0;
    for (int v = q - 1; v >= 0; v--) { va[v].seen = -1; va[v].acc = 0.0; if (cnt[v] == 0) empty[top++] = v; }
    // value v's factor sums at S + v * ss: in its record with one factor, else in Sig
    double *S = Sig;
    long ss = f;
    if (f == 1) { for (int v = 0; v < q; v++) va[v].sig = Sig[v]; S = &va[0].sig; ss = sizeof(lab_acc) / sizeof(double); }
    for (int r = 0; r < n; r++) { uu[r] = lab_dot(U + (long)r * f, U + (long)r * f, f); order[r] = r; }
    double E = *E_io, best_E = *best_io;
    long steps = 0, total = sweeps > 0 ? (long)sweeps * n : cap, stop = sweeps > 0 && cap < total ? cap : total;
    const int ties = sweeps > 0 && isinf(b0);   // the lowest value, ties at random
    // the queue (sweeps == 0) is a ring over order: head, tail, length
    long head = 0, tail = 0, qlen = 0, work = 0;
    int run = 0;   // the run holding sweep position i (runs)
    if (!ties) lab_shuffle(order, n, runs, &rng);
    if (sweeps == 0) { qlen = n; tail = 0; for (int r = 0; r < n; r++) queued[r] = 1; }
    for (long t = 0; t < stop; t++) {
        int r;
        long i = 0;
        double beta = -1.0;
        if (sweeps > 0) {
            i = t % n;
            if (i == 0 && t > 0) {
                if (E < best_E) { best_E = E; __builtin_memcpy(best, x, sizeof(int) * n); }
                if (!ties) lab_shuffle(order, n, runs, &rng);
            }
            r = order[i];
            if (ties) beta = -1.0;
            else if (!runs) beta = b0 + (b1 - b0) * (double)t / (double)(total > 1 ? total - 1 : 1);
            else {
                if (i == 0) run = 0;
                while (runs[run + 1] <= i) run++;
                const long len = runs[run + 1] - runs[run], at = t / n * len + i - runs[run], end = (long)sweeps * len - 1;
                beta = b0 + (b1 - b0) * (double)at / (double)(end > 1 ? end : 1);
            }
        } else {
            if (qlen == 0) break;
            r = order[head]; head = head + 1 == n ? 0 : head + 1; qlen--; queued[r] = 0;
        }
        // the variables 16, 8, 4 and 2 steps ahead (the rest of this sweep, or of the queue as it stands): their rows,
        // their neighbours' values, then those values' sums, each fetched a stage before it is read
#define LAB_UP(k) (sweeps > 0 ? (i + (k) < n ? order[i + (k)] : -1) \
                   : ((k) <= qlen ? order[head + (k) - 1 < n ? head + (k) - 1 : head + (k) - 1 - n] : -1))
        {
            int u = LAB_UP(16);
            if (u >= 0) { __builtin_prefetch(ptr + u); __builtin_prefetch(x + u); __builtin_prefetch(uu + u); __builtin_prefetch(U + (long)u * f); }
            if ((u = LAB_UP(8)) >= 0) { __builtin_prefetch(idx + ptr[u]); __builtin_prefetch(w + ptr[u]); }
            if ((u = LAB_UP(4)) >= 0)
                for (int e = ptr[u], z = ptr[u + 1] < ptr[u] + LAB_EDGES ? ptr[u + 1] : ptr[u] + LAB_EDGES; e < z; e++) __builtin_prefetch(x + idx[e]);
            if ((u = LAB_UP(2)) >= 0) {
                __builtin_prefetch(S + x[u] * ss); __builtin_prefetch(cnt + x[u]);
                for (int e = ptr[u], z = ptr[u + 1] < ptr[u] + LAB_EDGES ? ptr[u + 1] : ptr[u] + LAB_EDGES; e < z; e++) {
                    const int b = x[idx[e]];
                    __builtin_prefetch(va + b); __builtin_prefetch(S + b * ss); __builtin_prefetch(cnt + b);
                }
            }
        }
#undef LAB_UP
        if (cpu_end > 0 && (work -= ptr[r + 1] - ptr[r] + (all ? q : 1)) < 0) {
            if (cpu_now() >= cpu_end) break;
            work = LAB_CLOCK;
        }
        steps++;
        const int a = x[r];
        if (lone && cnt[a] > 1) continue;
        const double *Ur = U + (long)r * f;
        int m = 0;
        for (int e = ptr[r]; e < ptr[r + 1]; e++) {
            const int b = x[idx[e]];
            if (va[b].seen != t) { va[b].seen = t; va[b].acc = 0.0; list[m++] = b; }
            va[b].acc += w[e];
        }
        const double wa = va[a].seen == t ? va[a].acc : 0.0;
        const double base = -wa - lab_dot(Ur, S + a * ss, f) + uu[r];
        int pick = a, tied = 1;
        double low = 0.0;   // the stay's dE
        const uint64_t zs = beta > 0.0 ? rng_next(&rng) >> 11 : 0;   // the stay's draw
        double key = beta > 0.0 ? lab_glb[zs >> LAB_GSHIFT] : 0.0;
        int exact = 0;   // whether key is the stay's key itself (or a candidate's), not its bucket's lower end
#define LAB_TRY(b, dE) { \
            const double d_ = (dE); \
            if (beta > 0.0) { \
                const uint64_t z_ = rng_next(&rng) >> 11; \
                const double t_ = -beta * d_, h_ = t_ + lab_gub[z_ >> LAB_GSHIFT] + 1e-6 * (1.0 + fabs(t_)); \
                if (h_ > key && !exact) { key = -log(-log(((double)zs + 0.5) * 0x1.0p-53)); exact = 1; } \
                if (h_ > key) { \
                    const double k_ = t_ - log(-log(((double)z_ + 0.5) * 0x1.0p-53)); \
                    if (k_ > key) { key = k_; pick = (b); low = d_; } \
                } \
            } else if (d_ < low - 1e-12) { low = d_; pick = (b); tied = 1; } \
            else if (ties && d_ <= low + 1e-12 && rng_next(&rng) % (uint64_t)++tied == 0) pick = (b); }
        if (all) {
            for (int b = 0; b < q; b++) {
                if (b == a) continue;
                const double J = va[b].seen == t ? va[b].acc : 0.0;
                LAB_TRY(b, J + lab_dot(Ur, S + b * ss, f) + base)
            }
        } else {
            for (int i = 0; i < m; i++) {
                const int b = list[i];
                if (b == a) continue;
                LAB_TRY(b, va[b].acc + lab_dot(Ur, S + b * ss, f) + base)
            }
            if (top > 0 && cnt[a] > 1) LAB_TRY(empty[top - 1], base)
            else if (top == 0 && cnt[a] > 1) {   // no unused value: one held by no neighbour stands in for it
                const int z = (int)(rng_next(&rng) % (uint64_t)q);
                for (int k = 0; k < q; k++) {
                    const int b = z + k < q ? z + k : z + k - q;
                    if (b == a || va[b].seen == t) continue;
                    LAB_TRY(b, lab_dot(Ur, S + b * ss, f) + base)
                    break;
                }
            }
            if (join && cnt[a] == 1) {   // alone (join): one held value no neighbour holds, the first from a random one on
                const int z = (int)(rng_next(&rng) % (uint64_t)q);
                for (int k = 0; k < q; k++) {
                    const int b = z + k < q ? z + k : z + k - q;
                    if (b == a || cnt[b] == 0 || va[b].seen == t) continue;
                    LAB_TRY(b, lab_dot(Ur, S + b * ss, f) + base)
                    break;
                }
            }
        }
#undef LAB_TRY
        if (pick == a) continue;
        const int b = pick;
        if (cnt[b] == 0) top--;   // b is the unused value on top
        x[r] = b; cnt[a]--; cnt[b]++;
        if (cnt[a] == 0) empty[top++] = a;
        double *Sa = S + a * ss, *Sb = S + b * ss;
        for (int i = 0; i < f; i++) { Sa[i] -= Ur[i]; Sb[i] += Ur[i]; }
        E += low;
        if (sweeps == 0)
            for (int e = ptr[r]; e < ptr[r + 1]; e++) {
                const int s = idx[e];
                if (!queued[s] && x[s] != b) { queued[s] = 1; order[tail] = s; tail = tail + 1 == n ? 0 : tail + 1; qlen++; }
            }
    }
    if (sweeps > 0 && E < best_E) { best_E = E; __builtin_memcpy(best, x, sizeof(int) * n); }
    if (f == 1) for (int v = 0; v < q; v++) Sig[v] = va[v].sig;
    *E_io = E; *best_io = best_E;
    free(va); free(list); free(empty); free(order); free(queued); free(uu);
    return steps;
}

// The couplings of A (CSR) between variables at the same value of x, in A's order, into iptr (n + 1), iidx, iw; with
// perm and inv (n each, written), the variables renumbered by value (ascending, ties by index): variable i of the
// result is perm[i] of A, inv[perm[i]] = i. Returns the entries.
long pfa_labels_inner(int n, const int *ptr, const int *idx, const double *w, const int *x, int *perm, int *inv,
                      int *iptr, int *iidx, double *iw) {
    long k = 0;
    if (perm) {
        int q = 0;
        for (int r = 0; r < n; r++) if (x[r] >= q) q = x[r] + 1;
        int *at = calloc(q + 1, sizeof(int));
        for (int r = 0; r < n; r++) at[x[r] + 1]++;
        for (int v = 0; v < q; v++) at[v + 1] += at[v];
        for (int r = 0; r < n; r++) { const int i = at[x[r]]++; perm[i] = r; inv[r] = i; }
        free(at);
    }
    iptr[0] = 0;
    for (int i = 0; i < n; i++) {
        const int r = perm ? perm[i] : i, a = x[r];
        if (perm && i + 4 < n) __builtin_prefetch(ptr + perm[i + 4]);
        for (int e = ptr[r], z = ptr[r + 1]; e < z; e++) {
            if (e + LAB_EDGES < z) { __builtin_prefetch(x + idx[e + LAB_EDGES]); if (inv) __builtin_prefetch(inv + idx[e + LAB_EDGES]); }
            if (x[idx[e]] == a) { iidx[k] = inv ? inv[idx[e]] : idx[e]; iw[k] = w[e]; k++; }
        }
        iptr[i + 1] = (int)k;
    }
    return k;
}

// The couplings between the values of x (n variables onto c values), C = P^T A P for P the 0/1 matrix of x, summed in
// the order scipy's (P^T A) P sums them, so equal to it bit for bit: M[j, v] = the sum over r at v (ascending) of
// A[r, j], C[v, d] = the sum over j at d (ascending) of M[j, v], a zero sum dropped at each stage; the diagonal
// dropped. C's rows (columns ascending) into cptr (c + 1), cidx, cw (ptr[n] entries at most). sym: A's rows are read
// as its columns (A symmetric, rows ascending: the same sums up to their rounding). Returns the entries.
long pfa_labels_coarse(int n, const int *ptr, const int *idx, const double *w, const int *x, int c, int sym, int *cptr,
                       int *cidx, double *cw) {
    const long nnz = ptr[n];
    int *tp = (int *)ptr, *tr = (int *)idx, *mp = calloc(c + 1, sizeof(int));
    int *mem = malloc(sizeof(int) * n), *fill = malloc(sizeof(int) * (n > c ? n : c) + sizeof(int));
    double *tw = (double *)w;
    if (!sym) {
        tp = calloc(n + 1, sizeof(int)); tr = malloc(sizeof(int) * nnz); tw = malloc(sizeof(double) * nnz);
        for (long e = 0; e < nnz; e++) tp[idx[e] + 1]++;   // A's columns, rows ascending (scipy's tocsc)
        for (int j = 0; j < n; j++) tp[j + 1] += tp[j];
        for (int j = 0; j < n; j++) fill[j] = tp[j];
        for (int r = 0; r < n; r++)
            for (int e = ptr[r]; e < ptr[r + 1]; e++) { const int k = fill[idx[e]]++; tr[k] = r; tw[k] = w[e]; }
    }
    for (int j = 0; j < n; j++) mp[x[j] + 1]++;   // each value's variables, ascending
    for (int v = 0; v < c; v++) mp[v + 1] += mp[v];
    for (int v = 0; v < c; v++) fill[v] = mp[v];
    for (int j = 0; j < n; j++) mem[fill[x[j]]++] = j;
    int *tm = malloc(sizeof(int) * c), *sm = malloc(sizeof(int) * c), *tl = malloc(sizeof(int) * c), *sl = malloc(sizeof(int) * c);
    double *t = malloc(sizeof(double) * c), *sv = malloc(sizeof(double) * c);
    for (int v = 0; v < c; v++) tm[v] = sm[v] = -1;
    int *rd = malloc(sizeof(int) * nnz), *rv = malloc(sizeof(int) * nnz);   // C's entries by d: (d, v, sum)
    double *rs = malloc(sizeof(double) * nnz);
    long k = 0;
    for (int d = 0; d < c; d++) {
        int ns = 0;
        for (int i = mp[d]; i < mp[d + 1]; i++) {
            const int j = mem[i];
            int nt = 0;
            // the members 8, 4 and 2 ahead: their column starts, their columns, then the values of their rows
            if (i + 8 < n) __builtin_prefetch(tp + mem[i + 8]);
            if (i + 4 < n) { const int u = mem[i + 4]; __builtin_prefetch(tr + tp[u]); __builtin_prefetch(tw + tp[u]); }
            if (i + 2 < n)
                for (int u = mem[i + 2], e = tp[u], z = tp[u + 1] < tp[u] + LAB_EDGES ? tp[u + 1] : tp[u] + LAB_EDGES; e < z; e++)
                    __builtin_prefetch(x + tr[e]);
            for (int e = tp[j]; e < tp[j + 1]; e++) {
                if (e + LAB_EDGES < tp[j + 1]) __builtin_prefetch(x + tr[e + LAB_EDGES]);
                const int v = x[tr[e]];
                if (tm[v] != j) { tm[v] = j; t[v] = 0.0; tl[nt++] = v; }
                t[v] += tw[e];
            }
            for (int a = 0; a < nt; a++) {
                const int v = tl[a];
                if (t[v] == 0) continue;
                if (sm[v] != d) { sm[v] = d; sv[v] = 0.0; sl[ns++] = v; }
                sv[v] += t[v];
            }
        }
        for (int a = 0; a < ns; a++)
            if (sl[a] != d && sv[sl[a]] != 0) { rd[k] = d; rv[k] = sl[a]; rs[k] = sv[sl[a]]; k++; }
    }
    for (int v = 0; v <= c; v++) cptr[v] = 0;   // by rows v, columns d ascending
    for (long i = 0; i < k; i++) cptr[rv[i] + 1]++;
    for (int v = 0; v < c; v++) cptr[v + 1] += cptr[v];
    for (int v = 0; v < c; v++) fill[v] = cptr[v];
    for (long i = 0; i < k; i++) { const int a = fill[rv[i]]++; cidx[a] = rd[i]; cw[a] = rs[i]; }
    if (!sym) { free(tp); free(tr); free(tw); }
    free(mp); free(mem); free(fill); free(tm); free(sm); free(tl); free(sl); free(t); free(sv);
    free(rd); free(rv); free(rs);
    return k;
}

// A heap of moves by dE (lazy: an entry whose version is not its variable's is stale).
typedef struct { double d; int r, ver; } lab_item;

static void lab_push(lab_item **h, long *len, long *cap, lab_item it) {
    if (*len == *cap) { *cap = *cap * 2 + 16; *h = realloc(*h, sizeof(lab_item) * *cap); }
    long i = (*len)++;
    while (i > 0) { long p = (i - 1) / 2; if ((*h)[p].d <= it.d) break; (*h)[i] = (*h)[p]; i = p; }
    (*h)[i] = it;
}

static lab_item lab_pop(lab_item *h, long *len) {
    lab_item top = h[0], last = h[--*len];
    long i = 0;
    for (;;) {
        long c = 2 * i + 1;
        if (c >= *len) break;
        if (c + 1 < *len && h[c + 1].d < h[c].d) c++;
        if (h[c].d >= last.d) break;
        h[i] = h[c]; i = c;
    }
    if (*len > 0) h[i] = last;
    return top;
}

// Chains on pairs of values (f = 0, or f = 1 with U and Sig given, else NULL): for every two values with a coupling between them, a best-prefix chain over the
// variables at the smaller one and those at the larger coupled to them: each step moves the free one with the lowest
// dE among the two values and one unused value, uphill too, and locks it; after stall steps without a new lowest
// energy (or none free) it is rolled back to its lowest prefix, and repeated while that lowers the energy (at most
// passes chains a pair). With a factor, dE adds u_r (Sig[b] - Sig[a]) + u_r^2 and every move at the pair's values changes
// the others' dE: a popped move is priced again and pushed back when it rose. x, cnt (Sig) in place; E_io the energy,
// updated. With cpu_end > 0 no pair starts once the process CPU reaches it (read every 256 pairs); with most > 0 a
// chain ends (rolled back to its lowest prefix) once the steps reach most, and no chain follows. Returns the steps.
static int lab_cmp_long(const void *a, const void *b) { long u = *(const long *)a, v = *(const long *)b; return (u > v) - (u < v); }

long pfa_labels_pairs(int n, const int *ptr, const int *idx, const double *w, const double *U, int q, int *x, int *cnt,
                      double *Sig, int passes, int stall, double *E_io, long most, double cpu_end) {
    long npairs = 0, *pairs = malloc(sizeof(long) * (ptr[n] + 1));
    for (int r = 0; r < n; r++)
        for (int e = ptr[r]; e < ptr[r + 1]; e++) if (x[r] < x[idx[e]]) pairs[npairs++] = (long)x[r] * q + x[idx[e]];
    qsort(pairs, npairs, sizeof(long), lab_cmp_long);
    long u = 0;
    for (long i = 0; i < npairs; i++) if (i == 0 || pairs[i] != pairs[i - 1]) pairs[u++] = pairs[i];
    npairs = u;
    int *start = calloc(q + 1, sizeof(int)), *mem = malloc(sizeof(int) * n);   // the members of each value, at the start
    for (int r = 0; r < n; r++) start[x[r] + 1]++;
    for (int v = 0; v < q; v++) start[v + 1] += start[v];
    int *fill = malloc(sizeof(int) * q);
    for (int v = 0; v < q; v++) fill[v] = start[v];
    for (int r = 0; r < n; r++) mem[fill[x[r]]++] = r;
    int *region = malloc(sizeof(int) * n), *to = malloc(sizeof(int) * n), *ver = calloc(n, sizeof(int));
    int *logr = malloc(sizeof(int) * n), *loga = malloc(sizeof(int) * n);
    long *in = malloc(sizeof(long) * n);
    char *locked = calloc(n, 1);
    for (int r = 0; r < n; r++) in[r] = -1;
    long hcap = 1024, hlen = 0, steps = 0;
    lab_item *heap = malloc(sizeof(lab_item) * hcap);
    double E = *E_io;
    int fresh = -1;
    for (int v = 0; v < q; v++) if (cnt[v] == 0) { fresh = v; break; }
    for (long p = 0; p < npairs && !(most > 0 && steps >= most); p++) {
        if (cpu_end > 0 && !(p & 255) && cpu_now() >= cpu_end) break;
        const int A = (int)(pairs[p] / q), B = (int)(pairs[p] % q);
        if (cnt[A] == 0 || cnt[B] == 0) continue;
        if (fresh >= 0 && cnt[fresh] != 0) { fresh = -1; for (int v = 0; v < q; v++) if (cnt[v] == 0) { fresh = v; break; } }
        const int S = cnt[A] <= cnt[B] ? A : B, L = S == A ? B : A;   // the smaller value whole, the larger's border
        int m = 0;
        for (int i = start[S]; i < start[S + 1]; i++) if (x[mem[i]] == S) { region[m++] = mem[i]; in[mem[i]] = p; }
        for (int i = 0, ms = m; i < ms; i++)
            for (int e = ptr[region[i]]; e < ptr[region[i] + 1]; e++) {
                const int s = idx[e];
                if (x[s] == L && in[s] != p) { region[m++] = s; in[s] = p; }
            }
        const int T[3] = {A, B, fresh};
        // the best move of r among T: its dE and value (to[r])
#define LAB_PAIR(r, out) { \
            const int a_ = x[r]; double s_[3] = {0.0, 0.0, 0.0}; \
            for (int e = ptr[r]; e < ptr[(r) + 1]; e++) { const int b_ = x[idx[e]]; \
                for (int k_ = 0; k_ < 3; k_++) if (b_ == T[k_]) s_[k_] += w[e]; } \
            const double wa_ = a_ == A ? s_[0] : a_ == B ? s_[1] : s_[2]; \
            double lo_ = INFINITY; int t_ = -1; \
            for (int k_ = 0; k_ < 3; k_++) { if (T[k_] < 0 || T[k_] == a_) continue; \
                if (T[k_] == fresh && cnt[fresh] == 0 && cnt[a_] == 1) continue; \
                const double d_ = s_[k_] - wa_ + (U ? U[r] * (Sig[T[k_]] - Sig[a_] + U[r]) : 0.0); \
                if (d_ < lo_) { lo_ = d_; t_ = T[k_]; } } \
            to[r] = t_; out = lo_; }
        for (int pass = 0; pass < passes && !(most > 0 && steps >= most); pass++) {
            hlen = 0;
            for (int i = 0; i < m; i++) {
                const int r = region[i];
                double d; LAB_PAIR(r, d)
                if (d < INFINITY) lab_push(&heap, &hlen, &hcap, (lab_item){d, r, ver[r]});
            }
            double low = E;
            int len = 0, keep = 0, idle = 0;
            while (hlen > 0 && idle < stall && !(most > 0 && steps >= most)) {
                lab_item it = lab_pop(heap, &hlen);
                const int r = it.r;
                if (locked[r] || it.ver != ver[r]) continue;
                if (U) {
                    double d; LAB_PAIR(r, d)
                    ver[r]++;
                    if (d > it.d + 1e-12 * (1.0 + fabs(it.d))) { if (d < INFINITY) lab_push(&heap, &hlen, &hcap, (lab_item){d, r, ver[r]}); continue; }
                    it.d = d;
                }
                const int a = x[r], b = to[r];
                x[r] = b; cnt[a]--; cnt[b]++;
                if (U) { Sig[a] -= U[r]; Sig[b] += U[r]; }
                E += it.d; locked[r] = 1; logr[len] = r; loga[len] = a; len++; steps++;
                if (E < low - 1e-9 * (1.0 + fabs(low))) { low = E; keep = len; idle = 0; } else idle++;
                for (int e = ptr[r]; e < ptr[r + 1]; e++) {
                    const int s = idx[e];
                    if (in[s] != p || locked[s]) continue;
                    double d; LAB_PAIR(s, d)
                    ver[s]++;
                    if (d < INFINITY) lab_push(&heap, &hlen, &hcap, (lab_item){d, s, ver[s]});
                }
            }
            for (int i = len - 1; i >= keep; i--) {
                const int r = logr[i];
                if (U) { Sig[x[r]] -= U[r]; Sig[loga[i]] += U[r]; }
                cnt[x[r]]--; x[r] = loga[i]; cnt[loga[i]]++;
            }
            for (int i = 0; i < len; i++) locked[logr[i]] = 0;
            E = low;
            if (keep == 0) break;
            if (fresh >= 0 && cnt[fresh] > 0) break;   // the unused value now taken: its members join the next pairs' round
        }
#undef LAB_PAIR
    }
    *E_io = E;
    free(pairs); free(start); free(mem); free(fill); free(region); free(to); free(ver); free(logr); free(loga); free(in);
    free(locked); free(heap);
    return steps;
}

// Greedy joins of values (f = 0, or f = 1 with U given, else NULL): while two values have a negative coupling sum between them, the pair with the most
// negative sum (each priced times 1 + noise u, u uniform in [0, 1)) is merged and its sums with the others added; ends
// when no negative sum is left. Each value keeps its sums in an open-addressing table; the one with fewer neighbours is
// merged into the other, and only the sums that changed are queued again (an entry is stale once its sum differs).
// With a factor a join is priced at the sum plus the product of the two values' factor sums, and after a merge every
// neighbour of the merged value is queued again (an entry is stale once its price differs).
// x in place (a merged value takes the other's value); E_io the energy, updated. Returns the merges.
typedef struct { int *key; double *s; int cap, len, used; } lab_tab;   // key -1 empty, -2 removed
typedef struct { double d, s; int a, b; } lab_join;   // s: the price (the sum, plus the factor product with U)

static int lab_slot(const lab_tab *t, int c) {   // c's slot, or the empty slot where it would go
    unsigned h = (unsigned)c * 2654435761u;
    for (int i = h & (t->cap - 1), tomb = -1;; i = (i + 1) & (t->cap - 1)) {
        if (t->key[i] == c) return i;
        if (t->key[i] == -2 && tomb < 0) tomb = i;
        if (t->key[i] == -1) return tomb >= 0 ? tomb : i;
    }
}

static void lab_tadd(lab_tab *t, int c, double s);

static void lab_grow(lab_tab *t, int cap) {
    lab_tab o = *t;
    t->cap = cap; t->len = t->used = 0;
    t->key = malloc(sizeof(int) * cap); t->s = malloc(sizeof(double) * cap);
    for (int i = 0; i < cap; i++) t->key[i] = -1;
    for (int i = 0; i < o.cap; i++) if (o.key[i] >= 0) lab_tadd(t, o.key[i], o.s[i]);
    free(o.key); free(o.s);
}

static void lab_tadd(lab_tab *t, int c, double s) {   // the sum at c plus s (inserted if absent)
    if (2 * (t->used + 1) > t->cap) lab_grow(t, 2 * (t->len + 1) > t->cap / 2 ? 2 * t->cap : t->cap);
    int i = lab_slot(t, c);
    if (t->key[i] == c) { t->s[i] += s; return; }
    if (t->key[i] == -1) t->used++;
    t->key[i] = c; t->s[i] = s; t->len++;
}

static void lab_jpush(lab_join **h, long *len, long *cap, lab_join it) {
    if (*len == *cap) { *cap = *cap * 2 + 16; *h = realloc(*h, sizeof(lab_join) * *cap); }
    long i = (*len)++;
    while (i > 0) { long p = (i - 1) / 2; if ((*h)[p].d <= it.d) break; (*h)[i] = (*h)[p]; i = p; }
    (*h)[i] = it;
}

static lab_join lab_jpop(lab_join *h, long *len) {
    lab_join top = h[0], last = h[--*len];
    long i = 0;
    for (;;) {
        long c = 2 * i + 1;
        if (c >= *len) break;
        if (c + 1 < *len && h[c + 1].d < h[c].d) c++;
        if (h[c].d >= last.d) break;
        h[i] = h[c]; i = c;
    }
    if (*len > 0) h[i] = last;
    return top;
}

long pfa_labels_joins(int n, const int *ptr, const int *idx, const double *w, const double *U, int q, int *x,
                      double noise, unsigned long long seed, double *E_io) {
    int *id = malloc(sizeof(int) * q), *val = malloc(sizeof(int) * n), k = 0;   // values renumbered 0..k-1
    for (int v = 0; v < q; v++) id[v] = -1;
    for (int r = 0; r < n; r++) if (id[x[r]] < 0) { val[k] = x[r]; id[x[r]] = k++; }
    lab_tab *T = malloc(sizeof(lab_tab) * k);
    int *root = malloc(sizeof(int) * k);
    for (int c = 0; c < k; c++) {
        root[c] = c; T[c].cap = 4; T[c].len = T[c].used = 0;
        T[c].key = malloc(sizeof(int) * 4); T[c].s = malloc(sizeof(double) * 4);
        for (int i = 0; i < 4; i++) T[c].key[i] = -1;
    }
    for (int r = 0; r < n; r++)
        for (int e = ptr[r]; e < ptr[r + 1]; e++) if (x[r] != x[idx[e]]) lab_tadd(&T[id[x[r]]], id[x[idx[e]]], w[e]);
    double *Sg = calloc(k, sizeof(double));   // each value's factor sum (U)
    if (U) for (int r = 0; r < n; r++) Sg[id[x[r]]] += U[r];
#define LAB_PRICE(u, v, s) ((s) + (U ? Sg[u] * Sg[v] : 0.0))
    unsigned long long rs = seed | 1;
#define LAB_U() (rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17, (double)(rs >> 11) * 0x1.0p-53)
    long hlen = 0, hcap = 1024, merges = 0;
    lab_join *heap = malloc(sizeof(lab_join) * hcap);
    for (int a = 0; a < k; a++)
        for (int i = 0; i < T[a].cap; i++) {
            const int c = T[a].key[i];
            const double t = c > a ? LAB_PRICE(a, c, T[a].s[i]) : 0.0;
            if (c > a && t < 0) lab_jpush(&heap, &hlen, &hcap, (lab_join){t * (1.0 + noise * LAB_U()), t, a, c});
        }
    double E = *E_io;
    while (hlen > 0) {
        lab_join it = lab_jpop(heap, &hlen);
        int a = it.a, b = it.b;
        if (root[a] != a || root[b] != b) continue;
        int i = lab_slot(&T[a], b);
        if (T[a].key[i] != b || LAB_PRICE(a, b, T[a].s[i]) != it.s) continue;   // stale
        if (T[a].len < T[b].len) { int t = a; a = b; b = t; }   // b into the one with more neighbours
        T[a].key[lab_slot(&T[a], b)] = -2; T[a].len--;
        for (int j = 0; j < T[b].cap; j++) {
            const int c = T[b].key[j];
            if (c < 0 || c == a) continue;
            const double s = T[b].s[j];
            int l = lab_slot(&T[c], b);
            T[c].key[l] = -2; T[c].len--;
            lab_tadd(&T[c], a, s);
            lab_tadd(&T[a], c, s);
            if (U) continue;
            const int u = a < c ? a : c, v = a < c ? c : a;   // the sum as the smaller's table holds it (the stale test's)
            const double t = T[u].s[lab_slot(&T[u], v)];
            if (t < 0) lab_jpush(&heap, &hlen, &hcap, (lab_join){t * (1.0 + noise * LAB_U()), t, u, v});
        }
        if (U) {
            Sg[a] += Sg[b];
            for (int j = 0; j < T[a].cap; j++) {
                const int c = T[a].key[j];
                if (c < 0) continue;
                const int u = a < c ? a : c, v = a < c ? c : a;
                const double t = LAB_PRICE(u, v, T[u].s[lab_slot(&T[u], v)]);
                if (t < 0) lab_jpush(&heap, &hlen, &hcap, (lab_join){t * (1.0 + noise * LAB_U()), t, u, v});
            }
        }
        free(T[b].key); free(T[b].s); T[b].key = NULL; T[b].s = NULL; T[b].cap = T[b].len = 0;
        root[b] = a; merges++;
        E += it.s;
    }
#undef LAB_U
#undef LAB_PRICE
    free(Sg);
    for (int r = 0; r < n; r++) { int c = id[x[r]]; while (root[c] != c) c = root[c]; x[r] = val[c]; }
    *E_io = E;
    for (int c = 0; c < k; c++) { free(T[c].key); free(T[c].s); }
    free(T); free(id); free(val); free(root); free(heap);
    return merges;
}

// Kicks with repair (f = 0, or f = 1 with U and Sig given, else NULL): each kick moves a random variable and up to width - 1
// of its neighbours at its value to one value (a neighbour's, or an unused one), then descends at zero temperature from
// a queue of the moved variables and their neighbours (each takes its lowest move among its neighbours' values and one
// unused value while that lowers the energy; at most cap variables queued a kick; a kicked variable may not return to its
// old value, so the repair cannot undo the kick); the kick is undone unless the energy is not higher. A variable with more
// than big couplings is neither kicked with another nor re-priced (pricing a hub reads more than the rest of the kick).
// The call ends after the kick whose couplings read pass work (0: none), before a kick whose most steps (2 width + cap)
// would take the steps past most (> 0), or once the process CPU reaches cpu_end (> 0; read at the start and every
// LAB_CLOCK couplings). x, cnt (Sig) in place; E_io the energy, updated; done the kicks
// made. Returns the steps (variables priced).
long pfa_labels_kicks(int n, const int *ptr, const int *idx, const double *w, const double *U, int q, int *x, int *cnt,
                      double *Sig, long kicks, int width, long cap, int big, uint64_t seed, double *E_io, long work, long *done,
                      long most, double cpu_end) {
    uint64_t rng = seed | 1;
    double *acc = calloc(q, sizeof(double));
    long *seen = malloc(sizeof(long) * q), stamp = 0;
    int *list = malloc(sizeof(int) * (n + 1)), *logr = NULL, *loga = NULL, *queue = malloc(sizeof(int) * (cap > n ? cap : n));
    char *queued = calloc(n, 1);
    int *was = malloc(sizeof(int) * n), *kicked = malloc(sizeof(int) * (width > 0 ? width : 1));   // a kicked variable's old value
    for (int r = 0; r < n; r++) was[r] = -1;
    long lcap = 0, len = 0, steps = 0, ecap = 64, top = 0, read = 0, k = 0, tick = 0;
    int *empty = malloc(sizeof(int) * ecap);   // unused values, lazily (a value is checked when taken)
    for (int v = 0; v < q; v++) { seen[v] = -1; if (cnt[v] == 0) { if (top == ecap) { ecap *= 2; empty = realloc(empty, sizeof(int) * ecap); } empty[top++] = v; } }
    double E = *E_io;
#define LK_U(r) (U ? U[r] : 0.0)
#define LK_FRESH(out) { while (top > 0 && cnt[empty[top - 1]] != 0) top--; out = top > 0 ? empty[top - 1] : -1; }
#define LK_MOVE(r, b) { const int a_ = x[r]; \
        if (len == lcap) { lcap = lcap * 2 + 64; logr = realloc(logr, sizeof(int) * lcap); loga = realloc(loga, sizeof(int) * lcap); } \
        logr[len] = (r); loga[len] = a_; len++; \
        x[r] = (b); cnt[a_]--; cnt[b]++; if (U) { Sig[a_] -= U[r]; Sig[b] += U[r]; } \
        if (cnt[a_] == 0) { if (top == ecap) { ecap *= 2; empty = realloc(empty, sizeof(int) * ecap); } empty[top++] = a_; } }
    // the dE of moving r to b, J(r, .) in acc for the values seen at stamp
#define LK_DE(r, b) ((seen[b] == stamp ? acc[b] : 0.0) - (seen[x[r]] == stamp ? acc[x[r]] : 0.0) \
                     + (U ? U[r] * (Sig[b] - Sig[x[r]] + U[r]) : 0.0))
#define LK_SCAN(r) { stamp++; int m_ = 0; read += ptr[(r) + 1] - ptr[r]; \
        for (int e = ptr[r]; e < ptr[(r) + 1]; e++) { const int b_ = x[idx[e]]; \
            if (seen[b_] != stamp) { seen[b_] = stamp; acc[b_] = 0.0; list[m_++] = b_; } acc[b_] += w[e]; } \
        list[n] = m_; }
    for (k = 0; k < kicks && !(work > 0 && read >= work) && !(most > 0 && steps + 2L * width + cap > most); k++) {
        if (cpu_end > 0 && read >= tick) {
            if (cpu_now() >= cpu_end) break;
            tick = read + LAB_CLOCK;
        }
        len = 0;
        double d = 0.0;
        const int r = (int)(rng_next(&rng) % (uint64_t)n), a = x[r], deg = ptr[r + 1] - ptr[r];
        int b = -1;
        if (deg > 0 && rng_next(&rng) % 2) { b = x[idx[ptr[r] + (int)(rng_next(&rng) % (uint64_t)deg)]]; if (b == a) b = -1; }
        if (b < 0) { if (cnt[a] == 1) continue; LK_FRESH(b) if (b < 0) continue; }
        const int many = 1 + (int)(rng_next(&rng) % (uint64_t)width);
        int qh = 0, qt = 0, moved = 0;
        const int off = deg > 0 ? (int)(rng_next(&rng) % (uint64_t)deg) : 0;
        for (int i = -1; i < deg && moved < many; i++) {   // r, then neighbours at a from a random offset
            const int s = i < 0 ? r : idx[ptr[r] + (off + i) % deg];
            if (x[s] != a || (i >= 0 && (s == r || ptr[s + 1] - ptr[s] > big))) continue;
            if (cnt[x[s]] == 1 && cnt[b] == 0) continue;
            LK_SCAN(s)
            d += LK_DE(s, b);
            LK_MOVE(s, b)
            was[s] = a;
            kicked[moved++] = s; steps++;
            if (!queued[s]) { queued[s] = 1; queue[qt++] = s; }
            for (int e = ptr[s]; e < ptr[s + 1] && qt < cap; e++) if (!queued[idx[e]]) { queued[idx[e]] = 1; queue[qt++] = idx[e]; }
        }
        while (qh < qt) {
            const int s = queue[qh++];
            queued[s] = 0;
            if (ptr[s + 1] - ptr[s] > big) continue;
            steps++;
            LK_SCAN(s)
            const int sa = x[s];
            int pick = -1;
            double low = -1e-9;
            for (int i = 0; i < list[n]; i++) { const int c = list[i]; if (c == sa || c == was[s]) continue; const double t = LK_DE(s, c); if (t < low) { low = t; pick = c; } }
            if (cnt[sa] > 1) { int f; LK_FRESH(f) if (f >= 0 && f != was[s]) { const double t = LK_DE(s, f); if (t < low) { low = t; pick = f; } } }
            if (pick < 0) continue;
            d += low;
            LK_MOVE(s, pick)
            for (int e = ptr[s]; e < ptr[s + 1]; e++) {
                const int t = idx[e];
                if (!queued[t] && qt < cap) { queued[t] = 1; queue[qt++] = t; }
            }
        }
        for (int i = qh; i < qt; i++) queued[queue[i]] = 0;
        for (int i = 0; i < moved; i++) was[kicked[i]] = -1;
        if (d > 1e-9 * (1.0 + fabs(E))) {
            for (long i = len - 1; i >= 0; i--) {
                const int s = logr[i], c = x[s], o = loga[i];
                x[s] = o; cnt[c]--; cnt[o]++; if (U) { Sig[c] -= U[s]; Sig[o] += U[s]; }
                if (cnt[c] == 0) { if (top == ecap) { ecap *= 2; empty = realloc(empty, sizeof(int) * ecap); } empty[top++] = c; }
            }
        } else E += d;
    }
#undef LK_U
#undef LK_FRESH
#undef LK_MOVE
#undef LK_DE
#undef LK_SCAN
    *E_io = E;
    *done = k;
    free(acc); free(seen); free(list); free(logr); free(loga); free(queue); free(queued); free(empty); free(was); free(kicked);
    return steps;
}

// Swaps (f = 0, or f = 1 with U and Sig given, else NULL), over the variables in index order from `start` (wrapping):
// r moves to its lowest value among its neighbours' other than its own held by at most most variables (ties at
// random), even where that raises the energy; then each other variable at that value, in random order, to its lowest
// value among its neighbours' and one unused one, other than that value, where that lowers the energy, or leaves it
// level with probability 1/2; the whole kept unless it raised the energy (KaPoCE's node swapper). A variable with more
// than big couplings is not priced as one at the value r joined. The call ends after `passes` passes of n variables,
// after a pass that lowered the energy by at most stall, before a variable once the steps reach most (> 0), or once the
// process CPU reaches cpu_end (> 0; read at the start and every LAB_CLOCK couplings). x, cnt (Sig) in place; E_io the energy, updated; next the variable the next
// call would start from. Returns the steps (variables priced).
long pfa_labels_swaps(int n, const int *ptr, const int *idx, const double *w, const double *U, int q, int *x, int *cnt,
                      double *Sig, int passes, long cap, int start, int most, int big, double stall, uint64_t seed, double *E_io,
                      int *next, double cpu_end) {
    uint64_t rng = seed | 1;
    double *acc = calloc(q, sizeof(double));
    long *seen = malloc(sizeof(long) * q), stamp = 0;
    int *list = malloc(sizeof(int) * (n + 1)), *logr = NULL, *loga = NULL, *mem = malloc(sizeof(int) * (n + 1));
    int *head = malloc(sizeof(int) * q), *nxt = malloc(sizeof(int) * n), *prv = malloc(sizeof(int) * n);   // members of each value
    long lcap = 0, len = 0, steps = 0, ecap = 64, top = 0, read = 0, tick = 0;
    int *empty = malloc(sizeof(int) * ecap);   // unused values, lazily (a value is checked when taken)
    for (int v = 0; v < q; v++) { seen[v] = -1; head[v] = -1; if (cnt[v] == 0) { if (top == ecap) { ecap *= 2; empty = realloc(empty, sizeof(int) * ecap); } empty[top++] = v; } }
    for (int r = n - 1; r >= 0; r--) { const int a = x[r]; prv[r] = -1; nxt[r] = head[a]; if (head[a] >= 0) prv[head[a]] = r; head[a] = r; }
    double E = *E_io;
    int pass = 0;
#define LS_FRESH(out) { while (top > 0 && cnt[empty[top - 1]] != 0) top--; out = top > 0 ? empty[top - 1] : -1; }
#define LS_SET(r, b) { const int a_ = x[r]; \
        if (prv[r] >= 0) nxt[prv[r]] = nxt[r]; else head[a_] = nxt[r]; if (nxt[r] >= 0) prv[nxt[r]] = prv[r]; \
        prv[r] = -1; nxt[r] = head[b]; if (head[b] >= 0) prv[head[b]] = (r); head[b] = (r); \
        x[r] = (b); cnt[a_]--; cnt[b]++; if (U) { Sig[a_] -= U[r]; Sig[b] += U[r]; } \
        if (cnt[a_] == 0) { if (top == ecap) { ecap *= 2; empty = realloc(empty, sizeof(int) * ecap); } empty[top++] = a_; } }
#define LS_MOVE(r, b) { if (len == lcap) { lcap = lcap * 2 + 64; logr = realloc(logr, sizeof(int) * lcap); loga = realloc(loga, sizeof(int) * lcap); } \
        logr[len] = (r); loga[len] = x[r]; len++; LS_SET(r, b) }
#define LS_DE(r, b) ((seen[b] == stamp ? acc[b] : 0.0) - (seen[x[r]] == stamp ? acc[x[r]] : 0.0) \
                     + (U ? U[r] * (Sig[b] - Sig[x[r]] + U[r]) : 0.0))
#define LS_SCAN(r) { stamp++; int m_ = 0; read += ptr[(r) + 1] - ptr[r]; \
        for (int e = ptr[r]; e < ptr[(r) + 1]; e++) { const int b_ = x[idx[e]]; \
            if (seen[b_] != stamp) { seen[b_] = stamp; acc[b_] = 0.0; list[m_++] = b_; } acc[b_] += w[e]; } \
        list[n] = m_; }
    int r = start < 0 || start >= n ? 0 : start, stop = 0;
    for (; pass < passes && !stop; pass++) {
        const double before = E;
        for (int left = n; left > 0; left--, r = r + 1 == n ? 0 : r + 1) {
            if (cpu_end > 0 && read >= tick) {
                if (cpu_now() >= cpu_end) { stop = 1; break; }
                tick = read + LAB_CLOCK;
            }
            if (cap > 0 && steps >= cap) { stop = 1; break; }
            const int a = x[r];
            steps++;
            LS_SCAN(r)
            int b = -1, tied = 0;
            double low = INFINITY;
            for (int i = 0; i < list[n]; i++) {
                const int c = list[i];
                if (c == a || cnt[c] > most) continue;
                const double t = LS_DE(r, c);
                if (t < low - 1e-9) { low = t; b = c; tied = 1; }
                else if (t <= low + 1e-9 && rng_next(&rng) % (uint64_t)++tied == 0) b = c;
            }
            if (b < 0) continue;
            len = 0;
            double d = low;
            int m = 0;
            for (int s = head[b]; s >= 0; s = nxt[s]) mem[m++] = s;
            LS_MOVE(r, b)
            for (int i = m - 1; i > 0; i--) { const int j = (int)(rng_next(&rng) % (uint64_t)(i + 1)), t = mem[i]; mem[i] = mem[j]; mem[j] = t; }
            for (int i = 0; i < m; i++) {
                const int s = mem[i];
                if (ptr[s + 1] - ptr[s] > big) continue;
                steps++;
                LS_SCAN(s)
                int pick = -1, tie = 0;
                double lo = INFINITY;
                for (int j = 0; j < list[n]; j++) {
                    const int c = list[j];
                    if (c == b) continue;
                    const double t = LS_DE(s, c);
                    if (t < lo - 1e-9) { lo = t; pick = c; tie = 1; }
                    else if (t <= lo + 1e-9 && rng_next(&rng) % (uint64_t)++tie == 0) pick = c;
                }
                int f; LS_FRESH(f)
                if (f >= 0) {
                    const double t = LS_DE(s, f);
                    if (t < lo - 1e-9) { lo = t; pick = f; tie = 1; }
                    else if (t <= lo + 1e-9 && rng_next(&rng) % (uint64_t)++tie == 0) pick = f;
                }
                if (pick < 0 || lo > 1e-9 || (lo >= -1e-9 && rng_next(&rng) % 2)) continue;
                d += lo;
                LS_MOVE(s, pick)
            }
            if (d > 1e-9 * (1.0 + fabs(E)))
                for (long i = len - 1; i >= 0; i--) { const int s = logr[i]; LS_SET(s, loga[i]) }
            else E += d;
        }
        if (!stop && before - E <= stall) stop = 1;
    }
#undef LS_FRESH
#undef LS_SET
#undef LS_MOVE
#undef LS_DE
#undef LS_SCAN
    *E_io = E;
    *next = r;
    free(acc); free(seen); free(list); free(logr); free(loga); free(mem); free(head); free(nxt); free(prv); free(empty);
    return steps;
}

// The sum of the couplings w of the pairs at the same value (x[r] == x[idx[j]] in r's row), in CSR order, by numpy's
// float64 sum of that sequence (0.0 plus its pairwise summation: blocks of at most 128 in 8 running sums, halves split
// at a multiple of 8), so the result is numpy's to the bit; read from the rows, nothing stored.
typedef struct { const int *ptr, *idx, *x; const double *w; int r; long j; } LabSame;
static inline double lab_same_next(LabSame *c) {
    for (;;) {
        while (c->j == c->ptr[c->r + 1]) c->r++;
        const long j = c->j++;
        if (c->x[c->idx[j]] == c->x[c->r]) return c->w[j];
    }
}
static double lab_same_pairwise(LabSame *c, long n) {
    if (n < 8) {
        double res = 0.;
        for (long i = 0; i < n; i++) res += lab_same_next(c);
        return res;
    }
    if (n <= 128) {
        double a[128], r[8], res;
        for (long i = 0; i < n; i++) a[i] = lab_same_next(c);
        for (int t = 0; t < 8; t++) r[t] = a[t];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) for (int t = 0; t < 8; t++) r[t] += a[i + t];
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    long n2 = n / 2;
    n2 -= n2 % 8;
    const double lo = lab_same_pairwise(c, n2);
    return lo + lab_same_pairwise(c, n - n2);
}
double pfa_labels_same_sum(int n, const int *ptr, const int *idx, const double *w, const int *x) {
    long k = 0;
    for (int r = 0; r < n; r++) {
        const int a = x[r];
        for (int j = ptr[r]; j < ptr[r + 1]; j++) k += x[idx[j]] == a;
    }
    LabSame c = {ptr, idx, x, w, 0, ptr[0]};
    return 0.0 + lab_same_pairwise(&c, k);
}

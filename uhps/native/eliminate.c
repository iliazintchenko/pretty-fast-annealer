// UHPS dead-end elimination for categorical problems (included by uhps.c): removes values that no optimum
// needs, before the anneal. Value a of variable r is removed when another allowed value b of r has
//     d(a, b) = f(a) - f(b) + sum over the neighbours s of r of  min over the allowed c of s of (T(a, c) - T(b, c))  >=  0
// with f the fields and T the couplings: b is then at least as good as a whatever the other variables do, so every
// state that uses a has one of no higher energy that does not, and an optimum always remains. Removing a value of s
// takes it out of the minima of the neighbours of s, which can make more of their values removable, so the
// variables whose neighbours lost a value are tested again until nothing changes.
//   - Slots and first[] are as in sparse_categorical.c: value v > 0 of variable r is slot
//     first[r] + v - 1, value 0 has no slot, no field and no couplings. alive[first[r] + r + v] says whether value v
//     of r is allowed, v = 0 .. first[r + 1] - first[r].
//   - Couplings are read as there: the neighbours of r are adj[vptr[r] .. vptr[r + 1]), the line of a slot k of r is
//     vals[rows[r] + (k - first[r]) * len[r] ..), and its couplings to the slots of neighbour adj[e] start at seg[e]
//     in that line. An n x n array is the same with rows[r] = first[r] * n, len[r] = n and seg[e] = first[adj[e]].
//   - d(a, b) is summed so that a pair that fails is dropped early. It starts at E(a) - E(b), the energies of the
//     two values with every neighbour at its lowest allowed value: one sum per value, not per pair. Each neighbour
//     then lowers it from its term in that state to its minimum. Once below 0 it stays there, so the pair is
//     dropped, and the neighbour that took it there is read first from then on.
// alive is set here. Returns the number of values removed.
#include <float.h>
#include "common.c"

// Subtraction preserves order, but two different differences can round to the same value.
static int elim_less(double a, double b, double x, double y) {
    if (a - b != x - y) return a - b < x - y;
    if (a == x) return b > y;
    ExactSum s = {0};
    exact_add(s, a); exact_add(s, -b); exact_add(s, -x); exact_add(s, y);
    return exact_negative(s);
}

// Resolve a close comparison from the original terms, including the two sides of each minimum.
static int elim_exact(double fa, double fb, const double *A, const double *B, int e0, int e1,
                      const int *adj, const int64_t *seg, const int *first, const char *alive) {
    if (!isfinite(fa) || !isfinite(fb)) return 0;
    ExactSum sum = {0};
    exact_add(sum, fa); exact_add(sum, -fb);
    for (int j = e0; j < e1; j++) {
        int s = adj[j], n = first[s + 1] - first[s];
        const char *live = alive + first[s] + s;
        int found = live[0];
        double x = 0, y = 0;
        for (int v = 1; v <= n; v++) if (live[v]) {
            double a = A[seg[j] + v - 1], b = B[seg[j] + v - 1];
            if (!isfinite(a) || !isfinite(b)) return 0;
            if (!found || elim_less(a, b, x, y)) { x = a; y = b; found = 1; }
        }
        exact_add(sum, x); exact_add(sum, -y);
    }
    return !exact_negative(sum);
}

// A single allowed value can disprove dominance. Try the last such witness first for the same
// row and neighbour. Only a pair still in contention needs the exact minimum for the next term.
static inline double elim_bound(const double *A, const double *B, const char *live, int n,
                                double u, double d, int *witness) {
    int w = *witness;
    if (w >= 0) {
        double t = d + ((w ? A[w - 1] - B[w - 1] : 0.0) - u);
        if (t < 0) return t;
    }
    double best = 0;
    for (int v = 0; v <= n; v++) if (live[v]) {
        double t = (v ? A[v - 1] - B[v - 1] : 0.0) - u;
        if (t < best) {
            best = t;
            if (d + t < 0) { *witness = v; return d + t; }
        }
    }
    return d + best;
}

// Ordered set of variables. Each higher level marks the nonempty words below it.
static void elim_mark(uint64_t **set, int top, int r) {
    for (int d = 0; d <= top; d++, r /= 64) {
        uint64_t *word = &set[d][r / 64], old = *word;
        *word |= UINT64_C(1) << (r % 64);
        if (old) break;
    }
}

static int elim_pop(uint64_t **set, int top) {
    int r = 0;
    for (int d = top; d >= 0; d--) r = r * 64 + __builtin_ctzll(set[d][r]);
    for (int d = 0, i = r; d <= top; d++, i /= 64) {
        uint64_t *word = &set[d][i / 64];
        *word &= *word - 1;   // the least bit at every level leads to r
        if (*word) break;
    }
    return r;
}

long uhps_eliminate(const int *first, int V, const int *vptr, const int *adj, const int64_t *seg, const int64_t *rows,
                   const int64_t *len, const double *vals, const double *fields, char *alive) {
    long removed = 0;
    int qmax = 0;
    int64_t lmax = 0;
    for (int r = 0; r < V; r++) {
        int lo = first[r], q = first[r + 1] - lo + 1;
        char *live = alive + lo + r;
        if (vptr[r] == vptr[r + 1]) {
            // An isolate keeps its first minimum, including the implicit zero.
            int best = 0;
            double least = 0;
            for (int v = 1; v < q; v++) {
                double f = fields[lo + v - 1];
                if (f < least) { least = f; best = v; }
            }
            memset(live, 0, q);
            live[best] = 1;
            removed += q - 1;
            continue;
        }
        memset(live, 1, q);
        if (q > qmax) qmax = q;
        if (len[r] > lmax) lmax = len[r];
    }
    if (!qmax) return removed;
    double *zero = calloc(lmax + 1, sizeof(double));   // the line of value 0
    double *E = malloc(sizeof(double) * qmax);         // energy of each allowed value of r, neighbours at their lowest
    int *val = malloc(sizeof(int) * qmax);             // the allowed values of r
    int *low = calloc(V, sizeof(int));                 // the lowest allowed value of each variable
    int *ord = malloc(sizeof(int) * (vptr[V] + 1));    // the neighbours of each variable in the order they are read
    for (int e = 0; e < vptr[V]; e++) ord[e] = e;
    uint64_t *dirty[2][6];   // six levels cover all int32 indices
    int top = 0;
    for (int n = V; ; top++) {
        n = 1 + (n - 1) / 64;
        dirty[0][top] = calloc(2 * n, sizeof(uint64_t));
        dirty[1][top] = dirty[0][top] + n;
        if (n == 1) break;
    }
    for (int r = 0; r < V; r++) if (vptr[r] != vptr[r + 1]) elim_mark(dirty[0], top, r);
    for (int sweep = 0; *dirty[sweep][top]; sweep ^= 1) {
        while (*dirty[sweep][top]) {
            int r = elim_pop(dirty[sweep], top);
            const int lo = first[r], q = first[r + 1] - lo + 1, base = lo + r, e0 = vptr[r], e1 = vptr[r + 1];
            int k = 0, gone = 0;
            for (int v = 0; v < q; v++) if (alive[base + v]) val[k++] = v;
            if (k < 2) continue;
            double scale = 0;
            for (int i = 0; i < k; i++) {
                const int v = val[i];
                const double *L = v ? vals + rows[r] + (int64_t)(v - 1) * len[r] : zero;
                double e = v ? fields[lo + v - 1] : 0.0;
                double mag = fabs(e);
                for (int j = e0; j < e1; j++) {
                    int c = low[adj[j]];
                    if (c) { double t = L[seg[j] + c - 1]; e += t; mag += fabs(t); }
                }
                if (mag > scale) scale = mag;
                E[i] = e;
            }
            // Each initial sum has absolute mass at most scale. The corrections only decrease d,
            // so near a zero crossing their total magnitude is at most twice that, up to rounding.
            // Allow for both sums, the subtractions in each correction and its addition to d.
            double err = 16 * DBL_EPSILON * (1.0 + e1 - e0) * (scale + scale);
            for (int ia = k - 1; ia >= 0; ia--) {   // highest value first, so of equal values the lowest stays
                const int a = val[ia];
                const double *La = a ? vals + rows[r] + (int64_t)(a - 1) * len[r] : zero;
                int witness = -1;
                for (int ib = 0; ib < k; ib++) {
                    const int b = val[ib];
                    double d = E[ia] - E[ib];
                    if (ib == ia || !alive[base + b] || (isfinite(d) && d < -err)) continue;
                    const double *Lb = b ? vals + rows[r] + (int64_t)(b - 1) * len[r] : zero;
                    for (int p = e0; p < e1 && d >= 0.0; p++) {
                        const int j = ord[p], s = adj[j], c = low[s];
                        const double *A = La + seg[j], *B = Lb + seg[j];
                        int w = p == e0 ? witness : -1;
                        d = elim_bound(A, B, alive + first[s] + s, first[s + 1] - first[s],
                                       c ? A[c - 1] - B[c - 1] : 0.0, d, &w);
                        if (d < 0.0) { ord[p] = ord[e0]; ord[e0] = j; witness = w; }
                    }
                    if (isfinite(d) && fabs(d) > err ? d > 0.0 :
                        elim_exact(a ? fields[lo + a - 1] : 0, b ? fields[lo + b - 1] : 0,
                                   La, Lb, e0, e1, adj, seg, first, alive)) {
                        alive[base + a] = 0; removed++; gone = 1;
                        while (!alive[base + low[r]]) low[r]++;
                        break;
                    }
                }
            }
            // Preserve ascending tie order. Only neighbours already passed wait for the next sweep.
            if (gone) for (int j = e0; j < e1; j++) {
                int s = adj[j];
                elim_mark(dirty[sweep ^ (s <= r)], top, s);
            }
        }
    }
    for (int d = 0; d <= top; d++) free(dirty[0][d]);
    free(zero); free(E); free(val); free(low); free(ord);
    return removed;
}

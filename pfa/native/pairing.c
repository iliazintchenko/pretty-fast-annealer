// The stages of a level's pairing (anneal.py's _pairing) on couplings in compressed rows (row starts, columns, the
// attraction of each coupling); mate[v] is v's partner, -1 while free. The orders are drawn by the caller. Then the
// take of a level's fragment moves (anneal.py's _mended), and the cyclic exchanges' pair runs (_Ring.pair_run).

// Each free variable in order with its free neighbour of most attraction (> 0; the first in its row on ties).
void pfa_pair_attract(int n, const int64_t *ptr, const int *col, const double *key, const int64_t *order,
                      int64_t *mate) {
    for (int i = 0; i < n; i++) {
        int64_t u = order[i], best = -1;
        if (mate[u] >= 0) continue;
        double most = 0.0;
        for (int64_t e = ptr[u]; e < ptr[u + 1]; e++) {
            int64_t c = col[e];
            if (mate[c] < 0 && key[e] > 0.0 && c != u && (best < 0 || key[e] > most)) { best = c; most = key[e]; }
        }
        if (best >= 0) { mate[u] = best; mate[best] = u; }
    }
}

// The couplings (u[i], v[i]) in order, each pair taken while both are free.
void pfa_pair_greedy(int64_t m, const int64_t *u, const int64_t *v, int64_t *mate) {
    for (int64_t i = 0; i < m; i++)
        if (mate[u[i]] < 0 && mate[v[i]] < 0) { mate[u[i]] = v[i]; mate[v[i]] = u[i]; }
}

// Each free variable in order paired by an augmenting path of attracting couplings, at most depth exchanges long,
// found breadth first: each pair on the path gives up its member to the variable before it.
void pfa_pair_augment(int n, const int64_t *ptr, const int *col, const double *key, int64_t m, const int64_t *order,
                      int64_t *mate, int depth) {
    int *seen = calloc(n, sizeof(int));
    int64_t *px = malloc(n * sizeof(int64_t)), *pv = malloc(n * sizeof(int64_t));
    int64_t *front = malloc(n * sizeof(int64_t)), *next = malloc(n * sizeof(int64_t));
    for (int64_t i = 0; i < m; i++) {
        int64_t u = order[i], nf = 1;
        if (mate[u] >= 0) continue;
        int stamp = (int)i + 1, found = 0;
        seen[u] = stamp; px[u] = -1; front[0] = u;
        for (int d = 0; d < depth && !found && nf; d++) {
            int64_t nn = 0;
            for (int64_t f = 0; f < nf && !found; f++) {
                int64_t x = front[f];
                for (int64_t e = ptr[x]; e < ptr[x + 1]; e++) {
                    int64_t v = col[e];
                    if (key[e] <= 0.0 || seen[v] == stamp) continue;
                    seen[v] = stamp;
                    if (mate[v] < 0) {   // free: the path's end
                        for (;;) {
                            int64_t before = px[x], bv = pv[x];
                            mate[x] = v; mate[v] = x;
                            if (before < 0) break;
                            x = before; v = bv;
                        }
                        found = 1;
                        break;
                    }
                    int64_t w = mate[v];
                    if (seen[w] != stamp) { seen[w] = stamp; px[w] = x; pv[w] = v; next[nn++] = w; }
                }
            }
            int64_t *t = front; front = next; next = t; nf = nn;
        }
    }
    free(seen); free(px); free(pv); free(front); free(next);
}

// Each free variable in order paired with the nearest free variable over any coupling (the least index among the
// nearest), at most hops couplings away; with same, only one at the same value in x.
void pfa_pair_near(int n, const int64_t *ptr, const int *col, int64_t m, const int64_t *order, int64_t *mate,
                   const int *x, int same, int hops) {
    int *seen = calloc(n, sizeof(int));
    int64_t *front = malloc(n * sizeof(int64_t)), *next = malloc(n * sizeof(int64_t));
    for (int64_t i = 0; i < m; i++) {
        int64_t u = order[i], nf = 1;
        if (mate[u] >= 0) continue;
        int stamp = (int)i + 1;
        seen[u] = stamp; front[0] = u;
        for (int h = 0; h < hops; h++) {
            int64_t nn = 0, best = -1;
            for (int64_t f = 0; f < nf; f++)
                for (int64_t e = ptr[front[f]]; e < ptr[front[f] + 1]; e++) {
                    int64_t v = col[e];
                    if (seen[v] == stamp) continue;
                    seen[v] = stamp;
                    next[nn++] = v;
                    if (mate[v] < 0 && (!same || x[v] == x[u]) && (best < 0 || v < best)) best = v;
                }
            if (!nn) break;
            if (best >= 0) { mate[u] = best; mate[best] = u; break; }
            int64_t *t = front; front = next; next = t; nf = nn;
        }
    }
    free(seen); free(front); free(next);
}

// flag[e] = 1 where coupling e's two variables share a neighbour (the coupling lies in a triangle), read once a
// coupling: in the row of the variable of more couplings (the larger index on ties); the other entry and the
// couplings in no triangle 0. Each coupling scans the shorter row.
void pfa_pair_support(int n, const int64_t *ptr, const int *col, uint8_t *flag) {
    int64_t *mark = malloc(n * sizeof(int64_t));
    for (int i = 0; i < n; i++) mark[i] = -1;
    for (int64_t u = 0; u < n; u++) {
        const int64_t du = ptr[u + 1] - ptr[u];
        for (int64_t e = ptr[u]; e < ptr[u + 1]; e++) mark[col[e]] = u;
        for (int64_t e = ptr[u]; e < ptr[u + 1]; e++) {
            const int64_t v = col[e], dv = ptr[v + 1] - ptr[v];
            flag[e] = 0;
            if (dv > du || (dv == du && v > u)) continue;
            for (int64_t f = ptr[v]; f < ptr[v + 1]; f++)
                if (col[f] != u && col[f] != v && mark[col[f]] == u) { flag[e] = 1; break; }
        }
    }
    free(mark);
}

// numpy's sum of a[0 .. n) bit for bit (add.reduce of a contiguous double array: 0 plus a pairwise sum, its blocks
// of at most 128 summed by 8 accumulators)
static double np_pairwise(const double *a, int64_t n) {
    if (n < 8) { double r = 0.0; for (int64_t i = 0; i < n; i++) r += a[i]; return r; }
    if (n > 128) { int64_t h = n / 2; h -= h % 8; return np_pairwise(a, h) + np_pairwise(a + h, n - h); }
    double r[8];
    int64_t i;
    for (int j = 0; j < 8; j++) r[j] = a[j];
    for (i = 8; i < n - n % 8; i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];
    double t = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) t += a[i];
    return t;
}

typedef struct { double k; int64_t v; } MendItem;   // a candidate: minus its gain, the variable

static inline int mend_less(MendItem p, MendItem q) { return p.k < q.k || (p.k == q.k && p.v < q.v); }

static void mend_push(MendItem **h, int64_t *nh, int64_t *cap, MendItem it) {
    if (*nh == *cap) { *cap = 2 * *cap + 16; *h = realloc(*h, *cap * sizeof(MendItem)); }
    int64_t i = (*nh)++;
    while (i > 0 && mend_less(it, (*h)[(i - 1) / 2])) { (*h)[i] = (*h)[(i - 1) / 2]; i = (i - 1) / 2; }
    (*h)[i] = it;
}

static MendItem mend_pop(MendItem *h, int64_t *nh) {
    MendItem top = h[0], last = h[--*nh];
    int64_t i = 0;
    for (;;) {
        int64_t c = 2 * i + 1;
        if (c >= *nh) break;
        if (c + 1 < *nh && mend_less(h[c + 1], h[c])) c++;
        if (!mend_less(h[c], last)) break;
        h[i] = h[c]; i = c;
    }
    if (*nh) h[i] = last;
    return top;
}

// y: the state with a fragment moved from value a to b. Variables at b in x and y go to a, the most gain first (their
// coupling to a less their coupling to b, in y; equal gains, the least index), until size are taken or none is left:
// first those of front[0 .. nf) at gains g, then each taken variable's neighbours at b in x and y at their gains then.
// gain: n doubles of scratch. The variables taken go to took (size of them at most), in the order taken. Returns the
// number taken.
int64_t pfa_mend_take(const int64_t *ptr, const int *col, const double *w, const int *x, int *y, int a, int b,
                      int64_t size, int64_t nf, const int64_t *front, const double *g, double *gain, int64_t *took) {
    int64_t nh = 0, cap = nf + 16, taken = 0, room = 0;
    MendItem *h = malloc(cap * sizeof(MendItem));
    double *wa = NULL, *wb = NULL;
    for (int64_t i = 0; i < nf; i++) { gain[front[i]] = g[i]; mend_push(&h, &nh, &cap, (MendItem){-g[i], front[i]}); }
    while (taken < size && nh) {
        MendItem it = mend_pop(h, &nh);
        int64_t v = it.v;
        if (y[v] != b || -it.k != gain[v]) continue;
        y[v] = a;
        took[taken++] = v;
        for (int64_t e = ptr[v]; e < ptr[v + 1]; e++) {
            int64_t u = col[e];
            if (y[u] != b || x[u] != b) continue;
            int64_t d = ptr[u + 1] - ptr[u], na = 0, nb = 0;
            if (d > room) {
                room = 2 * d;
                wa = realloc(wa, room * sizeof(double)); wb = realloc(wb, room * sizeof(double));
            }
            for (int64_t f = ptr[u]; f < ptr[u + 1]; f++) {
                if (y[col[f]] == a) wa[na++] = w[f];
                else if (y[col[f]] == b) wb[nb++] = w[f];
            }
            gain[u] = np_pairwise(wa, na) - np_pairwise(wb, nb);
            mend_push(&h, &nh, &cap, (MendItem){-gain[u], u});
        }
    }
    free(h); free(wa); free(wb);
    return taken;
}

// The best single move between each two values: for each value a held and each b, the variable at a of the least
// gain F[r][b] - F[r][a] (the least index among equal ones) into B[a][b], that gain into W[a][b]; W[a][a] is inf and
// B[a][a] the least variable at a. Values not held keep W inf and B 0. One pass over the variables in order: the
// first variable at a value sets its row, a later one replaces an entry only when strictly lower.
void pfa_balance_best(int64_t n, int q, const double *F, const int *x, double *W, int64_t *B) {
    char *seen = calloc(q, 1);
    for (int64_t i = 0; i < (int64_t)q * q; i++) { W[i] = __builtin_inf(); B[i] = 0; }
    for (int64_t r = 0; r < n; r++) {
        const int a = x[r];
        const double *Fr = F + r * q, fa = Fr[a];
        double *Wa = W + (int64_t)a * q; int64_t *Ba = B + (int64_t)a * q;
        for (int b = 0; b < q; b++) {
            const double g = b == a ? INFINITY : Fr[b] - fa;
            if (!seen[a] || g < Wa[b]) { Wa[b] = g; Ba[b] = r; }
        }
        seen[a] = 1;
    }
    free(seen);
}

// Bellman-Ford from all excesses. Field costs read a snapshot per pass and must improve it by
// more than the tolerance. Integral cuts relax in place (prev == dist). Start with the preferred
// shortage b for ties. Return the path in reverse, just the shortage on a cycle or missing path.
int pfa_balance_path(int q, const double *W, const int64_t *excess, int b,
                     double *dist, double *prev, int *from, int *path) {
    for (int i = 0; i < q; i++) { dist[i] = excess[i] > 0 ? 0 : INFINITY; from[i] = -1; }
    for (int t = 1; t < q; t++) {
        int changed = 0;
        if (prev != dist) memcpy(prev, dist, q * sizeof(double));
        for (int i = 0; i < q; i++) if (prev[i] < INFINITY) {
            for (int j = 0; j < q; j++) {
                double d = prev[i] + W[(size_t)i * q + j];
                if (d < dist[j] && (prev == dist || d < prev[j] - 1e-12)) {
                    dist[j] = d; from[j] = i; changed = 1;
                }
            }
        }
        if (!changed) break;
    }
    for (int j = 0; j < q; j++) if (excess[j] < 0 && dist[j] < dist[b]) b = j;
    if (!isfinite(dist[b])) { path[0] = b; return 1; }
    for (int t = 0; t < q && b >= 0; t++, b = from[b]) {
        path[t] = b;
        if (excess[b] > 0) return t + 1;
    }
    return 1;
}

// First minimizer of the cost of reaching t via m, given the costs d of reaching each m.
static int ring_prev(int q, const double *W, const double *d, int t) {
    double best = INFINITY;
    int p = 0;
    for (int m = 0; m < q; m++) {
        double v = d[m] + W[(size_t)m * q + t];
        if (v < best) { best = v; p = m; }
    }
    return p;
}

// The cheapest negative closed walk, ties by length then start. For one start s keep just its row of each
// min-plus power. Close each walk at s directly. Recover the rest of the path only for a winning walk.
int pfa_ring_walk(int q, const double *W, int longest, double *rows, int *walk) {
    double best = 0.0;
    int len = 0;
    for (int s = 0; s < q; s++) {
        const double *first = W + (size_t)s * q, *d = first;
        for (int l = 2; l <= longest; l++) {
            int p = ring_prev(q, W, d, s);
            double cost = d[p] + W[(size_t)p * q + s];
            if (cost < best || (cost == best && l < len)) {
                best = cost;
                len = l;
                walk[0] = s;
                walk[l - 1] = p;
                for (int i = l - 2; i > 0; i--) {
                    const double *prev = i == 1 ? first : rows + (size_t)(i - 2) * q;
                    walk[i] = ring_prev(q, W, prev, walk[i + 1]);
                }
            }
            if (l == longest) break;
            double *next = rows + (size_t)(l - 2) * q;
            for (int t = 0; t < q; t++) next[t] = INFINITY;
            for (int m = 0; m < q; m++) {
                if (d[m] == INFINITY) continue;
                const double *w = W + (size_t)m * q;
                for (int t = 0; t < q; t++) {
                    double v = d[m] + w[t];
                    if (v < next[t]) next[t] = v;
                }
            }
            d = next;
        }
    }
    return len;
}

// A heap of (gain, variable) ordered as Python's tuples, by gain then variable, made and read as Python's heapq makes
// and reads a list: a push sifts the new last item up; a pop moves the last item to the root, takes the smaller child
// up to a leaf, and sifts the item up from there. The same pushes and pops leave the same items in the same places.
typedef struct { double g; int64_t v; } RingItem;
static inline int ring_less(RingItem p, RingItem q) { return p.g == q.g ? p.v < q.v : p.g < q.g; }

static void ring_down(RingItem *h, int64_t start, int64_t pos) {   // heapq's _siftdown
    RingItem it = h[pos];
    while (pos > start) {
        int64_t par = (pos - 1) >> 1;
        if (!ring_less(it, h[par])) break;
        h[pos] = h[par]; pos = par;
    }
    h[pos] = it;
}

static void ring_push(RingItem **h, int64_t *nh, int64_t *cap, RingItem it) {
    if (*nh == *cap) { *cap = 2 * *cap + 16; *h = realloc(*h, *cap * sizeof(RingItem)); }
    (*h)[(*nh)++] = it;
    ring_down(*h, 0, *nh - 1);
}

static RingItem ring_pop(RingItem *h, int64_t *nh) {   // heapq's heappop and _siftup
    RingItem last = h[--*nh];
    if (*nh == 0) return last;
    RingItem top = h[0];
    int64_t pos = 0, child = 1, end = *nh;
    while (child < end) {
        if (child + 1 < end && !ring_less(h[child], h[child + 1])) child++;
        h[pos] = h[child]; pos = child; child = 2 * pos + 1;
    }
    h[pos] = last;
    ring_down(h, 0, pos);
    return top;
}

// _Ring.move: v to value t; F (n x q) of its neighbours by its couplings times the table's change, the energy by the
// move's dE read before. Returns the dE.
static double ring_move(int q, const int64_t *ptr, const int *col, const double *w, const double *T, int *x,
                        double *F, double *energy, double *diff, int64_t v, int t) {
    const int a = x[v];
    const double de = F[v * q + t] - F[v * q + a];
    for (int k = 0; k < q; k++) diff[k] = T[(int64_t)t * q + k] - T[(int64_t)a * q + k];
    for (int64_t e = ptr[v]; e < ptr[v + 1]; e++) {
        double *Fu = F + (int64_t)col[e] * q;
        for (int k = 0; k < q; k++) Fu[k] += w[e] * diff[k];
    }
    x[v] = t;
    *energy += de;
    return de;
}

// _Ring.pair_run between values a and b from the state (x, F, energy; rolled back at its end, as _Ring.move rolls
// back): moves alternate a -> b and b -> a, each the unmoved variable of most gain, from the ns starts (at a or b)
// and their neighbours at a or b as they come, until stop moves after the last best or cap moves. The moves go into
// done_v (variable) and done_s (the value it left), cap each; out: the best gain with one more variable at b, and the
// best with the counts kept; lens: their moves' counts. moved: n bytes of scratch, zero, left zero. Returns the
// moves made.
int64_t pfa_ring_run(int q, const int64_t *ptr, const int *col, const double *w, const double *T, int *x, double *F,
                     double *energy, int a, int b, int64_t ns, const int64_t *starts, int64_t stop, int64_t cap,
                     int *done_v, int *done_s, double *out, int64_t *lens, uint8_t *moved) {
    RingItem *h[2] = {NULL, NULL};
    int64_t nh[2] = {0, 0}, hc[2] = {0, 0};
    double *diff = malloc(sizeof(double) * q);
    for (int side = 0; side < 2; side++) {   // the starts at a (then b) by gain then variable: a heap as it stands
        const int s = side ? b : a, o = side ? a : b;
        for (int64_t i = 0; i < ns; i++) {
            const int64_t v = starts[i];
            if ((x[v] == a) != !side) continue;
            if (nh[side] == hc[side]) {
                hc[side] = 2 * hc[side] + 16;
                h[side] = realloc(h[side], hc[side] * sizeof(RingItem));
            }
            h[side][nh[side]++] = (RingItem){F[v * q + o] - F[v * q + s], v};
        }
        for (int64_t i = 1; i < nh[side]; i++) {   // insertion sort: stable, and the pairs are distinct
            RingItem it = h[side][i];
            int64_t j = i;
            while (j > 0 && ring_less(it, h[side][j - 1])) { h[side][j] = h[side][j - 1]; j--; }
            h[side][j] = it;
        }
    }
    int64_t done = 0, since = 0, l1 = 0, l0 = 0;
    double total = 0.0, best1 = __builtin_inf(), best0 = 0.0;
    int side = 0;   // 0: a, 1: b
    while (done < cap && since < stop) {
        const int s = side ? b : a, o = side ? a : b;
        int64_t v = -1;
        while (nh[side]) {
            RingItem it = ring_pop(h[side], &nh[side]);
            const int64_t u = it.v;
            if (moved[u] || x[u] != s) continue;
            const double g = F[u * q + o] - F[u * q + s];
            if (it.g != g) { ring_push(&h[side], &nh[side], &hc[side], (RingItem){g, u}); continue; }
            v = u;
            break;
        }
        if (v < 0) break;
        total += ring_move(q, ptr, col, w, T, x, F, energy, diff, v, o);
        moved[v] = 1;
        done_v[done] = (int)v; done_s[done] = s; done++;
        for (int64_t e = ptr[v]; e < ptr[v + 1]; e++) {
            const int64_t u = col[e];
            const int su = x[u];
            if (!moved[u] && (su == a || su == b)) {
                const int t = su == a ? b : a, k = su == a ? 0 : 1;
                ring_push(&h[k], &nh[k], &hc[k], (RingItem){F[u * q + t] - F[u * q + su], u});
            }
        }
        since++;
        if (done % 2 == 1 && total < best1 - 1e-12) { best1 = total; l1 = done; since = 0; }
        else if (done % 2 == 0 && total < best0 - 1e-12) { best0 = total; l0 = done; since = 0; }
        side = !side;
    }
    for (int64_t i = done - 1; i >= 0; i--) ring_move(q, ptr, col, w, T, x, F, energy, diff, done_v[i], done_s[i]);
    for (int64_t i = 0; i < done; i++) moved[done_v[i]] = 0;
    out[0] = best1; out[1] = best0; lens[0] = l1; lens[1] = l0;
    free(h[0]); free(h[1]); free(diff);
    return done;
}

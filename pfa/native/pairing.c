// The stages of a level's pairing (anneal.py's _pairing) on couplings in compressed rows (row starts, columns, the
// attraction of each coupling); mate[v] is v's partner, -1 while free. The orders are drawn by the caller. Then the
// take of a level's fragment moves (anneal.py's _mended).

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
// gain: n doubles of scratch. Returns the number taken.
int64_t pfa_mend_take(const int64_t *ptr, const int *col, const double *w, const int *x, int *y, int a, int b,
                      int64_t size, int64_t nf, const int64_t *front, const double *g, double *gain) {
    int64_t nh = 0, cap = nf + 16, taken = 0, room = 0;
    MendItem *h = malloc(cap * sizeof(MendItem));
    double *wa = NULL, *wb = NULL;
    for (int64_t i = 0; i < nf; i++) { gain[front[i]] = g[i]; mend_push(&h, &nh, &cap, (MendItem){-g[i], front[i]}); }
    while (taken < size && nh) {
        MendItem it = mend_pop(h, &nh);
        int64_t v = it.v;
        if (y[v] != b || -it.k != gain[v]) continue;
        y[v] = a;
        taken++;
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

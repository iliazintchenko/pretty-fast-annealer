// The stages of a level's pairing (anneal.py's _pairing) on couplings in compressed rows (row starts, columns, the
// attraction of each coupling); mate[v] is v's partner, -1 while free. The orders are drawn by the caller.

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

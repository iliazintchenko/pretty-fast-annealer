// Weighted levels for balanced graph cuts. A vertex that finds no mate stays free, so a level can
// represent sparse boundaries without pairing unrelated vertices or fixing any block in advance.
// The queues are hypart.c's heap (HE, heap_push, heap_pop), which uhps.c includes first.
#define GP_K 16   // the most blocks

typedef struct {
    int n, *p, *v, *w, *size, *map, *x;
} GPGraph;

static void gp_free(GPGraph g) {
    free(g.p); free(g.v); free(g.w); free(g.size); free(g.x); free(g.map);
}

// Accumulate a whole row at once so that parallel edges need no sort.
static GPGraph gp_merge(GPGraph g, int l) {
    int n = g.n, m = g.p[n], *map = g.map;
    int *head = malloc(l * sizeof(int)), *next = malloc(n * sizeof(int));
    for (int i = 0; i < l; i++) head[i] = -1;
    for (int v = 0; v < n; v++) { next[v] = head[map[v]]; head[map[v]] = v; }
    GPGraph h = {.n=l};
    int t = 0;
    h.p = malloc((l + 1) * sizeof(int)); h.v = malloc(m * sizeof(int)); h.w = malloc(m * sizeof(int));
    h.size = calloc(l, sizeof(int)); h.x = calloc(l, sizeof(int)); h.map = calloc(l, sizeof(int));
    for (int i = 0; i < l; i++) {
        h.p[i] = t;
        for (int u = head[i]; u >= 0; u = next[u]) {
            h.size[i] += g.size[u]; h.x[i] = g.x[u];
            for (int j = g.p[u]; j < g.p[u + 1]; j++) {
                int b = map[g.v[j]];
                if (b == i) continue;
                if (h.map[b] <= h.p[i]) {
                    h.v[t] = b; h.w[t] = 0; h.map[b] = ++t;
                }
                h.w[h.map[b] - 1] += g.w[j];
            }
        }
    }
    h.p[l] = t;
    free(head); free(next);
    return h;
}

// Group adjacent vertices with the same closed neighbourhood on the first level. The hash
// only guides contraction, any group can split again on refinement.
static int gp_twins(GPGraph g, int cap) {
    uint64_t *key = malloc(g.n * sizeof(uint64_t)), *h = malloc(g.n * sizeof(uint64_t)), r = 0;
    for (int i = 0; i < g.n; i++) key[i] = split_next(&r);
    for (int i = 0; i < g.n; i++) {
        h[i] = key[i]; g.map[i] = -1;
        for (int j = g.p[i]; j < g.p[i + 1]; j++) h[i] += key[g.v[j]];
    }
    int l = 0;
    for (int i = 0; i < g.n; i++) if (g.map[i] < 0) {
        int count = 1;
        g.map[i] = l;
        for (int j = g.p[i]; j < g.p[i + 1] && count < cap; j++) {
            int u = g.v[j];
            if (g.map[u] < 0 && h[i] == h[u]) { g.map[u] = l; count++; }
        }
        l++;
    }
    free(key); free(h);
    return l;
}

// Random maximal matching by edge expansion. Between two single vertices prefer low external degree.
static GPGraph gp_contract(GPGraph g, int cap, int vee, uint64_t *rng) {
    int n = g.n, *order = malloc(n * sizeof(int)), *map = g.map;
    for (int i = 0; i < n; i++) { order[i] = i; map[i] = -1; }
    rng_shuffle(rng, order, n);
    int l = 0;
    for (int i = 0; i < n; i++) {
        int a = order[i], b = -1, ties = 0;
        if (map[a] >= 0) continue;
        double high = -1;
        for (int j = g.p[a]; j < g.p[a + 1]; j++) {
            int u = g.v[j];
            if (map[u] >= 0 || g.size[a] + g.size[u] > cap || (vee && g.x[a] != g.x[u])) continue;
            double score = (double)g.w[j] * g.w[j] / g.size[u];
            if (g.size[a] == 1 && g.size[u] == 1) score /= g.p[u + 1] - g.p[u];
            if (score > high) { b = u; high = score; ties = 1; }
            else if (score == high && !rng_below(rng, ++ties)) b = u;
        }
        map[a] = l;
        if (b >= 0) map[b] = l;
        l++;
    }
    free(order);
    return gp_merge(g, l);
}

// Use m upper-triangle coordinates (long weights) or CSR rows (int weights, m unread), each entry above the diagonal
// a net. Preserve edge order so equal-gain moves visit the same pins. The graph is only partitioned by
// uhps_hp_initial at a power of two k (each bisection by the flat starts of its pool) or refined by uhps_hp_flows: no
// annealed tries.
void *uhps_hp_graph(int n, int m, const int *row, const int *col, const int *size, const long *weight, const int *csr,
                  int k, long limit, uint64_t seed, double end, int need, int idle) {
    int entries = csr ? row[n] : m;   // at most this many nets
    int *ptr = malloc((entries + 1) * sizeof(int)), *pins = malloc((2 * (size_t)entries + 1) * sizeof(int));
    long *vw = malloc(n * sizeof(long)), *ew = malloc((entries + 1) * sizeof(long));
    for (int i = 0; i < n; i++) vw[i] = size[i];
    int e = 0;
    for (int i = 0, j = 0; j < entries; j++) {
        if (csr) { while (row[i + 1] <= j) i++; }
        else i = row[j];
        if (i >= col[j]) continue;
        ptr[e] = 2 * e; pins[2 * e] = i; pins[2 * e + 1] = col[j]; ew[e++] = csr ? csr[j] : weight[j];
    }
    ptr[e] = 2 * e;
    Hyp *H = uhps_hp_new(n, e, ptr, pins, vw, ew, k, limit, limit, seed, 0, 0, 0, 0, 0, 0, 0, idle, 0, n);
    free(ptr); free(pins); free(vw); free(ew);
    uhps_hp_deadline(H, end, need);
    return H;
}

static void gp_hypergraph(GPGraph g, int k, int mean, int limit, uint64_t *rng, double end, int fresh) {
    Hyp *H = uhps_hp_graph(g.n, 0, g.p, g.v, g.size, NULL, g.w, k, limit, rng_next(rng), end, 0, 48);
    uhps_hp_set(H, H->rate, 0, 16, 3, 8, mean);
    if (fresh) uhps_hp_initial(H, g.x);
    else {
        long lim[GP_K];
        for (int b = 0; b < k; b++) lim[b] = limit;
        uhps_hp_flows(H, g.x, lim, 1);
    }
    uhps_hp_free(H);
}

typedef struct {
    GPGraph g;
    int k, load[GP_K], *to, *active, *at, count;
    HE *heap[2];
    long cap[2];
    int *log;
    char *lock;
} GPState;

// Track the boundary and each vertex's incident weight to each block.
static inline void gp_mark(GPState *s, int v) {
    int *row = s->to + v * s->k, own = s->g.x[v], i = s->at[v];
    for (int b = 0; b < s->k; b++) if (b != own && row[b]) {
        if (i < 0) { s->at[v] = s->count; s->active[s->count++] = v; }
        return;
    }
    if (i >= 0) {
        s->active[i] = s->active[--s->count]; s->at[s->active[i]] = i; s->at[v] = -1;
    }
}

static inline int gp_gain(GPState *s, int v, int b) {
    int *row = s->to + v * s->k;
    return row[b] - row[s->g.x[v]];
}

static void gp_move(GPState *s, int v, int b) {
    GPGraph g = s->g;
    int a = g.x[v];
    s->load[a] -= g.size[v]; s->load[b] += g.size[v]; g.x[v] = b;
    for (int j = g.p[v]; j < g.p[v + 1]; j++) {
        int u = g.v[j], *row = s->to + u * s->k;
        row[a] -= g.w[j]; row[b] += g.w[j];
        gp_mark(s, u);
    }
    gp_mark(s, v);
}

// Two queues, one per side of the cut. A pass can exceed the bound temporarily. Keep
// its best feasible prefix, or first reduce the larger excess if both sides are too heavy. A pass ends after GP_IDLE
// moves past that prefix.
#define GP_IDLE 48
static void gp_pair(GPState *s, int a, int b, int lim) {
    GPGraph g = s->g;
    long len[2] = {0};
    for (int i = 0; i < s->count; i++) {
        int v = s->active[i], c = g.x[v];
        if (c != a && c != b) continue;
        int d = a + b - c, f = c == b;
        if (s->to[v * s->k + d])
            heap_push(&s->heap[f], &len[f], &s->cap[f], (HE){gp_gain(s, v, d), v, d});
    }
    int t = 0, best = 0, gain = 0, high = 0;
    int peak = s->load[a] > s->load[b] ? s->load[a] : s->load[b];
    while (t - best < GP_IDLE) {
        for (int f = 0; f < 2; f++) while (len[f]) {
            HE e = s->heap[f][0];
            if (!s->lock[e.v] && e.g == gp_gain(s, e.v, e.b)) break;
            heap_pop(s->heap[f], &len[f]);
        }
        if (!len[0] && !len[1]) break;
        int f;
        if (!len[0] || !len[1]) f = !len[0];
        else if (s->load[a] >= lim || s->load[b] >= lim) f = s->load[a] < s->load[b];
        else {
            long diff = s->heap[0][0].g - s->heap[1][0].g;
            f = diff ? diff < 0 : s->load[a] < s->load[b];
        }
        HE e = heap_pop(s->heap[f], &len[f]);
        int v = e.v;
        s->log[t++] = v; s->lock[v] = 1;
        gp_move(s, v, e.b);
        gain += e.g;
        int p = s->load[a] > s->load[b] ? s->load[a] : s->load[b];
        if ((peak > lim && p < peak) || (p <= lim && (gain > high || (gain == high && p <= peak)))) {
            high = gain; best = t; peak = p;
        }
        for (int j = g.p[v]; j < g.p[v + 1]; j++) {
            int u = g.v[j], c = g.x[u];
            if (s->lock[u] || (c != a && c != b)) continue;
            int d = a + b - c, side = c == b;
            heap_push(&s->heap[side], &len[side], &s->cap[side], (HE){gp_gain(s, u, d), u, d});
        }
    }
    while (t) {
        int v = s->log[--t];
        if (t >= best) gp_move(s, v, a + b - g.x[v]);
        s->lock[v] = 0;
    }
}

// Assign the larger counts to the heavier blocks. Send one unit at a time along a cheapest
// path from any excess to any shortage. Use a direct move if gains form a negative cycle.
static void gp_balance(GPState *s, int n, double end) {
    int k = s->k, target[GP_K], move[GP_K][GP_K], from[GP_K], path[GP_K];
    int64_t excess[GP_K];
    double cost[GP_K * GP_K], dist[GP_K];
    for (int a = 0; a < k; a++) {
        int rank = 0;
        for (int b = 0; b < k; b++) rank += s->load[b] > s->load[a] || (s->load[b] == s->load[a] && b < a);
        target[a] = n / k + (rank < n % k);
    }
    for (;;) {
        int a = -1, b = -1;
        for (int i = 0; i < k; i++) {
            excess[i] = s->load[i] - target[i];
            if (excess[i] > 0) a = i;
            if (excess[i] < 0) b = i;
        }
        if (a < 0 || cpu_now() >= end) return;
        for (int i = 0; i < k * k; i++) cost[i] = INFINITY;
        for (int i = 0; i < s->count; i++) {
            int v = s->active[i], c = s->g.x[v];
            for (int d = 0; d < k; d++) if (c != d) {
                int w = -gp_gain(s, v, d);
                if (w < cost[c * k + d]) { cost[c * k + d] = w; move[c][d] = v; }
            }
        }
        int len = uhps_balance_path(k, cost, excess, b, dist, dist, from, path);
        if (len > 1) {
            for (int i = 1; i < len; i++) gp_move(s, move[path[i]][path[i - 1]], path[i - 1]);
        } else {
            b = path[0];
            int v = -1;
            for (int i = 0; i < n; i++) if (s->g.x[i] == a && (v < 0 || gp_gain(s, i, b) > gp_gain(s, v, b))) v = i;
            gp_move(s, v, b);
        }
    }
}

// FM passes over the pairs of blocks of g's state; on the last (finest) level also the counts restored. Returns the
// cut there, LONG_MAX on a coarser level or past end.
static long gp_refine(GPGraph g, int k, int n, int last, uint64_t *rng, double end) {
    GPState s = {.g=g, .k=k};
    s.to = calloc((size_t)g.n * k, sizeof(int));
    s.active = malloc(g.n * sizeof(int)); s.at = malloc(g.n * sizeof(int));
    s.log = malloc(g.n * sizeof(int)); s.lock = calloc(g.n, 1);
    int maxw = 1;
    for (int v = 0; v < g.n; v++) {
        for (int j = g.p[v]; j < g.p[v + 1]; j++) s.to[v * k + g.x[g.v[j]]] += g.w[j];
        s.at[v] = -1;
        gp_mark(&s, v);
        s.load[g.x[v]] += g.size[v];
        if (g.size[v] > maxw) maxw = g.size[v];
    }
    int mean = (n + k - 1) / k;
    for (int pass = 0; pass < 3 + last * 2 && cpu_now() < end; pass++) {
        int adj[GP_K * GP_K] = {0}, order[GP_K * GP_K], t = 0;
        for (int i = 0; i < s.count; i++) {
            int v = s.active[i], a = g.x[v];
            for (int b = a + 1; b < k; b++) if (s.to[v * k + b] && !adj[a * k + b]++) order[t++] = a * k + b;
        }
        rng_shuffle(rng, order, t);
        int slack = mean / 100;
        if (last && pass >= 2) slack = pass == 2 ? slack / 3 : 0;
        int lim = mean + (slack > maxw ? slack : maxw);
        for (int i = 0; i < t && cpu_now() < end; i++) gp_pair(&s, order[i] / k, order[i] % k, lim);
    }
    long cut = LONG_MAX;
    if (last && cpu_now() < end) {
        gp_balance(&s, n, end);
        cut = 0;
        for (int v = 0; v < n; v++) cut -= s.to[v * k + g.x[v]];
        for (int j = 0; j < g.p[n]; j++) cut += g.w[j];
        cut /= 2;
    }
    free(s.to); free(s.active); free(s.at); free(s.log); free(s.lock);
    free(s.heap[0]); free(s.heap[1]);
    return cut;
}

// Equal-size transfers around a cycle of blocks, including swaps. Each directed pair has a greedy
// sequence of moves. Prefixes of the same length keep all counts, even when a group costs less
// to move together than vertex by vertex.
#define TRANSFER_WIDTH 48   // the longest sequence of moves of a directed pair
typedef struct {
    int k, len[GP_K * GP_K], path[GP_K], best[GP_K], blocks, size, ties;
    long *gain, *overlap, saving;
    uint64_t *rng;
} Transfers;

// Enumerate simple cycles from their least block, bounding their length on large quotients.
// Each arc adds its prefix gains less the edges to the next arc's moving vertices. Such an
// edge was counted as saved but stays cut. In a swap it was counted twice and is debited twice.
static void transfer_cycles(Transfers *t, int depth, unsigned used, int limit, const long *sum) {
    int k = t->k, w = TRANSFER_WIDTH, first = t->path[0], a = t->path[depth - 1];
    for (int b = first; b < k; b++) {
        int p = a * k + b, m = t->len[p] < limit ? t->len[p] : limit;
        if (!m || (b != first && ((used >> b & 1) || depth >= (k <= 8 ? k : 4)))) continue;
        long next[TRANSFER_WIDTH], *gain = t->gain + p * w;
        if (depth == 1) memcpy(next, gain, m * sizeof(long));
        else {
            long *loss = t->overlap + (t->path[depth - 2] * k * k + p) * w;
            for (int i = 0; i < m; i++) next[i] = sum[i] + gain[i] - loss[i];
        }
        if (b != first) {
            t->path[depth] = b;
            transfer_cycles(t, depth + 1, used | (1u << b), m, next);
            continue;
        }
        long *loss = t->overlap + (p * k + t->path[1]) * w;
        for (int i = 0; i < m; i++) {
            long g = next[i] - loss[i];
            if (g < t->saving || (g == t->saving && rng_below(t->rng, ++t->ties))) continue;
            if (g > t->saving) t->ties = 1;
            t->saving = g; t->blocks = depth; t->size = i + 1;
            memcpy(t->best, t->path, depth * sizeof(int));
        }
    }
}

// Symmetric CSR with positive integer weights, k in 3 .. GP_K blocks. Return the decrease in cut, leaving x at the
// new partition. A few equal-cut steps and shuffled ties let the search cross plateaus.
static long transfers(int n, int k, const int *ptr, const int *col, const int *weight, int *x,
                      uint64_t *rng, double until) {
    if (until && cpu_now() >= until) return 0;
    int w = TRANSFER_WIDTH, pairs = k * k;
    Transfers t = {.k = k, .rng = rng};
    t.gain = malloc(pairs * w * sizeof(long));
    t.overlap = malloc(pairs * k * w * sizeof(long));
    int *seq = malloc(pairs * w * sizeof(int)), *order = malloc((size_t)n * sizeof(int));
    int *next = malloc((size_t)n * sizeof(int));
    unsigned char *rank = calloc((size_t)n * k, 1);
    long *adj = calloc((size_t)n * k, sizeof(long)), *bonus = calloc(n, sizeof(long));
    HE *heap = NULL;
    long cap = 0, total = 0;
    for (int v = 0; v < n; v++) {
        if (!(v & 4095) && until && cpu_now() >= until) goto done;
        for (int e = ptr[v]; e < ptr[v + 1]; e++) adj[(size_t)v * k + x[col[e]]] += weight[e];
    }
    for (int idle = 0; idle < 4;) {
        int head[GP_K], count = 0;
        for (int a = 0; a < k; a++) head[a] = -1;
        for (int v = 0; v < n; v++) {
            for (int b = 0; b < k; b++) if (b != x[v] && adj[(size_t)v * k + b]) { order[count++] = v; break; }
        }
        rng_shuffle(rng, order, count);
        for (int i = 0; i < count; i++) { int v = order[i]; next[v] = head[x[v]]; head[x[v]] = v; }
        memset(rank, 0, (size_t)n * k);
        for (int p = 0; p < pairs; p++) {
            int a = p / k, b = p % k, *moves = seq + p * w;
            if (a == b) continue;
            if (until && cpu_now() >= until) goto done;
            long nh = 0, g = 0;
            for (int v = head[a]; v >= 0; v = next[v]) {
                long *f = adj + (size_t)v * k;
                if (f[b]) heap_push(&heap, &nh, &cap, (HE){f[b] - f[a], v, 0});
            }
            int m = 0;
            while (m < w && nh) {
                HE item = heap_pop(heap, &nh);
                int v = item.v;
                if (bonus[v] < 0) continue;
                moves[m] = v; bonus[v] = -1;
                t.gain[p * w + m] = g += item.g;
                rank[(size_t)v * k + b] = ++m;
                // A neighbour's gain can only rise, so it pops at its latest price first.
                for (int e = ptr[v]; e < ptr[v + 1]; e++) {
                    int u = col[e];
                    if (x[u] != a || bonus[u] < 0) continue;
                    long *f = adj + (size_t)u * k;
                    bonus[u] += 2L * weight[e];
                    heap_push(&heap, &nh, &cap, (HE){f[b] - f[a] + bonus[u], u, 0});
                }
            }
            t.len[p] = m;
            for (int i = 0; i < m; i++) {
                int v = moves[i]; bonus[v] = 0;
                for (int e = ptr[v]; e < ptr[v + 1]; e++) bonus[col[e]] = 0;
            }
        }
        // Each edge first counts against a pair of consecutive transfers at the later of its ends' ranks.
        memset(t.overlap, 0, pairs * k * w * sizeof(long));
        for (int p = 0; p < pairs; p++) if (t.len[p]) {
            long *loss = t.overlap + p * k * w;
            for (int i = 0; i < t.len[p]; i++) {
                int v = seq[p * w + i];
                for (int e = ptr[v]; e < ptr[v + 1]; e++) if (x[col[e]] == p % k) {
                    unsigned char *r = rank + (size_t)col[e] * k;
                    for (int c = 0; c < k; c++) if (r[c]) loss[c * w + (r[c] > i ? r[c] - 1 : i)] += weight[e];
                }
            }
            for (int c = 0; c < k; c++)
                for (int i = 1; i < w; i++) loss[c * w + i] += loss[c * w + i - 1];
        }
        t.saving = t.ties = t.blocks = 0;
        for (int a = 0; a < k; a++) {
            if (until && cpu_now() >= until) goto done;
            t.path[0] = a;
            transfer_cycles(&t, 1, 1u << a, w, NULL);
        }
        for (int j = 0; j < t.blocks; j++) {
            int a = t.best[j], b = t.best[(j + 1) % t.blocks];
            for (int i = 0; i < t.size; i++) {
                int v = seq[(a * k + b) * w + i];
                x[v] = b;
                for (int e = ptr[v]; e < ptr[v + 1]; e++) {
                    long *f = adj + (size_t)col[e] * k;
                    f[a] -= weight[e]; f[b] += weight[e];
                }
            }
        }
        total += t.saving;
        idle = t.saving ? 0 : idle + 1;
    }
done:
    free(t.gain); free(t.overlap); free(seq); free(order); free(next); free(rank); free(adj); free(bonus); free(heap);
    return total;
}

// Vary the coarsest size to sample different boundaries. Every fourth trial coarsens within
// the best blocks and refines by flows as well as FM. Stop after idle trials without improvement.
// Only a completed, balanced trial can replace best. Return -1 if no trial finished. k must be 4, 8 or 16.
long uhps_partition(int n, int k, int *ptr, int *col, int *weight, int *best, uint64_t seed, double end, int idle) {
    if (k < 4 || k > GP_K || (k & (k - 1))) abort();
    GPGraph lv[48] = {{n, ptr, col, weight, malloc(n * sizeof(int)), malloc(n * sizeof(int)), calloc(n, sizeof(int))}};
    for (int i = 0; i < n; i++) lv[0].size[i] = 1;
    long low = LONG_MAX;
    int limit = (n + k - 1) / k;
    int *x = lv[0].x;
    int groups = gp_twins(lv[0], 1 + limit / 100), base = groups < .9 * n;
    if (base) lv[1] = gp_merge(lv[0], groups);
    for (int t = 0, last = 0; t - last <= idle && cpu_now() < end; t++) {
        int goal = k * (24 + rng_below(&seed, 49));
        int vee = t % 4 == 3, depth = base;
        if (vee) {
            if (base) for (int i = 0; i < n; i++) lv[1].x[lv[0].map[i]] = best[i];
            else memcpy(x, best, n * sizeof(int));
        }
        while (lv[depth].n > goal && depth < 47 && cpu_now() < end) {
            lv[depth + 1] = gp_contract(lv[depth], 2 * (n / goal + 1), vee, &seed);
            depth++;
            if (lv[depth].n > .94 * lv[depth - 1].n) break;
        }
        long cut = LONG_MAX;
        if (cpu_now() < end && lv[depth].n <= 4 * goal) {
            if (!vee) gp_hypergraph(lv[depth], k, limit, limit + limit / 50, &seed, end, 1);
            for (int l = depth; l >= 0 && cpu_now() < end; l--) {
                GPGraph g = lv[l];
                if (l < depth) for (int i = 0; i < g.n; i++) g.x[i] = lv[l + 1].x[g.map[i]];
                cut = gp_refine(g, k, n, !l, &seed, end);
                if (vee && l && g.n < 10000 && cpu_now() < end)
                    gp_hypergraph(g, k, limit, limit + 1 + limit / 100, &seed, end, 0);
            }
        }
        for (int l = base + 1; l <= depth; l++) gp_free(lv[l]);
        if (cpu_now() >= end || cut == LONG_MAX) break;
        if (cut < low * 1.03) cut -= transfers(n, k, ptr, col, weight, x, &seed, end);
        if (cut < low) { low = cut; last = t; memcpy(best, x, n * sizeof(int)); }
    }
    if (base) gp_free(lv[1]);
    free(lv[0].x); free(lv[0].size); free(lv[0].map);
    return low == LONG_MAX ? -1 : low;
}

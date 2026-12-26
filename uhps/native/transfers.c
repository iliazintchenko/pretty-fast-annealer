// Equal-size transfers around a cycle of blocks, including swaps. Each directed pair has a greedy
// sequence of moves. Prefixes of the same length keep all counts, even when a group costs less
// to move together than vertex by vertex. The moves' heap is hypart.c's (HE, heap_push, heap_pop), included before.
#define GP_K 16             // the most blocks (partition.c's too)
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

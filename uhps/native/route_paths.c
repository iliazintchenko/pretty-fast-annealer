// A route with a delivery path and a pickup path. Both start at the depot (the latter read backwards),
// with their far ends joined. Work on one path at a time with its mate's far end as a fixed terminal.
// Prefix exchanges thus include reconnecting two complete routes, even when one pickup path is empty.
typedef struct { int len, load, *x, *sum; } RPath;   // x[0] depot, x[len+1] terminal, sum prefix loads
typedef struct { int i, j, a, b; double gain; } PathMove;
#define PATH_D(x,y) d[(x)*n+(y)]

typedef struct { int v, x; } SdVisit;   // vertex and delivered amount
typedef struct { int *x, end; SdVisit *vis; double *dist, *cost; } PathSeq;
static inline int path_at(PathSeq p, int i) { return p.vis ? p.vis[i].v : p.x[i]; }
static inline void path_reverse(PathSeq p, int i, int j) {
    for (; i < j; i++, j--)
        if (p.vis) { SdVisit v = p.vis[i]; p.vis[i] = p.vis[j]; p.vis[j] = v; }
        else { int v = p.x[i]; p.x[i] = p.x[j]; p.x[j] = v; }
}

// Depot to end, one best reversal or all immediate improvements. Check incremental cost signs exactly.
static inline int path_two_opt(size_t n, const double *d, int m, PathSeq p, int best, double deadline) {
    int a = -1, b = 0, changed = 0; double gain = 1e-7;
    for (int i = 0; i < m-1; i++) {
        if (deadline > 0 && (!p.vis || (m >= 64 && !(i & 63))) && cpu_now() >= deadline) return 0;
        int u = i ? path_at(p, i-1) : 0;
        for (int j = i+1; j < m; j++) {
            if (p.vis && !i && j == m-1) continue;
            int v = path_at(p, i), w = path_at(p, j), z = j+1 < m ? path_at(p, j+1) : p.end;
            double l = PATH_D(u,v), r = PATH_D(w,z), x = PATH_D(u,w), y = PATH_D(v,z);
            if (best) { double g = l + r - x - y; if (g > gain) gain = g, a = i, b = j; continue; }
            if (p.vis) {
                double dl = x + y - l - r;
                if (!(dl < -1e-9 && seg_gain(dl, (double[]){x,y,-l,-r}, 4))) continue;
                *p.dist += dl; *p.cost += dl;
            } else if (!(x + y < l + r - 1e-9)) continue;
            path_reverse(p, i, j); changed = 1;
        }
    }
    if (a >= 0) path_reverse(p, a, b);
    return changed || a >= 0;
}
void uhps_route_two_opt(int n, const double *d, int m, int *x, double end) { while (path_two_opt(n, d, m, (PathSeq){x}, 0, end)) {} }

static void path_sum(RPath *p, const int *q) {
    p->sum[0] = 0;
    for (int i = 1; i <= p->len; i++) p->sum[i] = p->sum[i-1] + abs(q[p->x[i]]);
    p->load = p->sum[p->len];
}

// Intra-path descent by 2-opt and Or-opt, including changes at both terminals.
static int path_intra(int n, const double *d, RPath *p) {
    int *x = p->x;
    const int m = p->len;
    for (int pass = 0; pass <= m && (pass == 0 || !route_late()); pass++) {
        if (path_two_opt(n, d, m, (PathSeq){.x=x+1, .end=x[m+1]}, 1, 0)) continue;
        int a = 0, b = 0, h = 0; double gain = 1e-7;
        for (int i = 1; i <= m; i++) for (int l = 1; l <= 3 && i+l <= m+1; l++) {
            const double cut = PATH_D(x[i-1], x[i]) + PATH_D(x[i+l-1], x[i+l]) - PATH_D(x[i-1], x[i+l]);
            for (int j = 1; j <= m+1; j++) if (j < i || j > i+l) {
                double g = cut + PATH_D(x[j-1], x[j]) - PATH_D(x[j-1], x[i]) - PATH_D(x[i+l-1], x[j]);
                if (g > gain) gain = g, a = i, b = j, h = l;
            }
        }
        if (!a) return pass != 0;
        int tmp[3];
        memcpy(tmp, x+a, h*sizeof(int));
        if (a < b) { memmove(x+a, x+a+h, (b-a-h)*sizeof(int)); b -= h; }
        else memmove(x+b+h, x+b, (a-b)*sizeof(int));
        memcpy(x+b, tmp, h*sizeof(int));
    }
    return 1;
}

// Net load moved from p to t must be in [lo, hi]. For prefixes, increasing loads let us slide
// this interval over t. Also exchange blocks of up to two customers, including one-sided moves.
static PathMove path_pair(int n, const double *d, const RPath *p, const RPath *t, int Q, int need) {
    const int *x = p->x, *y = t->x, m = p->len, k = t->len;
    const int lo = p->load - Q, hi = Q - t->load;
    PathMove best = {.gain=1e-7};
    for (int i = 0, start = 0; i <= m; i++) {
        while (start <= k && p->sum[i] - t->sum[start] > hi) start++;
        for (int j = start; j <= k && p->sum[i] - t->sum[j] >= lo; j++) {
            if (m-i+j < need || k-j+i < need) continue;
            const double g = PATH_D(x[i], x[i+1]) + PATH_D(y[j], y[j+1]) - PATH_D(x[i], y[j+1]) - PATH_D(y[j], x[i+1]);
            if (g > best.gain) best = (PathMove){1, 1, i, j, g};
        }
    }
    for (int a = 0; a <= 2; a++) for (int b = !a; b <= 2; b++) {
        if (m-a+b < need || k-b+a < need) continue;
        for (int i = 1; i+a <= m+1; i++) {
            const int load = p->sum[i+a-1] - p->sum[i-1];
            if (load < lo || (!b && load > hi)) continue;
            const int u = x[i-1], v = x[i+a];
            const double cut = a ? PATH_D(u, x[i]) + PATH_D(x[i+a-1], v) : PATH_D(u, v);
            for (int j = 1; j+b <= k+1; j++) {
                const int dif = load - (t->sum[j+b-1] - t->sum[j-1]);
                if (dif < lo || dif > hi) continue;
                int s = y[j-1], z = y[j+b];
                double g = cut + (b ? PATH_D(s, y[j]) + PATH_D(y[j+b-1], z) : PATH_D(s, z))
                               - (b ? PATH_D(u, y[j]) + PATH_D(y[j+b-1], v) : PATH_D(u, v))
                               - (a ? PATH_D(s, x[i]) + PATH_D(x[i+a-1], z) : PATH_D(s, z));
                if (g > best.gain) best = (PathMove){i, j, a, b, g};
            }
        }
    }
    return best;
}

static void path_exchange(RPath *p, RPath *t, PathMove w, int *tmp, const int *q) {
    int *x = p->x + w.i, *y = t->x + w.j;
    memcpy(tmp, x, w.a*sizeof(int));
    memmove(x+w.b, x+w.a, (p->len+2-w.i-w.a)*sizeof(int));
    memcpy(x, y, w.b*sizeof(int));
    memmove(y+w.a, y+w.b, (t->len+2-w.j-w.b)*sizeof(int));
    memcpy(y, tmp, w.a*sizeof(int));
    p->len += w.b-w.a; t->len += w.a-w.b;
    path_sum(p, q); path_sum(t, q);
}

// Even slots deliver, odd slots pick up. A change can move the terminal of the mate (a ^ 1).
static void path_kick(RPath *p, int m, int Q, const int *q, int *dirty, int *tmp, uint64_t *rng) {
    for (int tries = 0; tries < 100; tries++) {
        int a = rng_mod(rng, 2*m), b = 2*rng_mod(rng, m) + (a & 1);
        RPath *s = p+a, *t = p+b;
        if (a == b || !s->len) continue;
        int i = 1 + rng_mod(rng, s->len), len = t->len && rng_mod(rng, 4) ? 1 : 0;
        if (!(a & 1) && !len && s->len == 1) continue;
        int j = 1 + rng_mod(rng, t->len+1-len);
        int delta = abs(q[s->x[i]]) - (len ? abs(q[t->x[j]]) : 0);
        if (delta < s->load-Q || delta > Q-t->load) continue;
        path_exchange(s, t, (PathMove){i, j, 1, len, 0}, tmp, q);
        dirty[a] = dirty[b] = dirty[a^1] = dirty[b^1] = 1;
        return;
    }
}

// Shake a fixed-fleet pool member into a new start. Then perturb the best of this start by one or two
// feasible shifts or swaps. Try inter-route moves before intra-route descent can undo the perturbation.
// q is positive for deliveries, negative for pickups. Return every descent for the path pool.
int uhps_route_paths(int n, int m, const double *d, const int *q, int Q, int iters, uint64_t seed,
                    const int *tour, int *out, double *cost) {
    const int width = n+2, count = 2*m, stride = n-1+m;
    RPath *p = calloc(count, sizeof(RPath));
    int *buf = calloc(3*count*width, sizeof(int)), *tmp = malloc(width*sizeof(int));
    int *dirty = malloc(count*sizeof(int)), *old = buf + 2*count*width;
    for (int a = 0; a < count; a++) {
        p[a].x = buf + 2*a*width;
        p[a].sum = p[a].x + width;
    }
    double best = INFINITY;
    uint64_t rng = seed | 1;
    int it = 0;
    for (; it < iters && !route_late(); it++) {
        RouteCycle cycle = route_cycle(tour, n-1, m, 0);
        for (int a = 0; a < count; a += 2) {
            int len = route_next(&cycle, tmp, 1, 0);
            RPath *s = p+a, *t = s+1;
            s->len = t->len = 0;
            for (int i = 0; i < len; i++) if (q[tmp[i]] >= 0) s->x[++s->len] = tmp[i];
            for (int i = len-1; i >= 0; i--) if (q[tmp[i]] < 0) t->x[++t->len] = tmp[i];
        }
        for (int a = 0; a < count; a++) {
            path_sum(p+a, q); dirty[a] = !it;
            int *v = old + a*width;
            v[0] = p[a].len;
            memcpy(v+1, p[a].x+1, p[a].len*sizeof(int));
            v[v[0]+1] = p[a^1].x[p[a^1].len];
        }
        for (int rep = it ? 1 + rng_mod(&rng, 2) : rng_mod(&rng, 4*m); rep; rep--)
            path_kick(p, m, Q, q, dirty, tmp, &rng);
        for (int pass = 0; pass < 4*n && ((pass & 15) || !route_late()); pass++) {
            int a = rng_mod(&rng, count), i = 0;
            while (!dirty[a] && i < count) { a = (a+1) % count; i++; }
            if (i == count) break;
            dirty[a] = 0;
            RPath *s = p+a;
            int last = s->x[s->len];
            s->x[s->len+1] = p[a^1].x[p[a^1].len];
            const int *v = old + a*width;   // skip a restored path, including its terminal
            if (it && s->len == v[0] && !memcmp(v+1, s->x+1, (s->len+1)*sizeof(int))) continue;
            int win = -1;
            PathMove move = {.gain=1e-7};
            for (int b = a & 1; b < count; b += 2) if (b != a) {
                p[b].x[p[b].len+1] = p[b^1].x[p[b^1].len];
                PathMove w = path_pair(n, d, s, p+b, Q, !(a & 1));
                if (w.gain > move.gain) move = w, win = b;
            }
            if (win >= 0) {
                path_exchange(s, p+win, move, tmp, q);
                dirty[a] = dirty[win] = dirty[a^1] = dirty[win^1] = 1;
            }
            if (path_intra(n, d, s)) { path_sum(s, q); dirty[a] = 1; }
            if (last != s->x[s->len]) dirty[a^1] = 1;
        }
        double z = 0;
        int *u = out + it*stride, *w = u;
        for (int a = 0; a < count; a += 2) {
            int c = 0, len = 0;
            for (int i = 1; i <= p[a].len; i++) tmp[len++] = p[a].x[i];
            for (int i = p[a+1].len; i > 0; i--) tmp[len++] = p[a+1].x[i];
            w = route_put(w, n-1+a/2, tmp, len, 1, 0);
            for (int i = 0; i < len; i++) { z += PATH_D(c, tmp[i]); c = tmp[i]; }
            z += PATH_D(c, 0);
        }
        cost[it] = z;
        if (z < best - 1e-7) { best = z; tour = u; }
    }
    free(dirty); free(tmp); free(buf); free(p);
    return it;
}
#undef PATH_D

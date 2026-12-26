// ttp()'s beam construction, included twice by ttp.c: its node, bound, children, tables and root, their names suffixed
// TB_(x), for at most TB_MAX teams and bit masks TB_MASK
#define TtpNode TB_(TtpNode)
#define tb_bound TB_(tb_bound)
#define tb_game TB_(tb_game)
#define tb_kids TB_(tb_kids)
#define tb_make TB_(tb_make)
#define tb_new TB_(tb_new)
#define tb_root TB_(tb_root)

typedef struct {
    double cost, hsum;              // travel so far, the teams' bounds summed
    int fill;                       // the round's teams already placed (bits)
    int8_t loc[TB_MAX], run[TB_MAX], last[TB_MAX];   // venue, +k home / -k away run, last opponent
    TB_MASK home[TB_MAX], away[TB_MAX];              // opponents still to host, venues still to visit
    float h[TB_MAX];
    int8_t S[];                     // the schedule so far (n R)
} TtpNode;

// team t's bound with H home games left: the least over the trip counts its home games allow (stands of at most three
// between trips, at most H + 1 trips)
static float tb_bound(const TtpBeam *T, int t, int loc, int run, unsigned s, int H) {
    const long c = tb_sub(t, s), ns = T->ns, n = T->n;
    const float *v, *g = T->g + (t * ns + c) * TTP_TRIPS;
    float add = 0.0f;
    int lo = (H + 2) / 3, hi = H + 1;
    if (run >= 0) { v = g; lo = (run + H + 2) / 3 - 1; }
    else if (run >= -2) v = (run == -1 ? T->a1 : T->a2) + tb_away(T, t, loc, c);
    else { v = g; add = (float)T->D[(long)loc * n + t]; lo--; hi--; }
    if (lo < 0) lo = 0;
    if (lo > TTP_TRIPS - 1) lo = TTP_TRIPS - 1;
    if (hi > TTP_TRIPS - 1) hi = TTP_TRIPS - 1;
    if (v != g) { if (lo) lo--; hi--; }   // first stored trip count is one
    float b = v[lo];
    for (int k = lo + 1; k <= hi; k++) b = fminf(b, v[k]);
    return add + b;
}

// h may host a now: a game left there, no fourth home (h) or away (a) game in a row, no repeater, counts that can alternate
static inline int tb_game(const TtpNode *x, const int *H, const int *A, int h, int a) {
    if (!(x->home[h] >> a & 1) || x->run[h] >= 3 || x->run[a] <= -3 || x->last[h] == a) return 0;
    return tb_counts(H[h] - 1, A[h], x->run[h] > 0 ? x->run[h] + 1 : 1) && tb_counts(H[a], A[a] - 1, x->run[a] < 0 ? x->run[a] - 1 : -1);
}

// a node's children: none when some team not yet placed in the round has no opponent left to meet in it
static int tb_kids(void *ctx, const void *node, int *mv, double *key) {
    const TtpBeam *T = ctx;
    const TtpNode *x = node;
    const int n = T->n;
    const double *D = T->D;
    int H[TB_MAX], A[TB_MAX];
    for (int t = 0; t < n; t++) { H[t] = __builtin_popcount(x->home[t]); A[t] = __builtin_popcount(x->away[t]); }
    const unsigned open = ((1u << n) - 1) & ~(unsigned)x->fill;
    for (unsigned u = open; u; u &= u - 1) {
        const int t = __builtin_ctz(u);
        int ok = 0;
        for (unsigned v = open & ~(1u << t); v && !ok; v &= v - 1) { const int o = __builtin_ctz(v); ok = tb_game(x, H, A, t, o) || tb_game(x, H, A, o, t); }
        if (!ok) return 0;
    }
    const int i = __builtin_ctz(open);
    int c = 0;
    for (int o = 0; o < n; o++) {
        if (o == i || !(open >> o & 1)) continue;
        for (int ih = 0; ih < 2; ih++) {   // ih: i hosts o
            const int at = ih ? i : o;
            if (!(ih ? tb_game(x, H, A, i, o) : tb_game(x, H, A, o, i))) continue;
            const int ri = ih ? (x->run[i] > 0 ? x->run[i] + 1 : 1) : (x->run[i] < 0 ? x->run[i] - 1 : -1);
            const int ro = ih ? (x->run[o] < 0 ? x->run[o] - 1 : -1) : (x->run[o] > 0 ? x->run[o] + 1 : 1);
            const unsigned si = ih ? x->away[i] : x->away[i] & ~(1u << o), so = ih ? x->away[o] & ~(1u << i) : x->away[o];
            const double hi = tb_bound(T, i, at, ri, si, H[i] - ih), ho = tb_bound(T, o, at, ro, so, H[o] - !ih);
            if (!isfinite(hi + ho)) continue;
            key[c] = x->cost + D[(long)x->loc[i] * n + at] + D[(long)x->loc[o] * n + at] + x->hsum - x->h[i] - x->h[o] + hi + ho;
            mv[c++] = o * 2 + ih;
        }
    }
    return c;
}

static void tb_make(void *ctx, const void *node, int mv, void *out) {
    const TtpBeam *T = ctx;
    const int n = T->n, R = T->R, o = mv >> 1, ih = mv & 1;
    TtpNode *y = out;
    memcpy(y, node, T->B.size);
    int i = 0;
    while (y->fill >> i & 1) i++;
    int r = 0;   // the round: games placed by i so far
    while (r < R && y->S[i * R + r]) r++;
    const int at = ih ? i : o;
    y->cost += T->D[(long)y->loc[i] * n + at] + T->D[(long)y->loc[o] * n + at];
    if (ih) { y->home[i] &= ~(1u << o); y->away[o] &= ~(1u << i); y->run[i] = y->run[i] > 0 ? y->run[i] + 1 : 1; y->run[o] = y->run[o] < 0 ? y->run[o] - 1 : -1; }
    else { y->away[i] &= ~(1u << o); y->home[o] &= ~(1u << i); y->run[i] = y->run[i] < 0 ? y->run[i] - 1 : -1; y->run[o] = y->run[o] > 0 ? y->run[o] + 1 : 1; }
    y->loc[i] = y->loc[o] = (int8_t)at;
    y->last[i] = (int8_t)o; y->last[o] = (int8_t)i;
    y->S[i * R + r] = (int8_t)(ih ? o + 1 : -(o + 1)); y->S[o * R + r] = (int8_t)(ih ? -(i + 1) : i + 1);
    const float hi = tb_bound(T, i, at, y->run[i], y->away[i], __builtin_popcount(y->home[i])),
                ho = tb_bound(T, o, at, y->run[o], y->away[o], __builtin_popcount(y->home[o]));
    y->hsum += (double)hi + ho - y->h[i] - y->h[o];
    y->h[i] = hi; y->h[o] = ho;
    y->fill |= (1 << i) | (1 << o);
    if (y->fill == (1 << n) - 1) y->fill = 0;
}

static void *tb_new(int n, const double *D, double cpu_end, int *oom) {
    TtpBeam *T = calloc(1, sizeof(TtpBeam));
    if (!T) { *oom = 1; return NULL; }
    T->n = n; T->R = 2 * (n - 1); T->D = D; T->ns = 1L << (n - 1);
    const long ns = T->ns;
    const int K = TTP_TRIPS;
    const size_t away = sizeof(float) * n * (n - 1) * (ns / 2) * (K - 1);
    T->g = malloc(sizeof(float) * n * ns * K);
    T->a1 = malloc(away); T->a2 = malloc(away);
    if (!T->g || !T->a1 || !T->a2) { uhps_ttp_beam_free(T); *oom = 1; return NULL; }
    for (int t = 0; t < n; t++) {
        float *g = T->g + t * ns * K;
        const double *Dt = D + (long)t * n;
        // Each sorted pair or triple has the same cheapest trip in every subset containing it.
        float pair[TB_MAX][TB_MAX], triple[TB_MAX][TB_MAX][TB_MAX];
        for (int v = 0; v < n; v++) if (v != t)
            for (int w = v + 1; w < n; w++) if (w != t) {
                pair[v][w] = (float)fmin(Dt[v] + D[v * n + w] + D[w * n + t], Dt[w] + D[w * n + v] + D[v * n + t]);
                for (int z = w + 1; z < n; z++) if (z != t) {
                    const int q[3] = {v, w, z};
                    double best = INFINITY;
                    for (int p = 0; p < 6; p++) {
                        const int x0 = q[p / 2], x1 = q[(p / 2 + 1 + p % 2) % 3], x2 = q[(p / 2 + 2 - p % 2) % 3];
                        const double l = Dt[x0] + D[x0 * n + x1] + D[x1 * n + x2] + D[x2 * n + t];
                        if (l < best) best = l;
                    }
                    triple[v][w][z] = (float)best;
                }
            }
        for (int k = 0; k < K; k++) g[k] = k ? INFINITY : 0.0f;
        for (long c = 1; c < ns; c++) {   // the trip holding the lowest venue v, then k - 1 trips over the rest
            const unsigned s = tb_full(t, c);
            const int v = __builtin_ctz(s);
            const unsigned r1 = s & ~(1u << v);
            float b[TTP_TRIPS];
            for (int k = 0; k < K; k++) b[k] = (float)(Dt[v] + D[(long)v * n + t]) + tb_less(g + tb_sub(t, r1) * K, k);
            for (unsigned a = r1; a; a &= a - 1) {
                const int w = __builtin_ctz(a);
                const unsigned r2 = r1 & ~(1u << w);
                for (int k = 1; k < K; k++) b[k] = fminf(b[k], pair[v][w] + tb_less(g + tb_sub(t, r2) * K, k));
                for (unsigned e = a & (a - 1); e; e &= e - 1) {
                    const int z = __builtin_ctz(e);
                    for (int k = 1; k < K; k++) b[k] = fminf(b[k], triple[v][w][z] + tb_less(g + tb_sub(t, r2 & ~(1u << z)) * K, k));
                }
            }
            memcpy(g + c * K, b, sizeof(b));
        }
        for (int pass = 2; pass >= 1; pass--) {   // a2: home now or one more venue; a1: home now or one more, then a2
            float *a = pass == 2 ? T->a2 : T->a1;
            for (int l = 0; l < n; l++) {
                if (l == t) continue;
                const double *Dl = D + (long)l * n;
                for (long c = 0; c < ns; c++) {
                    const unsigned s = tb_full(t, c);
                    if (s >> l & 1) continue;
                    float *b = a + tb_away(T, t, l, c);
                    for (int k = 1; k < K; k++) b[k - 1] = (float)Dl[t] + tb_less(g + c * K, k);
                    for (unsigned e = s; e; e &= e - 1) {
                        const int v = __builtin_ctz(e);
                        const long cv = tb_sub(t, s & ~(1u << v));
                        for (int k = 1; k < K; k++)
                            b[k - 1] = fminf(b[k - 1], pass == 2
                                ? (float)(Dl[v] + D[(long)v * n + t]) + tb_less(g + cv * K, k)
                                : (float)Dl[v] + T->a2[tb_away(T, t, v, cv) + k - 1]);
                    }
                }
            }
        }
        if (cpu_end > 0.0 && cpu_now() >= cpu_end) { uhps_ttp_beam_free(T); return NULL; }
    }
    T->B.size = sizeof(TtpNode) + (size_t)n * T->R;
    T->B.size = (T->B.size + 7) & ~(size_t)7;
    T->so = offsetof(TtpNode, S);
    T->B.depth = n * (n - 1);
    T->B.maxkids = 2 * n;
    T->B.kids = tb_kids; T->B.make = tb_make;
    return T;
}

// the root: every team at home, all its games left; returns the teams' bounds summed
static double tb_root(const TtpBeam *T, TtpNode *x) {
    const int n = T->n;
    for (int t = 0; t < n; t++) {
        x->loc[t] = (int8_t)t; x->last[t] = -1;
        x->home[t] = x->away[t] = (TB_MASK)(((1u << n) - 1) & ~(1u << t));
        x->h[t] = tb_bound(T, t, t, 0, x->away[t], n - 1);
        x->hsum += x->h[t];
    }
    return x->hsum;
}

#undef TtpNode
#undef tb_bound
#undef tb_game
#undef tb_kids
#undef tb_make
#undef tb_new
#undef tb_root

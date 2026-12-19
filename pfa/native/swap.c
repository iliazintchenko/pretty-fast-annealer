// PFA swap kernel (included by pfa.c): n variables that exchange values, with a fixed count of variables at each of
// q values. Variable r at value a_r costs f_r(a_r), and a pair of variables A_rs B(a_r, a_s): A (n x n, symmetric,
// zero diagonal) couples the variables, B (q x q, symmetric) the values. With
//     F_r(k) = f_r(k) + sum over s of A_rs B(k, a_s)
// the exchange of the values a, b of r and s costs
//     dE = (F_r(b) - F_r(a)) + (F_s(a) - F_s(b)) + A_rs kappa(a, b),    kappa(a, b) = 2 B(a, b) - B(a, a) - B(b, b).
// The variables sit in positions sorted by value: val[t] is the value of position t and never changes, pos[t] the
// variable there. A move exchanges the variables of two positions of different values, and D holds the dE of every
// such pair: row t covers the positions e[t] .. n - 1, those of the later values, padded to a multiple of 64 pairs
// with +inf (rs[t]: where the row starts). After the exchange of positions t and u (variables r and s, values a and
// b), with alpha_w = A_wr - A_ws for every variable and beta_k = B(k, b) - B(k, a) for every value,
//     F_w(k) += alpha_w beta_k                           for every w (A_rr = A_ss = 0 makes r and s fit),
//     D_xy -= (alpha_x - alpha_y) (beta_x - beta_y)      for x, y other than t and u (alpha, beta of their variables
//                                                        and values),
// and the pairs of t and of u are recomputed from F. The update of D is applied in the next step's pass (and the one
// pending at a call's end is dropped with D: the next call fills it from F), which scores every pair -dE - pen_x - pen_y + noise / beta, in float32 with the same operations on every SIMD path, and
// picks the first pair at the maximum; the recomputed pairs are stored with the update that pass will subtract
// added back. The tabu raises the return of a variable to a value it has just left by lambda / beta, for a tenure
// per value left: tabu_tenure times the mean number of steps between two moves of a variable at that value. The pair
// (t, u) moves pos[t] to val[u] and pos[u] to val[t], so the pass streams two penalty vectors over the columns u of a
// row t: R[pos[t]][u], the penalty of the row's variable at the column's value, and C[val[t]][u], the penalty of the
// column's variable at the row's value. Noise, schedule, lowest states and the energy are as in the other array
// kernels.

// One pair: the update of D, and the score, in float32. Every path does these operations in this order, so all paths
// give bit-identical results.
static inline double swap_upd(double d, double at, double au, double bt, double bu) {
    return d - (at - au) * (bt - bu);
}
static inline float swap_sc(double d, float p1, float p2, float g, float T) {
    return FMAF(g, T, (-(p1 + p2)) - (float)d);
}

#include <math.h>
#include <string.h>

#include "common.c"
#include SWAP_PASS   // swap_chunk(): 64 pairs of one row

// A workspace kept across the kernel calls of one exchange problem (pfa_ws_new, pfa_ws_free; its walks' slices and
// its reanneals): a call carves its scratch from it afresh (ws_take: zeroed where the call reads zeros)
// and returns nothing, so after the first call its memory is in place. A call given none makes one and frees it.
// Chunks of 64-byte aligned memory, in the order the calls take them.
typedef struct WsChunk { struct WsChunk *next; size_t cap, used; } WsChunk;
typedef struct { WsChunk *head, *cur; } Ws;
#define WS_HEAD 64   // a chunk's header, padded

void *pfa_ws_new(void) { return calloc(1, sizeof(Ws)); }

void pfa_ws_free(void *p) {
    Ws *w = p;
    for (WsChunk *c = w->head, *d; c; c = d) { d = c->next; free(c); }
    free(w);
}

static void ws_reset(Ws *w) { for (WsChunk *c = w->head; c; c = c->next) c->used = 0; w->cur = w->head; }

// bytes from w (malloc's, or calloc's with zero, where w is NULL); out of memory, the process aborts
static void *ws_take(Ws *w, size_t bytes, int zero) {
    if (!w) {
        void *p = zero ? calloc(1, bytes ? bytes : 1) : malloc(bytes ? bytes : 1);
        if (!p) abort();
        return p;
    }
    bytes = (bytes + 63) & ~(size_t)63;
    WsChunk *c = w->cur, *last = NULL;
    while (c && c->used + bytes > c->cap) { last = c; c = c->next; }
    if (!c) {   // a new chunk at the end
        size_t cap = bytes > ((size_t)1 << 20) ? bytes : (size_t)1 << 20;
#if defined(PFA_HUGE) && !defined(PFA_NO_HUGE)
        // Whole huge pages reduce page-table work when the solve releases a large arena.
        if (cap >= PFA_HUGE) {
            cap = ((WS_HEAD + cap + PFA_HUGE - 1) & ~(PFA_HUGE - 1)) - WS_HEAD;
            c = pfa_huge(aligned_alloc(PFA_HUGE, WS_HEAD + cap), WS_HEAD + cap);
        } else
#endif
            c = aligned_alloc(64, WS_HEAD + cap);
        if (!c) abort();
        c->next = NULL; c->cap = cap; c->used = 0;
        if (last) last->next = c;
        else if (w->head) { WsChunk *e = w->head; while (e->next) e = e->next; e->next = c; }
        else w->head = c;
    }
    w->cur = c;
    void *out = (char *)c + WS_HEAD + c->used;
    c->used += bytes;
    if (zero) memset(out, 0, bytes);
    return out;
}

typedef struct {
    int n, q;
    const double *A, *B;
    const int *val, *e;        // per position: its value, and the first position of its row of pairs
    const int64_t *rs;         // where each position's row starts in D, n + 1
    int *pos, *at;             // variable at each position; position of each variable
    double *F, *D, *Fcur;      // F: n x q by variable; D: the pairs; Fcur[t] = F[pos[t]][val[t]]
    double *kappa;             // q x q
    double *alpha, *beta;      // the pending update by variable and by value,
    double *ap, *bp;           // and by position (n + 64, zero beyond n)
    double *Fa, *Fb;           // F[w][a], F[w][b] of the last exchange by variable
    const int *start;          // first position of each value (0 for a value no variable has)
    int W;                     // n + 64: the width of R and C
    float *R, *C;              // tabu penalties: R[r][u] of variable r at val[u]; C[k][u] of pos[u] at value k
} Swap;

// The tabu queues, shared with sparse_swap.c: per value c, the variables that left c, with the step, in a ring of
// tau[c] + 1 entries at off[c] (at most one variable leaves a value per step). last[v q + c]: the step at which v
// last left c. The values due at a step, those whose oldest entry's tenure ends then, by step modulo R (the longest
// tenure plus one): dhead[step % R], linked by dnext (a value listed once, for its oldest entry); dc, scratch.
typedef struct {
    int q; const int64_t *tau; int64_t *off; int *var; long *when, *head, *tail, *last;
    long R; int *dhead, *dnext, *dc;
} Tabu;

static void tabu_new(Tabu *tb, int n, int q, const int64_t *tenure, Ws *w) {
    tb->q = q; tb->tau = tenure;
    tb->off = ws_take(w, sizeof(int64_t) * (q + 1), 0);
    tb->off[0] = 0;
    for (int c = 0; c < q; c++) tb->off[c + 1] = tb->off[c] + tenure[c] + 1;
    tb->var = ws_take(w, sizeof(int) * tb->off[q], 0); tb->when = ws_take(w, sizeof(long) * tb->off[q], 0);
    tb->head = ws_take(w, sizeof(long) * q, 1); tb->tail = ws_take(w, sizeof(long) * q, 1);
    tb->last = ws_take(w, sizeof(long) * (long)n * q, 0);
    for (long i = 0; i < (long)n * q; i++) tb->last[i] = -1;
    tb->R = 1;
    for (int c = 0; c < q; c++) if (tenure[c] + 1 > tb->R) tb->R = tenure[c] + 1;
    tb->dhead = ws_take(w, sizeof(int) * tb->R, 0);
    tb->dnext = ws_take(w, sizeof(int) * q, 0); tb->dc = ws_take(w, sizeof(int) * q, 0);
    for (long i = 0; i < tb->R; i++) tb->dhead[i] = -1;
}

// Value c's oldest entry ends its tenure at step `at`.
static inline void tabu_due(Tabu *tb, int c, long at) {
    const long s = at % tb->R;
    tb->dnext[c] = tb->dhead[s]; tb->dhead[s] = c;
}

// The (variable, value) whose tenure is over at this step and that have not been renewed since, into out as
// variable * q + value, by value ascending (the values due at the step only: called at every step of a call);
// returns how many.
static int tabu_expire(Tabu *tb, long step, long *out) {
    const long s = step % tb->R;
    int m = 0;
    for (int c = tb->dhead[s]; c >= 0; c = tb->dnext[c]) {
        int k = m++;
        for (; k > 0 && tb->dc[k - 1] > c; k--) tb->dc[k] = tb->dc[k - 1];
        tb->dc[k] = c;
    }
    tb->dhead[s] = -1;
    int cnt = 0;
    for (int k = 0; k < m; k++) {
        const int c = tb->dc[k];
        const long cap = tb->tau[c] + 1;
        while (tb->head[c] < tb->tail[c]) {
            const long i = tb->off[c] + tb->head[c] % cap;
            if (tb->when[i] > step - tb->tau[c]) { tabu_due(tb, c, tb->when[i] + tb->tau[c]); break; }
            tb->head[c]++;
            const long vc = (long)tb->var[i] * tb->q + c;
            if (tb->last[vc] == tb->when[i]) out[cnt++] = vc;
        }
    }
    return cnt;
}

// Variable v left value c at this step; returns whether its return to c is tabu now (value c has a tenure).
static int tabu_push(Tabu *tb, int v, int c, long step) {
    tb->last[(long)v * tb->q + c] = step;
    if (tb->tau[c] == 0) return 0;
    const long j = tb->off[c] + tb->tail[c] % (tb->tau[c] + 1);
    tb->var[j] = v; tb->when[j] = step; tb->tail[c]++;
    if (tb->tail[c] - tb->head[c] == 1) tabu_due(tb, c, step + tb->tau[c]);
    return 1;
}

// One pass: applies the pending update to D, scores every pair and returns the first pair at the maximum as its
// row *t_out and column *u_out.
static inline void swap_pass(const Swap *S, const float *g, float T, int *t_out, int *u_out) SVE_STREAMING {
    float bv = -__builtin_inff(); int64_t bf = 0; int bt = 0;
    for (int t = 0; t < S->n; t++) {
        const int64_t lo = S->rs[t], hi = S->rs[t + 1];
        const double at = S->ap[t], btv = S->bp[t];
        const float *p1 = S->R + (long)S->pos[t] * S->W, *p2 = S->C + (long)S->val[t] * S->W;
        for (int64_t j = lo; j < hi; j += 64) {
            const int64_t u0 = S->e[t] + (j - lo);
            const float v = swap_chunk(S->D + j, g + j, S->ap + u0, S->bp + u0, p1 + u0, p2 + u0, at, btv, T);
            if (v > bv) { bv = v; bf = j; bt = t; }
        }
    }
    const int64_t u0 = S->e[bt] + (bf - S->rs[bt]);
    const float *p1 = S->R + (long)S->pos[bt] * S->W, *p2 = S->C + (long)S->val[bt] * S->W;
    for (int i = 0; i < 64; i++) {
        if (swap_sc(S->D[bf + i], p1[u0 + i], p2[u0 + i], g[bf + i], T) != bv) continue;
        *t_out = bt; *u_out = (int)(u0 + i);
        return;
    }
    __builtin_trap();
}

// D of the current state, with no update pending.
static void swap_fill(Swap *S, Ws *w) {
    const int n = S->n, q = S->q;
    double *FT = ws_take(w, sizeof(double) * (long)n * q, 0);   // F by value, then variable
    for (int w = 0; w < n; w++) for (int k = 0; k < q; k++) FT[(long)k * n + w] = S->F[(long)w * q + k];
    for (int t = 0; t < n; t++) S->Fcur[t] = S->F[(long)S->pos[t] * q + S->val[t]];
    for (int t = 0; t < n; t++) {
        const int r = S->pos[t], a = S->val[t], e = S->e[t];
        const double *Ar = S->A + (long)r * n, *Fr = S->F + (long)r * q, *Fta = FT + (long)a * n;
        const double *ka = S->kappa + (long)a * q;
        double *row = S->D + S->rs[t];
        for (int u = e; u < n; u++) {
            const int s = S->pos[u], b = S->val[u];
            row[u - e] = (Fr[b] - S->Fcur[t]) + (Fta[s] - S->Fcur[u]) + Ar[s] * ka[b];
        }
        for (int64_t j = n - e; j < S->rs[t + 1] - S->rs[t]; j++) row[j] = __builtin_inf();
    }
    if (!w) free(FT);
}

// Stores the dE of the pair of positions x, y with the pending update added back.
static inline void swap_store(Swap *S, int x, int y, double de) {
    if (x > y) { const int w = x; x = y; y = w; }
    S->D[S->rs[x] + (y - S->e[x])] = de + (S->ap[x] - S->ap[y]) * (S->bp[x] - S->bp[y]);
}

// The exchange of positions t and u: positions, the pending update, F, and the pairs of t and u.
static void swap_step(Swap *S, int t, int u) {
    const int n = S->n, q = S->q, r = S->pos[t], s = S->pos[u], a = S->val[t], b = S->val[u];
    const double *Ar = S->A + (long)r * n, *As = S->A + (long)s * n, *Ba = S->B + (long)a * q, *Bb = S->B + (long)b * q;
    const double *ka = S->kappa + (long)a * q, *kb = S->kappa + (long)b * q;
    S->pos[t] = s; S->pos[u] = r; S->at[s] = t; S->at[r] = u;
    for (int w = 0; w < n; w++) S->alpha[w] = Ar[w] - As[w];
    for (int k = 0; k < q; k++) S->beta[k] = Bb[k] - Ba[k];
    for (int x = 0; x < n; x++) { S->ap[x] = S->alpha[S->pos[x]]; S->bp[x] = S->beta[S->val[x]]; }
    for (int w = 0; w < n; w++) {
        double *Fw = S->F + (long)w * q; const double aw = S->alpha[w];
        for (int k = 0; k < q; k++) Fw[k] += aw * S->beta[k];
        S->Fa[w] = Fw[a]; S->Fb[w] = Fw[b];
    }
    for (int x = 0; x < n; x++) S->Fcur[x] += S->ap[x] * S->bp[x];
    const double *Fs = S->F + (long)s * q, *Fr = S->F + (long)r * q;
    S->Fcur[t] = Fs[a]; S->Fcur[u] = Fr[b];
    for (int y = 0; y < n; y++) {   // the pairs of t (now s at a), the pair (t, u) included
        const int d = S->val[y], z = S->pos[y];
        if (y != t && d != a) swap_store(S, t, y, (Fs[d] - S->Fcur[t]) + (S->Fa[z] - S->Fcur[y]) + As[z] * ka[d]);
    }
    for (int y = 0; y < n; y++) {   // the pairs of u (now r at b)
        const int d = S->val[y], z = S->pos[y];
        if (y != u && y != t && d != b)
            swap_store(S, u, y, (Fr[d] - S->Fcur[u]) + (S->Fb[z] - S->Fcur[y]) + Ar[z] * kb[d]);
    }
}

// Sets the penalty of variable v at value k: in R over the positions of k, in C at v's position.
static inline void swap_pen(Swap *S, int v, int k, float p) {
    float *Rv = S->R + (long)v * S->W;
    for (int x = S->start[k]; x < S->e[S->start[k]]; x++) Rv[x] = p;
    S->C[(long)k * S->W + S->at[v]] = p;
}

// The tabu after the exchange of positions t and u: the columns t and u of C follow their new variables, the
// (variable, value) whose tenure is over leave, and the two variables that moved become tabu at the values they left.
static void swap_tabu(Swap *S, Tabu *tb, long *out, int t, int u, long step, double beta, double lambda) {
    const int q = S->q, r = S->pos[u], s = S->pos[t];   // r now at u, s at t
    for (int k = 0; k < q; k++) {
        S->C[(long)k * S->W + t] = S->R[(long)s * S->W + S->start[k]];
        S->C[(long)k * S->W + u] = S->R[(long)r * S->W + S->start[k]];
    }
    const int cnt = tabu_expire(tb, step, out);
    for (int i = 0; i < cnt; i++) swap_pen(S, (int)(out[i] / q), (int)(out[i] % q), 0.0f);
    const int left[2] = {r, s}, from[2] = {S->val[t], S->val[u]};
    for (int i = 0; i < 2; i++)
        if (tabu_push(tb, left[i], from[i], step)) swap_pen(S, left[i], from[i], (float)(lambda / beta));
}

static _Thread_local double ss_cpu_end;   // process CPU deadline for the current walk or level (0: none)

void pfa_swap_deadline(double cpu_end) { ss_cpu_end = cpu_end; }

ANNEAL_ATTR static void swap_loop(Swap *S, Tabu *tb, long *out, const float *noise, long nsteps, double beta_start,
                                  double beta_max, double *E_io, double *best_io, int *best_pos, double *late_io,
                                  int *late_pos, double *marks, uint64_t seed, double lambda) {
    const int n = S->n;
    const uint64_t P = (uint64_t)S->rs[n];
    double E = *E_io, best = *best_io, beta = beta_start, dbeta = (beta_max - beta_start) / (double)(nsteps - 1);
    uint64_t x = seed | 1;
    int at_best = 0;   // the current state is the best one of this half, not yet in best_pos
    long step = 0;
    uint64_t read = 0;   // pairs scored since the deadline was last read
    for (; step < nsteps; step++) {
        if (ss_cpu_end > 0 && (!(step & 63) || read >= 1ULL << 17)) { read = 0; if (cpu_now() >= ss_cpu_end) break; }
        read += P;
        if (step == 3 * nsteps / 4) marks[1] = best;   // the half's lowest at three quarters
        if (step == nsteps / 2) {   // the second half starts: its lowest state so far is the current one
            marks[0] = E;   // the energy at the half
            if (at_best) __builtin_memcpy(best_pos, S->pos, sizeof(int) * n);
            *best_io = best; best = E; best_pos = late_pos; at_best = 1;
        }
        beta += dbeta;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        const float *g = noise + (int64_t)(((x * 2685821657736338717ULL) >> 32) * P >> 32);
        int t, u;
        swap_pass(S, g, (float)(1.0 / beta), &t, &u);
        const double dE = S->D[S->rs[t] + (u - S->e[t])];
        if (at_best && dE >= 0.0) { __builtin_memcpy(best_pos, S->pos, sizeof(int) * n); at_best = 0; }   // leaving it
        E += dE;
        swap_step(S, t, u);
        swap_tabu(S, tb, out, t, u, step, beta, lambda);
        if (E < best) { best = E; at_best = 1; }
    }
    if (at_best) __builtin_memcpy(best_pos, S->pos, sizeof(int) * n);
    if (step <= nsteps / 2) { *best_io = best; __builtin_memcpy(late_pos, best_pos, sizeof(int) * n); }   // stopped in the first half: its lowest stands for both
    *E_io = E; *late_io = best;
}

// A: n x n couplings between the variables; B: q x q table between the values; val, e: per position its value and
// the first position of its row of pairs; rs: n + 1 row starts in D (rows padded to multiples of 64); pos: the
// variable at each position (updated in place); F: n x q, the fields of every variable at every value given the
// others (updated in place); D: rs[n] pairs (scratch); noise: rs[n] noise values
// stored twice; best_pos, late_pos: n positions each; tenure: per value, in steps (0: no tabu at that value); ws: the
// problem's workspace (pfa_ws_new) or NULL. As pfa_anneal_categorical otherwise.
void pfa_anneal_swap(const double *A, const double *B, int n, int q, const int *val, const int *e, const int64_t *rs,
                     int *pos, double *F, double *D, const float *noise, long nsteps, double beta_start,
                     double beta_max, double *E_io, double *best_io, int *best_pos, double *late_io, int *late_pos,
                     double *marks, uint64_t seed, double lambda, const int64_t *tenure, void *ws) {
    Ws *w = ws ? ws : pfa_ws_new();
    ws_reset(w);
    int *start = ws_take(w, sizeof(int) * q, 1);   // first position of each value present
    for (int t = n - 1; t >= 0; t--) start[val[t]] = t;
    Swap S = {n, q, A, B, val, e, rs, pos, ws_take(w, sizeof(int) * n, 0), F, D, ws_take(w, sizeof(double) * n, 0),
              ws_take(w, sizeof(double) * (long)q * q, 0), ws_take(w, sizeof(double) * n, 0), ws_take(w, sizeof(double) * q, 0),
              ws_take(w, sizeof(double) * (n + 64), 1), ws_take(w, sizeof(double) * (n + 64), 1), ws_take(w, sizeof(double) * n, 0),
              ws_take(w, sizeof(double) * n, 0), start, n + 64, ws_take(w, sizeof(float) * (long)n * (n + 64), 1),
              ws_take(w, sizeof(float) * (long)q * (n + 64), 1)};
    for (int t = 0; t < n; t++) S.at[pos[t]] = t;
    for (int a = 0; a < q; a++)
        for (int b = 0; b < q; b++)
            S.kappa[(long)a * q + b] = 2.0 * B[(long)a * q + b] - B[(long)a * q + a] - B[(long)b * q + b];
    swap_fill(&S, w);
    Tabu tb;
    tabu_new(&tb, n, q, tenure, w);
    long *out = ws_take(w, sizeof(long) * (q + 1), 0);   // the (variable, value) leaving the tabu at a step: one per value
    swap_loop(&S, &tb, out, noise, nsteps, beta_start, beta_max, E_io, best_io, best_pos, late_io, late_pos, marks,
              seed, lambda);
    if (!ws) pfa_ws_free(w);
}

// The separable draw, for couplings too dense for sparse_swap.c and values few enough: the same moves, tabu and
// schedule as above, with no table of pairs. The exchange of r at a and s at b has the weight exp(x_r(b) + x_s(a)
// - beta A_rs kappa(a, b)), x_r(b) = -beta (F_r(b) - F_r(a)) - lambda [r tabu at b] the single move's; the first two
// factor by classes (the variables at a, each by its x_r(b): the class a -> b, of sum Z(a -> b)), and A_rs kappa(a, b)
// is at least m(a, b), kappa(a, b) times the least (kappa >= 0) or the largest coupling. A draw picks the block of
// values {a, b} by Z(a -> b) Z(b -> a) exp(-beta m(a, b)), one variable from each class by its weight, and keeps the
// pair with probability exp(-beta (A_rs kappa(a, b) - m(a, b))): rejection, so a kept pair has exactly the weight
// above. After SWAP_SEP_TRIES draws none kept (cold: the classes' best few are coupled strongly), the step draws from
// every pair by that weight but those that cannot reach e^-SWAP_SEP_CUT of the heaviest drawn: a variable whose x
// with its other class's largest is under that is left out (its pairs weigh less than the sum's rounding). A step
// is O(n h) for h values held (the classes' weights: an exponential a variable and other value; F) and the
// enumeration's pairs where it runs.
#define SWAP_SEP_TRIES 64
#define SWAP_SEP_CUT 46.0   // e^-46: under 2^-66

static _Thread_local long sep_stat[4];   // draws, steps enumerated, steps, and the entries the zero-temperature steps
// read (each class's variables, the windows' pairs, F): summed over the calls since the last read

void pfa_swap_sep_stats(long *out) { for (int i = 0; i < 4; i++) { out[i] = sep_stat[i]; sep_stat[i] = 0; } }

// The index of the first entry of c[lo .. hi) (ascending) above z, hi - 1 at most.
static inline int sep_find(const double *c, int lo, int hi, double z) {
    int l = lo, h = hi - 1;
    while (l < h) { const int m = (l + h) >> 1; if (c[m] > z) h = m; else l = m + 1; }
    return l;
}

static inline long sep_find_l(const double *c, long hi, double z) {
    long l = 0, h = hi - 1;
    while (l < h) { const long m = (l + h) >> 1; if (c[m] > z) h = m; else l = m + 1; }
    return l;
}

// At beta_start = +inf the walk is at zero temperature: each step makes the exchange of lowest dE, ties drawn, among
// those the tabu allows, now hard: a pair with a tabu variable only when it takes the walk below its lowest (*low_io,
// the aspiration); a class whose variables are all tabu is read without it. With d_r = F_r(b) - F_r(a), the pair's dE
// is d_r + d_s + A_rs kappa(a, b), the last term within [m(a, b), the other end], so only the variables whose d is
// within that range of the least partner they may take (free partners for a free variable; tabu ones only below the
// aspiration) can make the lowest: it is found exactly over those windows.
// As pfa_anneal_swap otherwise, without e, rs, D and noise, and with: period > 0, a tenure times 1, 2, 4 or 8 by the
// step's place in each period of that many steps (OBMA's ruler); arange, the least and largest coupling of two
// different variables; until, n x q, the walk's last step at which the return of variable v to value c is tabu (set
// when v leaves c: the step plus the tenure there; -1: none), and clock, the walk's steps before this call (both in
// place: the tabu outlives the call); low_io, the walk's lowest (in place); most, at zero temperature, the entries
// (as counted in pfa_swap_sep_stats) the call may read, -1 for no end: a step whose entries, known once its candidates
// are, would pass it is not made, the refusal counted (common.c's cap) and the call returns.
void pfa_anneal_swap_sep(const double *A, const double *B, int n, int q, const int *val, int *pos, double *F,
                         long nsteps, double beta_start, double beta_max, double *E_io, double *best_io, int *best_pos,
                         double *late_io, int *late_pos, double *marks, uint64_t seed, double lambda,
                         const int64_t *tenure, long period, const double *arange, int64_t *until, int64_t *clock,
                         double *low_io, long most) {
    static const int ruler[15] = {1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1};
    const int cold = !(beta_start < __builtin_inf());
    int *at = malloc(sizeof(int) * n), *vs = malloc(sizeof(int) * (q + 1)), *lo = malloc(sizeof(int) * q),
        *hi = malloc(sizeof(int) * q);
    int h = 0;   // the values held, in block order: vs[i] at positions lo[i] .. hi[i] - 1
    for (int t = 0; t < n; t++) {
        at[pos[t]] = t;
        if (t == 0 || val[t] != val[t - 1]) { vs[h] = val[t]; lo[h] = t; h++; }
        hi[h - 1] = t + 1;
    }
    const double amin = arange[0], amax = arange[1];
    const int nb = h * (h - 1) / 2;   // blocks of two values held, i < j
    int *bi = malloc(sizeof(int) * (nb + 1)), *bj = malloc(sizeof(int) * (nb + 1));
    double *kap = malloc(sizeof(double) * (nb + 1)), *mab = malloc(sizeof(double) * (nb + 1)),
           *cb = malloc(sizeof(double) * (nb + 1));
    for (int i = 0, k = 0; i < h; i++)
        for (int j = i + 1; j < h; j++, k++) {
            const int a = vs[i], b = vs[j];
            bi[k] = i; bj[k] = j;
            kap[k] = 2.0 * B[(long)a * q + b] - B[(long)a * q + a] - B[(long)b * q + b];
            mab[k] = kap[k] >= 0.0 ? kap[k] * amin : kap[k] * amax;
        }
    // L[j n + t]: x of the variable at position t moving to value vs[j] (at zero temperature its d); C the same as
    // cumulative weights per class
    double *L = malloc(sizeof(double) * (long)h * n), *C = malloc(sizeof(double) * (long)h * n);
    double *lz = malloc(sizeof(double) * h * h), *mx = malloc(sizeof(double) * h * h);   // log Z and the largest x
    // of the class i -> j at i h + j (at zero temperature the least d of its free variables and of all)
    int *sv = malloc(sizeof(int) * 2L * n * h);   // the enumeration's variables of each class
    long np = 0, pcap = 1024;   // its pairs: log weight (then cumulative weight), positions, block
    double *pv = malloc(sizeof(double) * pcap);
    int *pt = malloc(sizeof(int) * pcap), *pu = malloc(sizeof(int) * pcap), *pk = malloc(sizeof(int) * pcap);
    // zero temperature: whether the variable at a position is free of the tabu toward each value (fr), per class i -> j
    // whether it is read without its tabu (ca), its block (kix, then the candidate counts) and where its candidates
    // start in sv (coff)
    char *fr = malloc((size_t)h * n), *ca = malloc((size_t)h * h);
    int *kix = malloc(sizeof(int) * 2 * h * h), *coff = malloc(sizeof(int) * h * h);
    double *dB = malloc(sizeof(double) * q);
    char *mk = cold ? calloc(n, 1) : NULL;   // zero temperature: the candidates' variables, for their order by variable
    for (int i = 0, k = 0, o = 0; i < h; i++)
        for (int j = 0; j < h; j++) {
            if (j > i) kix[i * h + j] = kix[j * h + i] = k++;
            if (j != i) { coff[i * h + j] = o; o += hi[i] - lo[i]; }
        }
    double E = *E_io, best = *best_io, beta = beta_start, dbeta = (beta_max - beta_start) / (double)(nsteps - 1);
    uint64_t rng = seed | 1;
    int at_best = 0;
    long step = 0, now = *clock;   // now: the walk's step
    long read = 0, since = 0;      // zero temperature: the entries read in the call; work of any step since the deadline was read
    for (; step < nsteps && nb > 0; step++, now++) {
        if (ss_cpu_end > 0 && (!(step & 63) || since >= 1L << 17)) { since = 0; if (cpu_now() >= ss_cpu_end) break; }
        if (step == 3 * nsteps / 4) marks[1] = best;
        if (step == nsteps / 2) {
            marks[0] = E;
            if (at_best) __builtin_memcpy(best_pos, pos, sizeof(int) * n);
            *best_io = best; best = E; best_pos = late_pos; at_best = 1;
        }
        sep_stat[2]++;
        const long tp = period > 0 ? now % period : 0, osc = tp > 0 ? ruler[(tp - 1) * 15 / period] : 1;
        int t = -1, u = -1, k = 0;
        if (cold) {
            // class by class, in position order (the least d's kept in registers): d = F_r(b) - F_r(a) of the
            // variable at position t toward each other value held at L[j n + t], free of the tabu at fr[j n + t]; per
            // class i -> j the least d of its free variables (all of them when none is free: the class read without
            // its tabu, ca[i h + j]) in lz, of all in mx
            for (int i = 0; i < h; i++) {
                const int a = vs[i];
                for (int j = 0; j < h; j++) {
                    if (j == i) continue;
                    const int b = vs[j];
                    double *restrict Lj = L + (long)j * n, fmn = __builtin_inf(), amn = __builtin_inf();
                    char *restrict fj = fr + (long)j * n;
                    for (int t2 = lo[i]; t2 < hi[i]; t2++) {
                        const int r = pos[t2];
                        const double x = F[(long)r * q + b] - F[(long)r * q + a];
                        const int tabu = now <= until[(long)r * q + b];
                        Lj[t2] = x; fj[t2] = !tabu;
                        amn = fmin(amn, x);
                        fmn = tabu ? fmn : fmin(fmn, x);
                    }
                    ca[i * h + j] = fmn == __builtin_inf();
                    lz[i * h + j] = ca[i * h + j] ? amn : fmn; mx[i * h + j] = amn;
                }
            }
            // the coupling term of block k lies in [mab, mhi]: a free pair is at most ub, the least over the blocks of
            // their least free d's and mhi; a pair with a tabu variable needs E + dE < the walk's lowest (aspiration).
            // A variable is a candidate only if its d with the least d of a partner it may pair with and mab passes
            // that: a free variable's free partners (lz) at ub, or tabu ones (mx) below min(ub, the aspiration); a
            // tabu variable's partners (mx) below the latter. The thresholds are raised by slack, 16 rounding units of
            // the magnitudes they are computed from, so rounding never drops a candidate (in exact arithmetic the
            // best pair's variables pass them; a variable admitted by the slack alone is read like any other).
            double ub = __builtin_inf(), mag = 0.0;
            for (int kk = 0; kk < nb; kk++) {
                const double mhi = kap[kk] >= 0.0 ? kap[kk] * amax : kap[kk] * amin;
                const double v = lz[bi[kk] * h + bj[kk]] + lz[bj[kk] * h + bi[kk]] + mhi;
                if (v < ub) ub = v;
                mag = fmax(mag, fabs(lz[bi[kk] * h + bj[kk]]) + fabs(lz[bj[kk] * h + bi[kk]]) + fabs(mhi) + fabs(mab[kk]));
            }
            for (int c = 0; c < h * h; c++) if (c % (h + 1)) mag = fmax(mag, fabs(mx[c]));
            if (*low_io < __builtin_inf()) mag += fabs(*low_io) + fabs(E);
            const double tcap = fmin(ub, *low_io - E), slack = 16.0 * 0x1p-52 * (2.0 * mag + fabs(ub));
            int *cnt = kix + h * h;   // the candidates of class i -> j (positions) at sv + coff[i h + j]
            for (int i = 0; i < h; i++)
                for (int j = 0; j < h; j++) {
                    if (j == i) continue;
                    const int c = i * h + j, o = j * h + i;
                    const double tt = tcap - mx[o] - mab[kix[c]] + slack, tf = fmax(ub - lz[o] - mab[kix[c]] + slack, tt);
                    const double th[2] = {tf, ca[c] ? tf : tt};   // free, tabu
                    const double *Lj = L + (long)j * n;
                    const char *fj = fr + (long)j * n;
                    int *out = sv + coff[c], m = 0;
                    for (int t2 = lo[i]; t2 < hi[i]; t2++) if (Lj[t2] <= th[!fj[t2]]) out[m++] = t2;
                    if ((long)m * m > 4L * n) {   // by variable, so a row of A is read in order: many by a pass over
                        for (int e = 0; e < m; e++) mk[pos[out[e]]] = 1;   // the variables (the same order, in O(n))
                        int w = 0;
                        for (int r = 0; r < n; r++) if (mk[r]) { mk[r] = 0; out[w++] = at[r]; }
                        since += n;
                    } else {
                        for (int e = 1; e < m; e++) {   // few by insertion
                            const int v = out[e], pv_ = pos[v];
                            int g = e;
                            while (g > 0 && pos[out[g - 1]] > pv_) { out[g] = out[g - 1]; g--; }
                            out[g] = v;
                        }
                        since += (long)m * m / 4;
                    }
                    cnt[c] = m;
                }
            long cost = (long)n * h + (long)n * (h - 1) + 2L * n * q;   // the step's entries, as sep_stat[3] counts them
            for (int kk = 0; kk < nb; kk++) cost += (long)cnt[bi[kk] * h + bj[kk]] * cnt[bj[kk] * h + bi[kk]];
            if (most >= 0 && cost > most - read) { cap_refused++; break; }   // past the call's end: not made
            read += cost; since += cost;
            double bd = __builtin_inf();
            int ties = 0;
            for (int kk = 0; kk < nb; kk++) {
                const int i = bi[kk], j = bj[kk];
                const double *Lj = L + (long)j * n, *Li = L + (long)i * n;
                const char *fj = fr + (long)j * n, *fi = fr + (long)i * n;
                const int *R = sv + coff[i * h + j], *Q = sv + coff[j * h + i], nr = cnt[i * h + j], nc = cnt[j * h + i];
                const int ai = ca[i * h + j], aj = ca[j * h + i];
                sep_stat[3] += (long)nr * nc;
                for (int e = 0; e < nr; e++) {
                    const int x = R[e], fx = fj[x] || ai;
                    const double *Ax = A + (long)pos[x] * n;
                    const double dx = Lj[x];
                    for (int g = 0; g < nc; g++) {
                        const int y = Q[g];
                        const double v = dx + Li[y] + Ax[pos[y]] * kap[kk];
                        if (v > bd || (!(fx && (fi[y] || aj)) && !(E + v < *low_io))) continue;
                        if (v < bd) { bd = v; t = x; u = y; k = kk; ties = 1; }
                        else if (rng_below(&rng, ++ties) == 0) { t = x; u = y; k = kk; }
                    }
                }
            }
            sep_stat[3] += (long)n * h + (long)n * (h - 1) + 2L * n * q;
            if (t < 0) abort();   // unreachable: the pair of least d's of the block of ub passes the thresholds and the tabu
                                  // (a class all tabu is read without it)
        } else {
        beta += dbeta;
        // the classes
        for (int i = 0; i < h; i++) {
            const int a = vs[i];
            for (int j = 0; j < h; j++) {
                if (j == i) continue;
                const int b = vs[j];
                double *Lj = L + (long)j * n, *Cj = C + (long)j * n, top = -__builtin_inf();
                for (int t = lo[i]; t < hi[i]; t++) {
                    const int r = pos[t];
                    double x = -beta * (F[(long)r * q + b] - F[(long)r * q + a]);
                    if (now <= until[(long)r * q + b]) x -= lambda;
                    Lj[t] = x;
                    if (x > top) top = x;
                }
                double z = 0.0;
                for (int t = lo[i]; t < hi[i]; t++) { z += exp(Lj[t] - top); Cj[t] = z; }
                lz[i * h + j] = top + log(z);
                mx[i * h + j] = top;
            }
        }
        double top = -__builtin_inf();
        for (int k = 0; k < nb; k++) {
            cb[k] = lz[bi[k] * h + bj[k]] + lz[bj[k] * h + bi[k]] - beta * mab[k];
            if (cb[k] > top) top = cb[k];
        }
        double zb = 0.0;
        for (int k = 0; k < nb; k++) { zb += exp(cb[k] - top); cb[k] = zb; }
        double vbest = -__builtin_inf();   // the largest log weight of a pair drawn
        for (int d = 0; d < SWAP_SEP_TRIES && t < 0; d++) {
            sep_stat[0]++;
            k = nb > 1 ? sep_find(cb, 0, nb, rng_unit(&rng) * zb) : 0;
            const int i = bi[k], j = bj[k];
            const double *Cj = C + (long)j * n, *Ci = C + (long)i * n;
            const int tt = sep_find(Cj, lo[i], hi[i], rng_unit(&rng) * Cj[hi[i] - 1]);
            const int uu = sep_find(Ci, lo[j], hi[j], rng_unit(&rng) * Ci[hi[j] - 1]);
            const double c = A[(long)pos[tt] * n + pos[uu]] * kap[k] - mab[k];
            if (c <= 0.0 || rng_unit(&rng) < exp(-beta * c)) { t = tt; u = uu; }
            const double v = L[(long)j * n + tt] + L[(long)i * n + uu] - beta * (c + mab[k]);
            if (v > vbest) vbest = v;
        }
        if (t < 0) {   // the pairs by their weights, each class's variables whose weight could reach e^-SWAP_SEP_CUT of
            sep_stat[1]++;   // the largest drawn (the rest weigh less than the sum's rounding)
            int m = 0;
            for (int kk = 0; kk < nb; kk++) {
                const int i = bi[kk], j = bj[kk];
                const double fl = vbest - SWAP_SEP_CUT + beta * mab[kk];
                const double *Lj = L + (long)j * n, *Li = L + (long)i * n;
                const double ri = fl - mx[j * h + i], cj = fl - mx[i * h + j];
                int *R = sv + m, nr = 0;
                for (int x = lo[i]; x < hi[i]; x++) if (Lj[x] >= ri) R[nr++] = x;
                int *Q = R + nr, nc = 0;
                for (int y = lo[j]; y < hi[j]; y++) if (Li[y] >= cj) Q[nc++] = y;
                since += (long)nr * nc;
                for (int e = 0; e < nr; e++)
                    for (int g = 0; g < nc; g++) {
                        const int x = R[e], y = Q[g];
                        pv[np] = Lj[x] + Li[y] - beta * A[(long)pos[x] * n + pos[y]] * kap[kk];
                        pt[np] = x; pu[np] = y; pk[np] = kk;
                        if (++np == pcap) {
                            pcap *= 2;
                            pv = realloc(pv, sizeof(double) * pcap); pt = realloc(pt, sizeof(int) * pcap);
                            pu = realloc(pu, sizeof(int) * pcap); pk = realloc(pk, sizeof(int) * pcap);
                        }
                    }
                m += nr + nc;
            }
            double top2 = -__builtin_inf(), tot = 0.0;
            for (long e = 0; e < np; e++) if (pv[e] > top2) top2 = pv[e];
            for (long e = 0; e < np; e++) { tot += exp(pv[e] - top2); pv[e] = tot; }
            const long e = sep_find_l(pv, np, rng_unit(&rng) * tot);
            t = pt[e]; u = pu[e]; k = pk[e]; np = 0;
        }
        }
        const int r = pos[t], s = pos[u], a = val[t], b = val[u];
        const double dE = (F[(long)r * q + b] - F[(long)r * q + a]) + (F[(long)s * q + a] - F[(long)s * q + b])
                          + A[(long)r * n + s] * kap[k];
        if (at_best && dE >= 0.0) { __builtin_memcpy(best_pos, pos, sizeof(int) * n); at_best = 0; }
        E += dE;
        pos[t] = s; pos[u] = r; at[s] = t; at[r] = u;
        const double *Ar = A + (long)r * n, *As = A + (long)s * n, *Ba = B + (long)a * q, *Bb = B + (long)b * q;
        for (int c = 0; c < q; c++) dB[c] = Bb[c] - Ba[c];
        if (q == 2) {   // the same operations, unrolled
            const double d0 = dB[0], d1 = dB[1];
            for (int w = 0; w < n; w++) {
                const double aw = Ar[w] - As[w];
                F[2 * w] += aw * d0; F[2 * w + 1] += aw * d1;
            }
        } else
            for (int w = 0; w < n; w++) {
                const double aw = Ar[w] - As[w];
                double *Fw = F + (long)w * q;
                for (int c = 0; c < q; c++) Fw[c] += aw * dB[c];
            }
        until[(long)r * q + a] = now + tenure[a] * osc; until[(long)s * q + b] = now + tenure[b] * osc;
        if (E < best) { best = E; at_best = 1; }
        if (E < *low_io) *low_io = E;
    }
    if (at_best) __builtin_memcpy(best_pos, pos, sizeof(int) * n);
    if (step <= nsteps / 2) { *best_io = best; __builtin_memcpy(late_pos, best_pos, sizeof(int) * n); }
    *E_io = E; *late_io = best; *clock = now;
    free(mk); free(fr); free(ca); free(kix); free(coff); free(dB); free(at); free(vs); free(lo); free(hi); free(bi); free(bj); free(kap); free(mab); free(cb); free(L);
    free(C); free(lz); free(mx); free(sv); free(pv); free(pt); free(pu); free(pk);
}

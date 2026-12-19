// PFA sparse swap kernel (included by pfa.c): the exchanges of swap.c for problems where each variable is coupled to
// few others, with the same schedule, moves, tabu and bookkeeping. A is stored by rows of nonzero entries (ptr, idx,
// val; symmetric, columns ascending), and each coupled pair r < s has a number, pid[e] at both of its entries.
//   - F_r(k) is kept for every variable and value and changes on the two exchanged variables and their neighbours.
//   - The move is drawn with probability proportional to exp(beta x), x = -dE - tab_r(b) - tab_s(a) with tab the
//     tabu penalties by variable and value, in two parts. For a pair with A_rs = 0, x = x_r(b) + x_s(a) with
//     x_r(b) = -(F_r(b) - F_r(a_r)) - tab_r(b) the single move of r to b, so
//     the weights factor: the variables at value a form the class a -> b with the sum Z(a -> b) of their weights, and
//     the uncoupled pairs of the block of values (a, b) weigh Z(a -> b) Z(b -> a) - S(a, b), S the same products over
//     the coupled pairs of the block, kept as a running sum. A draw picks a block by that weight, then one variable
//     from each class by its weight, again while the two are coupled, and after 16 such draws by enumerating the two
//     classes (the pairs' weights are then as drawn, whatever the share of the coupled ones). The coupled pairs at
//     different values are the leaves of a second tree with their full x, and are drawn from it with its share of the
//     total. Together that is the distribution above.
//   - Each class is a tree of sums of its own (fan-out 8 as in sums.c), stored as one block (the forest below): the
//     class a -> b of m variables (the count of a) has levels 0 .. l, 8^l the smallest power of 8 at or above m;
//     level 0 its m leaves, each level above the sums of 8 entries below, every level below l padded with zeros only
//     to whole groups of 8, level l one entry, the class sum; a draw within it walks down from that entry. That is
//     the subtree an aligned class of 8^l leaves would have in one tree, less the groups of 8 that hold only zeros, so
//     every sum and walk is the same. Classes into or out of an absent value share one leaf of weight 0.
//     Variables sit in positions sorted by value as in swap.c; the leaf of a variable in a
//     class is its position's offset in its value's block. A draw in a class walks as it would from level lP, 8^lP
//     the largest class, over the class's entry and zeros (rounding that takes it past the class sum restarts it at
//     0), and the rebuild's rule below counts the leaves and levels of a tree of q (q - 1) classes of 8^lP leaves.
//   - Weights are at the beta of the last rebuild, beta0, as exp(beta0 (x - x0)) with x0 the class's reference (its
//     largest x then), a block's weight times exp(beta0 (x0(a -> b) + x0(b -> a) - X0)) and a coupled pair's
//     exp(beta0 (x - X0)), X0 an upper bound on the pairs' x then: every weight is then exp(beta0 (x - X0)). The draw
//     is corrected for the rise of beta since by rejection as in sums.c, against an upper bound on the pairs' x now,
//     from trees of maxima kept next to the sums. All weights are rebuilt by the rule of sums.c, and the running sums
//     S with them. Between rebuilds the references follow the x's where the weights would leave a double's range: a
//     class whose sum leaves [SS_LO, SS_HI] takes its largest x as its reference (its leaves and its block's S
//     recomputed), and a total out of that range takes a new X0 (the blocks' factors and the pairs' weights).
//   - A block whose uncoupled weight Z Z - S is below its rounding, 2^-40 of Z Z, gets 0 where that bound is below
//     2^-30 of the total weight; else the weight is summed directly over its variables r at a, w_r(b) times the
//     weight of the variables at b r is not coupled to, as Z(b -> a) less r's coupled ones while that leaves 2^-20 of
//     it or more (2^-33 of rounding at most), else by their own sum. A block of a value no variable holds gets 0 (its moves, of any x, are no
//     exchange and do not set X0).
//   - A step gives new x to the leaves of the exchanged variables and of their neighbours (one exponential each), to
//     the coupled pairs of those variables, and to the blocks of the classes touched.

#include "common.c"

// sums, and maxima of the x's; the leaves set since the last flush, and per entry the flush that last computed it
typedef struct {
    Sums s; double *mx[SUMS_LEVELS]; long cnt[SUMS_LEVELS];
    long *set, nset; int *at[SUMS_LEVELS], tick;
} Tree;

// the largest of 8, as a tree of pairs, the earlier of two equal ones kept: the first largest, as a scan finds it
static inline double max2(double a, double b) { return b > a ? b : a; }
static inline double max8(const double *m) {
    return max2(max2(max2(m[0], m[1]), max2(m[2], m[3])), max2(max2(m[4], m[5]), max2(m[6], m[7])));
}

// whether two doubles have the same bits
static inline int same_bits(double a, double b) {
    uint64_t u, v;
    __builtin_memcpy(&u, &a, 8); __builtin_memcpy(&v, &b, 8);
    return u == v;
}

static void tree_new(Tree *t, long n, Ws *w) {
    sums_alloc(&t->s, n, w, 0);
    long cnt = (n + 7) & ~7L;
    for (int l = 0; l <= t->s.top; l++) {
        t->cnt[l] = cnt;
        t->mx[l] = ws_take(w, sizeof(double) * cnt, 0);
        t->at[l] = ws_take(w, sizeof(int) * cnt, 1);
        for (long i = 0; i < cnt; i++) t->mx[l][i] = -__builtin_inf();
        cnt = ((cnt >> 3) + 7) & ~7L;
    }
    t->set = ws_take(w, sizeof(long) * t->cnt[0], 0); t->nset = 0; t->tick = 0;
}

// Leaf k gets weight w and value x; the entries above it follow at the next flush. Each leaf is set at most once
// between flushes.
static inline void tree_set(Tree *t, long k, double w, double x) {
    t->s.w[0][k] = w; t->mx[0][k] = x;
    t->set[t->nset++] = k;
}

// The entries above the leaves set since the last flush, each computed once from its 8 entries below.
static void tree_flush(Tree *t) {
    long m = t->nset, *c = t->set;
    t->tick++;
    for (int l = 1; l <= t->s.top; l++) {
        long kept = 0;
        for (long i = 0; i < m; i++) {
            const long p = c[i] >> 3;
            if (t->at[l][p] == t->tick) continue;
            t->at[l][p] = t->tick;
            c[kept++] = p;
            t->s.w[l][p] = sums_8(t->s.w[l - 1] + 8 * p);
            t->mx[l][p] = max8(t->mx[l - 1] + 8 * p);
        }
        m = kept;
    }
    t->nset = 0;
}

// All entries above the leaves, after the leaves were set directly.
static void tree_levels(Tree *t) {
    for (int l = 1; l <= t->s.top; l++)
        for (long c = 0; c < t->cnt[l - 1] / 8; c++) {
            t->s.w[l][c] = sums_8(t->s.w[l - 1] + 8 * c);
            t->mx[l][c] = max8(t->mx[l - 1] + 8 * c);
        }
}

// The classes' trees, each a block of entries (its levels in turn, from its first leaf); per entry its weight or sum,
// its x's largest, its x (leaves), the flush that last computed it; the leaves set since the last flush, as their
// offset in their class and the class.
typedef struct { double *w, *mx, *x; int *at, tick; long *set; int *setc; long nset; } Forest;
#define SS_LV (SUMS_LEVELS + 1)   // the levels of a class at most (a count is an int: below 8^11)
typedef struct { int size, levels; long start[SS_LV]; } SSShape;

static inline double tree_total(const Tree *t) { return sums_8(t->s.w[t->s.top]); }
static inline double tree_max(const Tree *t) { return max8(t->mx[t->s.top]); }

// The leaf under entry c of level l (level top + 1, entry 0: the whole tree) that r, in [0, its sum), falls in.
static inline long tree_walk(const Tree *t, int l, long c, double r) {
    for (; l > 0; l--) {
        const double *w = t->s.w[l - 1] + 8 * c;
        int k = 0, last = 0;
        for (; k < 8; k++) {
            if (w[k] > 0.0) last = k;
            if (r < w[k]) break;
            r -= w[k];
        }
        if (k == 8) { k = last; r = 0.0; }   // rounding took r past the end
        c = 8 * c + k;
    }
    return c;
}

// The weight of x relative to x0 at beta: 0 for a move that does not exist (x = -inf), at any beta.
static inline double ss_w(double beta, double x, double x0) {
    return x > -__builtin_inf() ? sums_weight(beta * (x - x0)) : 0.0;
}

typedef struct {
    int n, q, lP;                           // variables, values, the largest class size 8^lP
    long *off, *top;                        // per class its first leaf and its sum's entry
    const SSShape **shape;                  // tree layout shared by classes with the same source value
    const int64_t *ptr; const int *idx; const double *val; const int *pid;   // A, and the pair of each entry
    const int *pr, *ps; int np;             // the coupled pairs, r < s
    const double *B; double *kappa;
    int *start, *count;                     // positions of each value: start[v] .. start[v] + count[v]
    int *pos, *at, *x;                      // variable at each position; position and value of each variable
    double *F, *Fcur, *tab;                 // F by variable and value; F of the current value; tabu penalties by
                                            // variable and value
    Forest L; Tree K, C;                    // the classes, the blocks, the coupled pairs
    int *ba, *bb;                           // the values of each block
    double *x0c, *fac, X0, beta0;           // see above
    double *S, *fterm; int *fblk;           // per block, the factorized weight of its coupled pairs; per pair, its
                                            // term in S and the block it is in
    long leaves, rejected; int levels;      // leaves and levels of the rebuild's rule; draws rejected since the rebuild
    long rebuilds;                          // the rebuilds made
    int *mark, tick;                        // mark[v] == tick: v is in list
    int *list, nlist;                       // the variables whose x changed this step
    int *bmark, *blist, nblist;             // the same for blocks
    int *pmark;                             // the same for pairs
    int *nmark, ntick; double *scratch;     // for the enumeration of a block
    uint64_t *cut; int64_t *cptr; const int64_t *mirror;  // per row of A a bit an entry: its two variables at different values
                                            // (words cptr[w] ..); the entry of the same pair in the other's row
    double *rweight, rtotal; int rblk;      // the enumeration's weights of r and their sum for block rblk (-1: none),
                                            // kept while the state and the weights hold (within one draw)
    double *rest, *loff;                    // per block its uncoupled weight before the factor, and its log offset
} SS;

#define SS_HI 0x1p400   // a class's sum and the total weight are kept in [SS_LO, SS_HI] (or 0 over no move)
#define SS_LO 0x1p-400
#define SS_TINY 0x1p-900   // a block's uncoupled weight summed below this is summed again from the x's

static inline int ss_cls(const SS *S, int a, int b) { return b * (S->q - 1) + (a < b ? a : a - 1); }
static inline int ss_src(const SS *S, int c) {   // the value a of class c, a -> b
    const int b = c / (S->q - 1), a = c % (S->q - 1);
    return a < b ? a : a + 1;
}
static inline int ss_blk(const SS *S, int a, int b) {
    return a < b ? a * S->q - a * (a + 1) / 2 + (b - a - 1) : ss_blk(S, b, a);
}
static inline long ss_leaf(const SS *S, int w, int b) {
    return S->off[ss_cls(S, S->x[w], b)] + (S->at[w] - S->start[S->x[w]]);
}
static inline double ss_Z(const SS *S, int c) { return S->L.w[S->top[c]]; }    // class sum
static inline double ss_M(const SS *S, int c) { return S->L.mx[S->top[c]]; }   // its largest x
static inline long ss_size(const SS *S, int c) { return S->shape[c]->size; }
static long ss_walk(const SS *S, int c, double r) {   // the leaf of class c that r, in [0, its sum), falls in
    const SSShape *shape = S->shape[c];
    if (shape->levels < S->lP && !(r < ss_Z(S, c))) r = 0.0;
    const long *lv = shape->start;
    long j = 0;
    for (int l = shape->levels; l > 0; l--) {   // as tree_walk, within the class's block
        const double *w = S->L.w + S->off[c] + lv[l - 1] + 8 * j;
        int k = 0, last = 0;
        for (; k < 8; k++) {
            if (w[k] > 0.0) last = k;
            if (r < w[k]) break;
            r -= w[k];
        }
        if (k == 8) { k = last; r = 0.0; }   // rounding took r past the end
        j = 8 * j + k;
    }
    return S->off[c] + j;
}

// Leaf k of class c gets weight w and value x; the entries above it follow at the next flush (each leaf set at most
// once between flushes).
static inline void forest_set(SS *S, int c, long k, double w, double x) {
    Forest *f = &S->L;
    f->w[k] = w; f->mx[k] = x;
    f->set[f->nset] = k - S->off[c]; f->setc[f->nset++] = c;
}

// The entries above the leaves set since the last flush, each computed once from its 8 entries below.
static void forest_flush(SS *S) {
    Forest *f = &S->L;
    long m = f->nset, *j = f->set; int *cl = f->setc;
    f->tick++;
    for (int l = 1; l <= S->lP; l++) {
        long kept = 0;
        for (long i = 0; i < m; i++) {
            const int c = cl[i];
            const SSShape *shape = S->shape[c];
            if (shape->levels < l) continue;
            const long p = j[i] >> 3, e = S->off[c] + shape->start[l] + p, b = S->off[c] + shape->start[l - 1] + 8 * p;
            if (f->at[e] == f->tick) continue;
            f->at[e] = f->tick;
            j[kept] = p; cl[kept++] = c;
            f->w[e] = sums_8(f->w + b); f->mx[e] = max8(f->mx + b);
        }
        m = kept;
    }
    f->nset = 0;
}

// All entries above the leaves, after the leaves were set directly; the padding's stay 0 and -inf.
static void forest_levels(SS *S) {
    for (int c = 0; c < S->q * (S->q - 1); c++) {
        const long *lv = S->shape[c]->start, o = S->off[c];
        long m = ss_size(S, c);
        for (int l = 1; l <= S->shape[c]->levels; l++) {
            m = (m + 7) >> 3;   // the entries of level l over a leaf
            for (long p = 0; p < m; p++) {
                const long b = o + lv[l - 1] + 8 * p;
                S->L.w[o + lv[l] + p] = sums_8(S->L.w + b); S->L.mx[o + lv[l] + p] = max8(S->L.mx + b);
            }
        }
    }
}
static inline double ss_xleaf(const SS *S, int w, int b) {   // x of the single move of w to b
    return S->x[w] == b ? -__builtin_inf() : (S->Fcur[w] - S->F[(long)w * S->q + b]) - S->tab[(long)w * S->q + b];
}
static inline double ss_dE(const SS *S, int r, int s, double Ars) {   // dE of the exchange of r and s
    const int a = S->x[r], b = S->x[s], q = S->q;
    return (S->F[(long)r * q + b] - S->Fcur[r]) + (S->F[(long)s * q + a] - S->Fcur[s]) + Ars * S->kappa[a * q + b];
}
static inline double ss_xpair(const SS *S, int r, int s, double Ars) {   // x of the coupled pair r, s
    return S->x[r] == S->x[s] ? -__builtin_inf()
                              : -ss_dE(S, r, s, Ars) - S->tab[(long)r * S->q + S->x[s]] - S->tab[(long)s * S->q + S->x[r]];
}
static inline double ss_Ars(const SS *S, int r, int s) {   // A_rs, by bisection in row r
    int64_t lo = S->ptr[r], hi = S->ptr[r + 1];
    while (lo < hi) {
        const int64_t m = (lo + hi) >> 1;
        if (S->idx[m] < s) lo = m + 1; else hi = m;
    }
    return lo < S->ptr[r + 1] && S->idx[lo] == s ? S->val[lo] : 0.0;
}
static inline double ss_fterm(const SS *S, int r, int s) {   // the factorized weight of the coupled pair r, s
    return S->x[r] == S->x[s] ? 0.0 : S->L.w[ss_leaf(S, r, S->x[s])] * S->L.w[ss_leaf(S, s, S->x[r])];
}

static inline void ss_touch(SS *S, int w) {
    if (S->mark[w] != S->tick) { S->mark[w] = S->tick; S->list[S->nlist++] = w; }
}
static inline void ss_touch_block(SS *S, int blk) {
    if (S->bmark[blk] != S->tick) { S->bmark[blk] = S->tick; S->blist[S->nblist++] = blk; }
}

// New x for the leaves of variable w, and the blocks of those that changed marked.
static void ss_var(SS *S, int w) {
    const int a = S->x[w];
    for (int b = 0; b < S->q; b++) {
        if (b == a || !S->count[b]) continue;
        const int c = ss_cls(S, a, b);
        const long k = S->off[c] + (S->at[w] - S->start[a]);
        const double x = ss_xleaf(S, w, b);
        if (same_bits(x, S->L.x[k])) continue;   // its weight, the sums above and its block stand
        S->L.x[k] = x;
        forest_set(S, c, k, ss_w(S->beta0, x, S->x0c[c]), x);
        ss_touch_block(S, ss_blk(S, a, b));
    }
}

// New x and factorized weight for the coupled pair of entry e of variable w's row, unless done this step.
static inline void ss_pair(SS *S, int w, int64_t e) {
    const int id = S->pid[e], z = S->idx[e];
    if (S->pmark[id] == S->tick) return;
    S->pmark[id] = S->tick;
    const double x = ss_xpair(S, w, z, S->val[e]);
    if (!same_bits(x, S->C.s.x[id])) {   // else its weight and the sums above stand
        S->C.s.x[id] = x;
        tree_set(&S->C, id, ss_w(S->beta0, x, S->X0), x);
    }
    S->S[S->fblk[id]] -= S->fterm[id]; ss_touch_block(S, S->fblk[id]);
    if (S->x[w] != S->x[z]) {
        S->fblk[id] = ss_blk(S, S->x[w], S->x[z]); S->fterm[id] = ss_fterm(S, w, z);
        S->S[S->fblk[id]] += S->fterm[id]; ss_touch_block(S, S->fblk[id]);
    } else S->fterm[id] = 0.0;
}

// The same for every coupled pair of variable w, after the leaves of every changed variable; moved: w changed value
// this step. A pair at one value both before and after the step has no move and no factorized weight, and keeps them:
// of a variable that did not move only the pairs at different values (its row's cut bits) are read.
static void ss_pairs(SS *S, int w, int moved) {
    if (moved) {
        for (int64_t e = S->ptr[w]; e < S->ptr[w + 1]; e++) ss_pair(S, w, e);
        return;
    }
    const int64_t lo = S->ptr[w];
    for (int64_t c = S->cptr[w]; c < S->cptr[w + 1]; c++)
        for (uint64_t m = S->cut[c]; m; m &= m - 1) ss_pair(S, w, lo + 64 * (c - S->cptr[w]) + __builtin_ctzll(m));
}

// The cut bits of variable w's pairs, from both rows, after w changed value.
static void ss_cut(SS *S, int w) {
    for (int64_t e = S->ptr[w]; e < S->ptr[w + 1]; e++) {
        const int z = S->idx[e];
        const uint64_t on = S->x[z] != S->x[w];
        const int64_t i = e - S->ptr[w], j = S->mirror[e] - S->ptr[z];
        uint64_t *a = S->cut + S->cptr[w] + (i >> 6), *b = S->cut + S->cptr[z] + (j >> 6);
        *a = (*a & ~(1ULL << (i & 63))) | on << (i & 63);
        *b = (*b & ~(1ULL << (j & 63))) | on << (j & 63);
    }
}

// The uncoupled weight of block blk summed directly (see the top), as R e^T: returns R, sets *T, and the terms per
// variable r at a, relative to e^T, in rweight (the enumeration's, for block blk). T is 0 unless that sum is below
// SS_TINY: then every term is taken from the x's, as w_r(b) times the uncoupled weight at b, each in its own frame.
// That pass also tightens the rejection bound: where r's neighbours dominate b, only its other partners count.
// Otherwise a coupled pair can set a bound so high that every acceptance probability rounds to zero.
__attribute__((noinline, cold)) static double ss_uncoupled(SS *S, int blk, double *T, double *bound) {
    const int a = S->ba[blk], b = S->bb[blk], ab = ss_cls(S, a, b), ba = ss_cls(S, b, a);
    const double Zba = ss_Z(S, ba), beta = S->beta0;
    double tot = 0.0;
    for (int pass = 0; pass < 2; pass++) {
        double top = -__builtin_inf(), mx = -__builtin_inf();
        tot = 0.0;
        for (int t = 0; t < S->count[a]; t++) {
            const int r = S->pos[S->start[a] + t];
            double coupled = 0.0, rest, m = ss_M(S, ba);
            for (int64_t e = S->ptr[r]; e < S->ptr[r + 1]; e++)
                if (S->x[S->idx[e]] == b) coupled += S->L.w[ss_leaf(S, S->idx[e], a)];
            if (coupled <= (1.0 - 0x1p-20) * Zba) rest = pass ? log(Zba - coupled) : Zba - coupled;
            else {   // all but 2^-20 of b's weight is r's neighbours': the others' own sum
                S->ntick++;
                for (int64_t e = S->ptr[r]; e < S->ptr[r + 1]; e++) S->nmark[S->idx[e]] = S->ntick;
                m = pass ? -__builtin_inf() : S->x0c[ba];
                if (pass)
                    for (int u = 0; u < S->count[b]; u++) {
                        const int s = S->pos[S->start[b] + u];
                        if (S->nmark[s] != S->ntick && S->L.x[ss_leaf(S, s, a)] > m) m = S->L.x[ss_leaf(S, s, a)];
                    }
                rest = 0.0;
                if (m > -__builtin_inf())
                    for (int u = 0; u < S->count[b]; u++) {
                        const int s = S->pos[S->start[b] + u];
                        if (S->nmark[s] != S->ntick) rest += pass ? ss_w(beta, S->L.x[ss_leaf(S, s, a)], m) : S->L.w[ss_leaf(S, s, a)];
                    }
                if (pass) rest = m > -__builtin_inf() ? beta * (m - S->x0c[ba]) + log(rest) : -__builtin_inf();
            }
            if (!pass) { tot += S->rweight[t] = S->L.w[ss_leaf(S, r, b)] * rest; continue; }
            const double x = S->L.x[ss_leaf(S, r, b)];   // log of w_r(b) and of the term
            if (x + m > mx) mx = x + m;
            S->rweight[t] = x > -__builtin_inf() && rest > -__builtin_inf() ? beta * (x - S->x0c[ab]) + rest : -__builtin_inf();
            if (S->rweight[t] > top) top = S->rweight[t];
        }
        if (!pass) {
            *T = 0.0;
            if (tot >= SS_TINY) break;
            continue;
        }
        *bound = mx;
        *T = top > -__builtin_inf() ? top : 0.0;
        for (int t = 0; t < S->count[a]; t++) tot += S->rweight[t] = top > -__builtin_inf() ? exp(S->rweight[t] - top) : 0.0;
    }
    S->rtotal = tot; S->rblk = blk;
    return tot;
}

// The uncoupled weight of block blk (its log offset in loff) from Z Z and S, or summed directly where that is
// cancelled and could count (see the top), against the total weight in the frame of X0 (W; NULL: the trees' now).
static double ss_rest(SS *S, int blk, double ZZ, const double *W, double *bound) {
    const double rest = ZZ - S->S[blk];
    S->loff[blk] = 0.0;
    if (__builtin_expect(rest > 0x1p-40 * ZZ, 1)) return rest;
    const int ab = ss_cls(S, S->ba[blk], S->bb[blk]), ba = ss_cls(S, S->bb[blk], S->ba[blk]);
    const double w = W ? *W : tree_total(&S->K) + tree_total(&S->C);
    if (!(ZZ > 0.0) || !(log(ZZ) + S->beta0 * (S->x0c[ab] + S->x0c[ba] - S->X0) + 10 * M_LN2 > log(w))) return 0.0;
    return ss_uncoupled(S, blk, S->loff + blk, bound);
}

// The weight of block blk in the frame of X0: its uncoupled weight times its factor (and e^loff); 0 without one.
static inline double ss_kw(const SS *S, int blk) {
    if (!(S->rest[blk] > 0.0)) return 0.0;
    if (S->loff[blk] == 0.0) return S->rest[blk] * S->fac[blk];
    const int ab = ss_cls(S, S->ba[blk], S->bb[blk]), ba = ss_cls(S, S->bb[blk], S->ba[blk]);
    return S->rest[blk] * exp(S->beta0 * (S->x0c[ab] + S->x0c[ba] - S->X0) + S->loff[blk]);
}

// Class c takes its largest x as its reference: its leaves at it.
__attribute__((noinline, cold)) static void ss_class(SS *S, int c) {
    const double m = ss_M(S, c);
    S->x0c[c] = m;
    for (long k = S->off[c]; k < S->off[c] + ss_size(S, c); k++)
        forest_set(S, c, k, ss_w(S->beta0, S->L.x[k], m), S->L.x[k]);
    forest_flush(S);
}

// After a class of block blk took a new reference: the block's factor, and its coupled pairs' terms and S anew.
__attribute__((noinline, cold)) static void ss_block_terms(SS *S, int blk) {
    const int a = S->ba[blk], b = S->bb[blk], ab = ss_cls(S, a, b), ba = ss_cls(S, b, a);
    double sum = 0.0;
    for (int t = 0; t < S->count[a]; t++) {
        const int r = S->pos[S->start[a] + t];
        for (int64_t e = S->ptr[r]; e < S->ptr[r + 1]; e++)
            if (S->x[S->idx[e]] == b) { const int id = S->pid[e]; sum += S->fterm[id] = ss_fterm(S, r, S->idx[e]); }
    }
    S->S[blk] = sum;
    S->fac[blk] = exp(S->beta0 * (S->x0c[ab] + S->x0c[ba] - S->X0));
}

// Whether class c's sum left the range (with a move in it).
static inline int ss_out(const SS *S, int c) {
    const double Z = ss_Z(S, c);
    return !(Z <= SS_HI) || (Z < SS_LO && ss_M(S, c) > -__builtin_inf());
}

// Block blk's weight after a step: Z Z - S times its factor where the classes' sums are in range and the difference
// is not cancelled; else (ss_block_out) a class out of range takes a new reference, and the weight is ss_rest's.
__attribute__((noinline)) static void ss_block_out(SS *S, int blk) {
    const int ab = ss_cls(S, S->ba[blk], S->bb[blk]), ba = ss_cls(S, S->bb[blk], S->ba[blk]);
    if (S->count[S->ba[blk]] && S->count[S->bb[blk]] && (ss_out(S, ab) | ss_out(S, ba))) {
        if (ss_out(S, ab)) ss_class(S, ab);
        if (ss_out(S, ba)) ss_class(S, ba);
        ss_block_terms(S, blk);
    }
    double bound = ss_M(S, ab) + ss_M(S, ba);
    S->rest[blk] = ss_rest(S, blk, ss_Z(S, ab) * ss_Z(S, ba), NULL, &bound);
    tree_set(&S->K, blk, ss_kw(S, blk), bound);
}
static inline void ss_block(SS *S, int blk) {
    const int ab = ss_cls(S, S->ba[blk], S->bb[blk]), ba = ss_cls(S, S->bb[blk], S->ba[blk]);
    const double Za = ss_Z(S, ab), Zb = ss_Z(S, ba), ZZ = Za * Zb, rest = ZZ - S->S[blk];
    if (__builtin_expect(!(rest > 0x1p-40 * ZZ && Za >= SS_LO && Za <= SS_HI && Zb >= SS_LO && Zb <= SS_HI), 0)) {
        ss_block_out(S, blk);
        return;
    }
    S->rest[blk] = rest; S->loff[blk] = 0.0;
    tree_set(&S->K, blk, rest * S->fac[blk], ss_M(S, ab) + ss_M(S, ba));
}

// A new X0, the largest of the pairs' x's and the blocks' x0(a -> b) + x0(b -> a) + log2(rest) ln 2 / beta0 (the
// block's mass at about 1): the blocks' factors and the pairs' weights anew.
__attribute__((noinline, cold)) static void ss_refer(SS *S) {
    double X0 = tree_max(&S->C);
    for (int blk = 0; blk < S->K.s.n; blk++) {
        if (!S->count[S->ba[blk]] || !S->count[S->bb[blk]] || !(S->rest[blk] > 0.0)) continue;
        const double d = (ilogb(S->rest[blk]) * M_LN2 + S->loff[blk]) / S->beta0;
        const double m = S->x0c[ss_cls(S, S->ba[blk], S->bb[blk])] + S->x0c[ss_cls(S, S->bb[blk], S->ba[blk])]
                       + (fabs(d) < 0x1p1000 ? d : 0.0);
        if (m > X0) X0 = m;
    }
    S->X0 = X0;
    for (int blk = 0; blk < S->K.s.n; blk++) {
        const int ab = ss_cls(S, S->ba[blk], S->bb[blk]), ba = ss_cls(S, S->bb[blk], S->ba[blk]);
        S->fac[blk] = S->count[S->ba[blk]] && S->count[S->bb[blk]] ? exp(S->beta0 * (S->x0c[ab] + S->x0c[ba] - X0)) : 0.0;
        S->K.s.w[0][blk] = ss_kw(S, blk);
    }
    tree_levels(&S->K);
    for (int id = 0; id < S->np; id++) S->C.s.w[0][id] = ss_w(S->beta0, S->C.s.x[id], X0);
    tree_levels(&S->C);
}

static inline int ss_late(void) { return ss_cpu_end > 0 && cpu_now() >= ss_cpu_end; }

// All weights at beta, from the x's. On expiry the walk ends before using the partial trees.
static int ss_rebuild(SS *S, double beta) {
    const int q = S->q;
    S->beta0 = beta; S->rejected = 0; S->rblk = -1; S->rebuilds++;
    for (int c = 0; c < q * (q - 1); c++) {
        if (!(c & 8191) && ss_late()) return 0;
        double m = -__builtin_inf();
        for (long k = S->off[c]; k < S->off[c] + ss_size(S, c); k++) if (S->L.x[k] > m) m = S->L.x[k];
        S->x0c[c] = m > -__builtin_inf() ? m : 0.0;
    }
    double X0 = -__builtin_inf();
    for (int blk = 0; blk < S->K.s.n; blk++) {
        if (!S->count[S->ba[blk]] || !S->count[S->bb[blk]]) continue;   // a value no variable holds: no exchange
        const double m = S->x0c[ss_cls(S, S->ba[blk], S->bb[blk])] + S->x0c[ss_cls(S, S->bb[blk], S->ba[blk])];
        if (m > X0) X0 = m;
    }
    for (int id = 0; id < S->np; id++) if (S->C.s.x[id] > X0) X0 = S->C.s.x[id];
    S->X0 = X0;
    for (int c = 0; c < q * (q - 1); c++) {
        if (!(c & 8191) && ss_late()) return 0;
        for (long k = S->off[c]; k < S->off[c] + ss_size(S, c); k++) {
            S->L.w[k] = ss_w(beta, S->L.x[k], S->x0c[c]); S->L.mx[k] = S->L.x[k];
        }
    }
    forest_levels(S);
    for (int id = 0; id < S->np; id++) {
        S->C.s.w[0][id] = ss_w(beta, S->C.s.x[id], X0); S->C.mx[0][id] = S->C.s.x[id];
    }
    tree_levels(&S->C);
    for (int blk = 0; blk < S->K.s.n; blk++) S->S[blk] = 0.0;
    for (int id = 0; id < S->np; id++) {
        if (!(id & 8191) && ss_late()) return 0;
        const int r = S->pr[id], s = S->ps[id];
        S->fterm[id] = ss_fterm(S, r, s);
        S->fblk[id] = S->x[r] != S->x[s] ? ss_blk(S, S->x[r], S->x[s]) : 0;
        S->S[S->fblk[id]] += S->fterm[id];
    }
    for (int blk = 0; blk < S->K.s.n; blk++) {
        if (!(blk & 8191) && ss_late()) return 0;
        const int ab = ss_cls(S, S->ba[blk], S->bb[blk]), ba = ss_cls(S, S->bb[blk], S->ba[blk]);
        S->fac[blk] = S->count[S->ba[blk]] && S->count[S->bb[blk]] ? exp(beta * (S->x0c[ab] + S->x0c[ba] - X0)) : 0.0;
        const double inf = __builtin_inf();
        S->K.mx[0][blk] = ss_M(S, ab) + ss_M(S, ba);
        S->rest[blk] = S->fac[blk] > 0.0 ? ss_rest(S, blk, ss_Z(S, ab) * ss_Z(S, ba), &inf, S->K.mx[0] + blk) : 0.0;
        S->loff[blk] = 0.0;
        S->K.s.w[0][blk] = ss_kw(S, blk);
    }
    tree_levels(&S->K);
    const double W = tree_total(&S->K) + tree_total(&S->C);
    int again = 0;
    for (int blk = 0; blk < S->K.s.n; blk++)
        if (S->rest[blk] == 0.0 && S->count[S->ba[blk]] && S->count[S->bb[blk]]) {
            const int ab = ss_cls(S, S->ba[blk], S->bb[blk]), ba = ss_cls(S, S->bb[blk], S->ba[blk]);
            double *bound = S->K.mx[0] + blk, old = *bound;
            S->rest[blk] = ss_rest(S, blk, ss_Z(S, ab) * ss_Z(S, ba), &W, bound);
            S->K.s.w[0][blk] = ss_kw(S, blk);
            again |= S->rest[blk] > 0.0 || *bound != old;
        }
    if (again) tree_levels(&S->K);
    S->rblk = -1;
    return 1;
}

// An uncoupled pair of block blk, drawn by the weights of its two variables; returns 0 when the block has none.
__attribute__((noinline)) static int ss_block_pair(SS *S, int blk, uint64_t *rng, int *r_out, int *s_out, double *xp) {
    const int a = S->ba[blk], b = S->bb[blk], ab = ss_cls(S, a, b), ba = ss_cls(S, b, a);
    const double Zab = ss_Z(S, ab), Zba = ss_Z(S, ba);
    for (int tries = 0; tries < 16; tries++) {
        const long kr = ss_walk(S, ab, sums_uniform(rng) * Zab);
        const long ks = ss_walk(S, ba, sums_uniform(rng) * Zba);
        const int r = S->pos[S->start[a] + (int)(kr - S->off[ab])];
        const int s = S->pos[S->start[b] + (int)(ks - S->off[ba])];
        if (ss_Ars(S, r, s) != 0.0) continue;
        *r_out = r; *s_out = s; *xp = S->L.x[kr] + S->L.x[ks];
        return 1;
    }
    // enumeration: r by w_r(b) times the weight of the variables at b it is not coupled to, then s among those
    if (S->rblk != blk) {   // r's terms as w_r(b) (Z(b -> a) - r's coupled), or by ss_uncoupled where that cancels
        double tot = 0.0; int t = 0;
        for (; t < S->count[a]; t++) {
            const int r = S->pos[S->start[a] + t];
            double coupled = 0.0;
            for (int64_t e = S->ptr[r]; e < S->ptr[r + 1]; e++)
                if (S->x[S->idx[e]] == b) coupled += S->L.w[ss_leaf(S, S->idx[e], a)];
            if (__builtin_expect(coupled > (1.0 - 0x1p-20) * Zba, 0)) break;
            tot += S->rweight[t] = S->L.w[ss_leaf(S, r, b)] * (Zba - coupled);
        }
        if (t < S->count[a] || !(tot >= SS_TINY)) { double T, bound; ss_uncoupled(S, blk, &T, &bound); }
        else { S->rtotal = tot; S->rblk = blk; }
    }
    double tot = S->rtotal;
    if (!(tot > 0.0)) return 0;
    double u = sums_uniform(rng) * tot;
    int tr = S->count[a] - 1;
    for (int t = 0; t < S->count[a]; t++) { if (u < S->rweight[t]) { tr = t; break; } u -= S->rweight[t]; }
    const int r = S->pos[S->start[a] + tr];
    S->ntick++;
    for (int64_t e = S->ptr[r]; e < S->ptr[r + 1]; e++) S->nmark[S->idx[e]] = S->ntick;
    tot = 0.0;
    for (int t = 0; t < S->count[b]; t++) {
        const int s = S->pos[S->start[b] + t];
        tot += S->scratch[t] = S->nmark[s] == S->ntick ? 0.0 : S->L.w[ss_leaf(S, s, a)];
    }
    if (!(tot >= SS_TINY)) {   // their weights below the class's range: again from their x's, against their largest
        double m = -__builtin_inf();
        for (int t = 0; t < S->count[b]; t++) {
            const int s = S->pos[S->start[b] + t];
            if (S->nmark[s] != S->ntick && S->L.x[ss_leaf(S, s, a)] > m) m = S->L.x[ss_leaf(S, s, a)];
        }
        tot = 0.0;
        for (int t = 0; t < S->count[b]; t++) {
            const int s = S->pos[S->start[b] + t];
            tot += S->scratch[t] = S->nmark[s] == S->ntick || m == -__builtin_inf() ? 0.0 : ss_w(S->beta0, S->L.x[ss_leaf(S, s, a)], m);
        }
    }
    if (!(tot > 0.0)) return 0;
    u = sums_uniform(rng) * tot;
    int ts = S->count[b] - 1;
    for (int t = 0; t < S->count[b]; t++) { if (u < S->scratch[t]) { ts = t; break; } u -= S->scratch[t]; }
    const int s = S->pos[S->start[b] + ts];
    *r_out = r; *s_out = s; *xp = S->L.x[ss_leaf(S, r, b)] + S->L.x[ss_leaf(S, s, a)];
    return 1;
}

// Does any exchange have a nonzero acceptance probability? The block maximum can pair two
// coupled variables whose joint gain belongs to C instead. Prune whole blocks and rows by their
// maxima before testing the remaining partners. This check consumes no random numbers.
static int ss_possible(const SS *S, double db, double X) {
    if (exp(db * (tree_max(&S->C) - X)) > 0) return 1;
    unsigned work = 0;
    for (int k = 0; k < S->K.s.n; k++) {
        if (!(k & 8191) && ss_late()) return -1;
        int a = S->ba[k], b = S->bb[k];
        if (!S->count[a] || !S->count[b]) continue;
        int ab = ss_cls(S, a, b), ba = ss_cls(S, b, a);
        double top = ss_M(S, ba);
        if (exp(db * (ss_M(S, ab) + top - X)) == 0) continue;
        for (int i = 0; i < S->count[a]; i++) {
            double x = S->L.x[S->off[ab] + i];
            if (exp(db * (x + top - X)) == 0) continue;
            int r = S->pos[S->start[a] + i];
            for (int j = 0; j < S->count[b]; j++) {
                if (!(++work & 4095) && ss_late()) return -1;
                if (exp(db * (x + S->L.x[S->off[ba] + j] - X)) > 0 &&
                    ss_Ars(S, r, S->pos[S->start[b] + j]) == 0) return 1;
            }
        }
    }
    return 0;
}

// A pair drawn with probability proportional to exp(beta x), or zero on deadline expiry.
static int ss_draw(SS *S, double beta, uint64_t *rng, int *r_out, int *s_out) {
    S->rblk = -1;   // the state changed since the last draw
    int checked = 0;
    for (long tries = 0; ; tries++) {
        if ((tries & 255) == 255 && ss_late()) return 0;
        double WK = tree_total(&S->K), WC = tree_total(&S->C), W = WK + WC;
        if (S->rejected * S->levels >= S->leaves) {
            if (!ss_rebuild(S, beta)) return 0;
            WK = tree_total(&S->K); WC = tree_total(&S->C); W = WK + WC;
        }
        if (!(W >= SS_LO && W <= SS_HI)) {   // the total out of range: a new X0
            ss_refer(S);
            WK = tree_total(&S->K); WC = tree_total(&S->C); W = WK + WC;
            if (!(W > 0.0 && W < __builtin_inf())) __builtin_trap();   // no exchange has a weight: a broken state
        }
        const double u = sums_uniform(rng) * W;
        int r, s; double xp;
        if (u < WK) {
            const int blk = (int)tree_walk(&S->K, S->K.s.top + 1, 0, u);
            if (!ss_block_pair(S, blk, rng, &r, &s, &xp)) { S->rejected++; continue; }
        } else {
            const int id = (int)tree_walk(&S->C, S->C.s.top + 1, 0, u - WK);
            r = S->pr[id]; s = S->ps[id]; xp = S->C.s.x[id];
        }
        const double X = tree_max(&S->K) > tree_max(&S->C) ? tree_max(&S->K) : tree_max(&S->C);
        double accept = beta == S->beta0 ? 1.0 : exp((beta - S->beta0) * (xp - X));
        if (beta == S->beta0 || sums_uniform(rng) < accept) {
            *r_out = r; *s_out = s;
            return 1;
        }
        S->rejected++;
        if (tries >= 63 && !checked && accept == 0) {
            checked = ss_possible(S, beta - S->beta0, X);
            if (checked < 0 || (!checked && !ss_rebuild(S, beta))) return 0;
        }
    }
}

static void sparse_swap_loop(SS *S, Tabu *tb, long *out, int *moved, long nsteps, double beta_start, double beta_max,
                             double *E_io, double *best_io, int *best_pos, double *late_io, int *late_pos,
                             double *marks, uint64_t seed, double lambda) {
    const int n = S->n, q = S->q;
    double E = *E_io, best = *best_io, beta = beta_start, dbeta = (beta_max - beta_start) / (double)(nsteps - 1);
    uint64_t rng = seed | 1;
    int at_best = 0;     // the current state is the best one of this half and best_pos does not hold it yet
    long nmoved = 0;     // positions moved since best_pos was written; more than n: copy the state
#define KEEP_BEST { \
        if (nmoved > n) __builtin_memcpy(best_pos, S->pos, sizeof(int) * n); \
        else for (long i = 0; i < nmoved; i++) best_pos[moved[i]] = S->pos[moved[i]]; \
        nmoved = 0; at_best = 0; }
    long step = 0;
    for (; step < nsteps; step++) {
        if ((q >= 128 || !(step & 15)) && ss_late()) break;
        beta += dbeta;
        int r, s;
        if (!ss_draw(S, beta, &rng, &r, &s)) break;
        if (step == 3 * nsteps / 4) marks[1] = best;   // the half's lowest at three quarters
        if (step == nsteps / 2) {   // the second half starts: its lowest state so far is the current one
            marks[0] = E;   // the energy at the half
            if (at_best) KEEP_BEST
            *best_io = best; best = E; best_pos = late_pos;
            __builtin_memcpy(best_pos, S->pos, sizeof(int) * n); nmoved = 0;
        }
        const int a = S->x[r], b = S->x[s], t = S->at[r], u = S->at[s];
        const double dE = ss_dE(S, r, s, ss_Ars(S, r, s));
        if (at_best && dE >= 0.0) KEEP_BEST   // leaving it
        E += dE;
        S->pos[t] = s; S->pos[u] = r; S->at[r] = u; S->at[s] = t; S->x[r] = b; S->x[s] = a;
        ss_cut(S, r); ss_cut(S, s);
        if (nmoved < n) { moved[nmoved] = t; moved[nmoved + 1] = u; }
        nmoved += 2;
        // F of the neighbours: F_w(k) += A_wr (B(k, b) - B(k, a)) + A_ws (B(k, a) - B(k, b))
        S->tick++; S->nlist = 0; S->nblist = 0;
        ss_touch(S, r); ss_touch(S, s);
        const double *Ba = S->B + (long)a * q, *Bb = S->B + (long)b * q;
        for (int64_t e = S->ptr[r]; e < S->ptr[r + 1]; e++) {
            const int w = S->idx[e]; double *Fw = S->F + (long)w * q;
            for (int k = 0; k < q; k++) Fw[k] += S->val[e] * (Bb[k] - Ba[k]);
            ss_touch(S, w);
        }
        for (int64_t e = S->ptr[s]; e < S->ptr[s + 1]; e++) {
            const int w = S->idx[e]; double *Fw = S->F + (long)w * q;
            for (int k = 0; k < q; k++) Fw[k] += S->val[e] * (Ba[k] - Bb[k]);
            ss_touch(S, w);
        }
        const int cnt = tabu_expire(tb, step, out);
        for (int i = 0; i < cnt; i++) { S->tab[out[i]] = 0.0; ss_touch(S, (int)(out[i] / q)); }
        if (tabu_push(tb, r, a, step)) S->tab[(long)r * q + a] = lambda / beta;   // r left a, s left b
        if (tabu_push(tb, s, b, step)) S->tab[(long)s * q + b] = lambda / beta;
        for (int i = 0; i < S->nlist; i++) S->Fcur[S->list[i]] = S->F[(long)S->list[i] * q + S->x[S->list[i]]];
        for (int i = 0; i < S->nlist; i++) ss_var(S, S->list[i]);
        forest_flush(S);
        for (int i = 0; i < S->nlist; i++) ss_pairs(S, S->list[i], S->list[i] == r || S->list[i] == s);
        tree_flush(&S->C);
        for (int i = 0; i < S->nblist; i++) ss_block(S, S->blist[i]);
        tree_flush(&S->K);
        if (E < best) { best = E; at_best = 1; }
    }
    if (at_best) KEEP_BEST
#undef KEEP_BEST
    if (step <= nsteps / 2) { *best_io = best; __builtin_memcpy(late_pos, best_pos, sizeof(int) * n); }   // stopped in the first half: its lowest stands for both
    *E_io = E; *late_io = best;
}

// The entry of the same pair in the other's row, for each entry of A (ptr, idx: n rows, columns ascending, symmetric
// in its pattern), into mirror: the problem's, made once for its calls of pfa_anneal_sparse_swap.
void pfa_sparse_swap_mirror(const int64_t *ptr, const int *idx, int n, int64_t *mirror) {
    int64_t *next = malloc(sizeof(int64_t) * (n + 1));   // the rows' columns ascend, so the entries (z, w) of row z
    for (int w = 0; w < n; w++) next[w] = ptr[w];       // come in the order of w
    for (int w = 0; w < n; w++)
        for (int64_t e = ptr[w]; e < ptr[w + 1]; e++) {
            const int z = idx[e];
            if (next[z] >= ptr[z + 1] || idx[next[z]] != w) __builtin_trap();   // A not symmetric in its pattern
            mirror[e] = next[z]++;
        }
    free(next);
}

// The state of an exchange walk, from w (reset): ptr, idx, val: A by rows; mirror: pfa_sparse_swap_mirror's; pid: the
// pair of each entry; pr, ps: the np coupled pairs, r < s; B: q x q; val_pos: the value of each position; pos: the
// variable at each position (updated by the walk); F: n x q (updated by the walk). The weights are built at beta.
static int ss_open(SS *Sp, const int64_t *ptr, const int *idx, const double *val, const int64_t *mirror,
                    const int *pid, int np, const int *pr, const int *ps, const double *B, int n, int q,
                    const int *val_pos, int *pos, double *F, double beta, Ws *w) {
    if (ss_late()) return 0;
    SS S = {0};
    S.n = n; S.q = q; S.ptr = ptr; S.idx = idx; S.val = val; S.pid = pid; S.pr = pr; S.ps = ps; S.np = np; S.B = B;
    S.pos = pos; S.F = F; S.mirror = mirror;
    S.start = ws_take(w, sizeof(int) * (q + 1), 1); S.count = ws_take(w, sizeof(int) * q, 1);
    S.at = ws_take(w, sizeof(int) * n, 0); S.x = ws_take(w, sizeof(int) * n, 0);
    S.Fcur = ws_take(w, sizeof(double) * n, 0); S.tab = ws_take(w, sizeof(double) * (long)n * q, 1);
    S.kappa = ws_take(w, sizeof(double) * (long)q * q, 0);
    S.mark = ws_take(w, sizeof(int) * n, 1); S.list = ws_take(w, sizeof(int) * n, 0);
    S.nmark = ws_take(w, sizeof(int) * n, 1); S.scratch = ws_take(w, sizeof(double) * n, 0); S.rweight = ws_take(w, sizeof(double) * n, 0);
    for (int t = 0; t < n; t++) { S.count[val_pos[t]]++; S.at[pos[t]] = t; S.x[pos[t]] = val_pos[t]; }
    S.cptr = ws_take(w, sizeof(int64_t) * (n + 1), 0);
    S.cptr[0] = 0;
    for (int v = 0; v < n; v++) S.cptr[v + 1] = S.cptr[v] + (ptr[v + 1] - ptr[v] + 63) / 64;
    S.cut = ws_take(w, sizeof(uint64_t) * (S.cptr[n] + 1), 1);
    for (int v = 0; v < n; v++)
        for (int64_t e = ptr[v]; e < ptr[v + 1]; e++)
            if (S.x[idx[e]] != S.x[v]) S.cut[S.cptr[v] + (e - ptr[v]) / 64] |= 1ULL << ((e - ptr[v]) & 63);
    for (int t = n - 1; t >= 0; t--) S.start[val_pos[t]] = t;
    const int nc = q * (q - 1);
    SSShape *shapes = ws_take(w, sizeof(*shapes) * q, 0);
    for (int a = 0; a < q; a++) {
        SSShape *s = shapes + a;
        s->size = S.count[a];
        s->levels = 0; s->start[0] = 0;
        for (long m = s->size; m > 1; m = (m + 7) >> 3) {
            int l = s->levels++;
            s->start[l + 1] = s->start[l] + ((m + 7) & ~7L);
        }
        if (s->levels > S.lP) S.lP = s->levels;
    }
    S.shape = ws_take(w, sizeof(*S.shape) * nc, 0);
    S.off = ws_take(w, sizeof(long) * nc, 0);
    S.top = ws_take(w, sizeof(long) * nc, 0);
    long nL = 0, nleaf = 1;
    for (int c = 0; c < nc; c++) {
        if (!(c & 8191) && ss_late()) return 0;
        int b = c / (q - 1);
        const SSShape *s = S.shape[c] = shapes + (S.count[b] ? ss_src(&S, c) : b);
        if (s->size) {
            S.off[c] = nL; S.top[c] = nL + s->start[s->levels];
            nL = S.top[c] + 1; nleaf += s->size;
        }
    }
    for (int c = 0; c < nc; c++)
        if (!ss_size(&S, c)) S.off[c] = S.top[c] = nL;
    nL++;
    S.L.w = ws_take(w, sizeof(double) * nL, 1); S.L.mx = ws_take(w, sizeof(double) * nL, 0);
    S.L.x = ws_take(w, sizeof(double) * nL, 0); S.L.at = ws_take(w, sizeof(int) * nL, 1);
    S.L.set = ws_take(w, sizeof(long) * nleaf, 0); S.L.setc = ws_take(w, sizeof(int) * nleaf, 0);
    S.L.tick = 0; S.L.nset = 0;
    for (long k = 0; k < nL; k++) { S.L.mx[k] = -__builtin_inf(); S.L.x[k] = -__builtin_inf(); }
    for (int a = 0; a < q; a++)
        for (int b = 0; b < q; b++)
            S.kappa[(long)a * q + b] = 2.0 * B[(long)a * q + b] - B[(long)a * q + a] - B[(long)b * q + b];
    for (int w = 0; w < n; w++) S.Fcur[w] = F[(long)w * q + S.x[w]];
    const int nb = q * (q - 1) / 2;
    S.ba = ws_take(w, sizeof(int) * nb, 0); S.bb = ws_take(w, sizeof(int) * nb, 0); S.fac = ws_take(w, sizeof(double) * nb, 0);
    S.S = ws_take(w, sizeof(double) * nb, 0); S.rest = ws_take(w, sizeof(double) * nb, 0);
    S.loff = ws_take(w, sizeof(double) * nb, 1);
    S.bmark = ws_take(w, sizeof(int) * nb, 1); S.blist = ws_take(w, sizeof(int) * (nb + 1), 0);
    for (int a = 0; a < q; a++)
        for (int b = a + 1; b < q; b++) { S.ba[ss_blk(&S, a, b)] = a; S.bb[ss_blk(&S, a, b)] = b; }
    S.x0c = ws_take(w, sizeof(double) * q * (q - 1), 0);
    S.fterm = ws_take(w, sizeof(double) * (np + 1), 0); S.fblk = ws_take(w, sizeof(int) * (np + 1), 0);
    S.pmark = ws_take(w, sizeof(int) * (np + 1), 1);
    tree_new(&S.K, nb, w); tree_new(&S.C, np > 0 ? np : 1, w);
    S.leaves = ((long)nc << 3 * S.lP) + nb + np;
    S.levels = 2;
    for (long cnt = (((long)nc << 3 * S.lP) + 7) & ~7L; cnt > 8; cnt = ((cnt >> 3) + 7) & ~7L) S.levels++;
    for (int w = 0; w < n; w++) {
        if (!(w & 63) && ss_late()) return 0;
        for (int b = 0; b < q; b++) if (b != S.x[w] && S.count[b]) S.L.x[ss_leaf(&S, w, b)] = ss_xleaf(&S, w, b);
    }
    for (int id = 0; id < np; id++) S.C.s.x[id] = ss_xpair(&S, pr[id], ps[id], ss_Ars(&S, pr[id], ps[id]));
    if (np == 0) { S.C.s.x[0] = -__builtin_inf(); S.C.s.n = 0; }
    *Sp = S;
    return ss_rebuild(Sp, beta);
}

// ptr .. F: as ss_open; ws: the problem's workspace (pfa_ws_new) or NULL; seed: for the draws. No noise buffer;
// everything else as pfa_anneal_swap.
void pfa_anneal_sparse_swap(const int64_t *ptr, const int *idx, const double *val, const int64_t *mirror, const int *pid,
                            int np, const int *pr, const int *ps, const double *B, int n, int q, const int *val_pos,
                            int *pos, double *F, long nsteps, double beta_start, double beta_max, double *E_io,
                            double *best_io, int *best_pos, double *late_io, int *late_pos, double *marks, uint64_t seed,
                            double lambda, const int64_t *tenure, void *ws) {
    Ws *w = ws ? ws : pfa_ws_new();
    ws_reset(w);
    SS S;
    if (!ss_open(&S, ptr, idx, val, mirror, pid, np, pr, ps, B, n, q, val_pos, pos, F, beta_start, w)) {
        *late_io = *best_io;
        memcpy(late_pos, best_pos, sizeof(int) * n);
        if (!ws) pfa_ws_free(w);
        return;
    }
    Tabu tb;
    tabu_new(&tb, n, q, tenure, w);
    long *out = ws_take(w, sizeof(long) * (q + 1), 0); int *moved = ws_take(w, sizeof(int) * (n + 2), 0);
    sparse_swap_loop(&S, &tb, out, moved, nsteps, beta_start, beta_max, E_io, best_io, best_pos, late_io, late_pos,
                     marks, seed, lambda);
    if (!ws) pfa_ws_free(w);
}

// One-sided crossing minimisation as a linear ordering problem over the free vertices: x before v costs c(x, v), the
// pairs of their edges that cross (a neighbour of x above one of v). c is never stored: it is read from the two sorted
// neighbour lists (a merge, or binary searches when one list is much longer), and in O(1) when their ranges do not
// overlap. A pair with c(x, v) = 0 < c(v, x) keeps x before v in some optimal order, so the insertion move scans from
// an item's position only until such a pair stops it. Vertices may carry a weight (twins merged): a pair costs the
// product of the weights times c; small instances hold every pair's c in a table. perm.c's kernel (acceptance, fold,
// take) on top; the kick shuffles a block of consecutive items (or moves d items each at most R positions), then a
// descent from a queue of the items whose neighbourhood in the order changed or that a move passed over; a result is
// kept when not above the current (CIMAT's acceptance, an import). Each pair read is checked against the walk's end
// (perm_fits) before it is made; a refused step returns at once and the move or kick is dropped. pfa_ocm_*().
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is an Ocm *
    int nfix, R, block, ties, win;   // win > 0: a move scans at most win positions each way
    int qh, ql;              // the first descent's queue (head, length) while it lasts
    long cut;                // > 0: a scan of the move stops once its change exceeds the best by this much
       // ties: the move draws among its best positions (staying put included) at random
    const int *st, *adj;     // the neighbours of x: adj[st[x] .. st[x + 1]), ascending
    const long *w;           // the vertices' weights
    const int *cx;           // when given, cx[x n + v] = c(x, v) for every pair (small n)
    long *fen;               // a Fenwick tree over the fixed side (the cost)
    int *where, *queue, *inq;
} Ocm;

// crossings with x before v (*xv) and v before x (*vx), unweighted; refused at the walk's end, both 0 and nothing read
static inline void ocm_pair(Ocm *O, int x, int v, long *xv, long *vx) {
    *xv = *vx = 0;
    if (O->cx) {
        if (!perm_fits(&O->P, 1)) return;
        long n = O->P.n; *xv = O->cx[x * n + v]; *vx = O->cx[v * n + x]; O->P.work++; return;
    }
    const int *a = O->adj + O->st[x], *b = O->adj + O->st[v];
    int dx = O->st[x + 1] - O->st[x], dv = O->st[v + 1] - O->st[v];
    int far = a[dx - 1] <= b[0] || b[dv - 1] <= a[0], bin = dx > 16 * dv || dv > 16 * dx;
    if (!perm_fits(&O->P, far ? 1 : bin ? (long)(dx > dv ? dv : dx) * 8 + 1 : (long)dx + dv)) return;
    if (a[dx - 1] <= b[0]) { *xv = 0; *vx = (long)dx * dv - (a[dx - 1] == b[0]); O->P.work++; return; }
    if (b[dv - 1] <= a[0]) { *vx = 0; *xv = (long)dx * dv - (b[dv - 1] == a[0]); O->P.work++; return; }
    long s_xv = 0, s_vx = 0;
    if (bin) {   // binary searches in the longer list
        const int *L = dx > dv ? a : b, *S = dx > dv ? b : a;
        int dl = dx > dv ? dx : dv, ds = dx > dv ? dv : dx;
        long below = 0, above = 0;        // over the short list's s: the long list's entries below and above s
        for (int j = 0; j < ds; j++) {
            int lo = 0, hi = dl, s = S[j];
            while (lo < hi) { int m = (lo + hi) >> 1; if (L[m] < s) lo = m + 1; else hi = m; }
            below += lo;
            above += dl - lo - (lo < dl && L[lo] == s);
        }
        O->P.work += (long)ds * 8 + 1;
        if (dx > dv) { s_xv = above; s_vx = below; }   // L = N(x): x's neighbours above v's cross when x is first
        else { s_xv = below; s_vx = above; }
    } else {
        int i = 0;
        for (int j = 0; j < dv; j++) {
            int s = b[j];
            while (i < dx && a[i] < s) i++;
            s_vx += i;
            s_xv += dx - i - (i < dx && a[i] == s);
        }
        O->P.work += dx + dv;
    }
    *xv = s_xv; *vx = s_vx;
}

static int ocm_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Ocm *O = (Ocm *)P;
    long c0 = 0, c = 0, bc = 0, xv, vx;
    int bp = 0;
    for (int j = 0; j < k; j++) {
        int v = seq[j];
        ocm_pair(O, x, v, &xv, &vx);
        if (P->capped) return 0;
        long wv = O->w[x] * O->w[v];
        c0 += wv * xv;
        c += wv * (vx - xv);
        if (c < bc) { bc = c; bp = j + 1; }
    }
    *val = base + c0 + bc;
    return bp;
}

static long ocm_out(Perm *P, const int *seq, int k, int at, long base) {
    Ocm *O = (Ocm *)P;
    int x = seq[at];
    long c = 0, xv, vx;
    for (int j = 0; j < k; j++) {
        if (j == at) continue;
        ocm_pair(O, x, seq[j], &xv, &vx);
        if (P->capped) return base;
        c += O->w[x] * O->w[seq[j]] * (j < at ? vx : xv);
    }
    return base - c;
}

// the best insertion of seq[at], each way until a pair that keeps x on this side
static long ocm_move(Perm *P, const int *seq, int at, int *to) {
    Ocm *O = (Ocm *)P;
    int n = P->n, x = seq[at], bq = at, nt = 1;
    long c = 0, bc = 0, xv, vx;
    int hi = O->win > 0 && at + O->win < n - 1 ? at + O->win : n - 1, lo = O->win > 0 && at - O->win > 0 ? at - O->win : 0;
    for (int q = at + 1; q <= hi; q++) {
        int v = seq[q];
        ocm_pair(O, x, v, &xv, &vx);
        if (P->capped) return 0;
        if (xv == 0 && vx > 0) break;
        c += O->w[x] * O->w[v] * (vx - xv);
        if (O->cut && c > bc + O->cut) break;
        if (c < bc) { bc = c; bq = q; nt = 1; }
        else if (c == bc && O->ties && rng_below(&P->rng, ++nt) == 0) bq = q;
    }
    c = 0;
    for (int q = at - 1; q >= lo; q--) {
        int v = seq[q];
        ocm_pair(O, x, v, &xv, &vx);
        if (P->capped) return 0;
        if (vx == 0 && xv > 0) break;
        c += O->w[x] * O->w[v] * (xv - vx);
        if (O->cut && c > bc + O->cut) break;
        if (c < bc) { bc = c; bq = q; nt = 1; }
        else if (c == bc && O->ties && rng_below(&P->rng, ++nt) == 0) bq = q;
    }
    *to = bq;
    return bc;
}

// weighted crossings of seq[0 .. k): for each edge, the weight of the earlier vertices' edges above its fixed end
static long ocm_cost(Perm *P, const int *seq, int k) {
    Ocm *O = (Ocm *)P;
    long *f = O->fen, tot = 0, c = 0;
    int N = O->nfix;
    memset(f, 0, sizeof(long) * (N + 1));
    for (int i = 0; i < k; i++) {
        int x = seq[i];
        long wx = O->w[x];
        if (!perm_fits(P, 2L * (O->st[x + 1] - O->st[x]) * 17)) return 0;
        for (int e = O->st[x]; e < O->st[x + 1]; e++) {
            long le = 0;
            for (int p = O->adj[e] + 1; p > 0; p -= p & -p) le += f[p];
            c += wx * (tot - le);
        }
        for (int e = O->st[x]; e < O->st[x + 1]; e++) {
            for (int p = O->adj[e] + 1; p <= N; p += p & -p) f[p] += wx;
            tot += wx;
        }
        P->work += 2L * (O->st[x + 1] - O->st[x]) * 17;
    }
    return c;
}

static void ocm_push(Ocm *O, int *head, int *len, int x) {
    if (O->inq[x]) return;
    O->inq[x] = 1;
    O->queue[(*head + *len) % O->P.n] = x;
    (*len)++;
}

// the descent from the queue until it empties, the work reaches until, or a move is refused at the walk's end (its item
// back at the queue's head): an item that moves lower goes back in, with the items it passed over (their pair with it
// turned) and its old and new neighbours in the order
static void ocm_descend(Ocm *O, int *seq, long *c, int *qh, int *ql, long until) {
    int n = O->P.n, *where = O->where, head = *qh, len = *ql;
    while (len && O->P.work < until) {
        int x = O->queue[head];
        head = (head + 1) % n; len--;
        O->inq[x] = 0;
        int at = where[x], to;
        long dl = ocm_move(&O->P, seq, at, &to);
        if (O->P.capped) { head = (head + n - 1) % n; O->queue[head] = x; O->inq[x] = 1; len++; break; }
        if (to == at) continue;
        if (to > at) memmove(seq + at, seq + at + 1, sizeof(int) * (to - at));
        else memmove(seq + to + 1, seq + to, sizeof(int) * (at - to));
        seq[to] = x;
        *c += dl;
        int lo = at < to ? at : to, hi = at < to ? to : at;
        for (int j = lo; j <= hi; j++) where[seq[j]] = j;
        if (dl == 0) continue;   // a move across a plateau: nothing queued
        ocm_push(O, &head, &len, x);
        for (int j = lo; j <= hi; j++) ocm_push(O, &head, &len, seq[j]);
        int nb[4] = {at - 1, at, to - 1, to + 1};
        for (int r = 0; r < 4; r++) if (nb[r] >= 0 && nb[r] < n && seq[nb[r]] != x) ocm_push(O, &head, &len, seq[nb[r]]);
    }
    *qh = head; *ql = len;
}

// cx[x n + v] = c(x, v) for every pair of the n vertices
void pfa_ocm_matrix(int n, const int *st, const int *adj, int *cx) {
    Ocm O = {0};
    O.P.n = n; O.P.end = LONG_MAX; O.st = st; O.adj = adj;
    long xv, vx;
    for (int x = 0; x < n; x++) {
        cx[(long)x * n + x] = 0;
        for (int v = x + 1; v < n; v++) { ocm_pair(&O, x, v, &xv, &vx); cx[(long)x * n + v] = (int)xv; cx[(long)v * n + x] = (int)vx; }
    }
}

// a walk from the given order and the descent over every item; the kick moves d items each at most R positions, or with
// block > 1 shuffles that many consecutive items; cx (or NULL) the pair costs from pfa_ocm_matrix
void *pfa_ocm_new(int n, int nfix, const int *st, const int *adj, const long *w, const int *cx, const int *order, uint64_t seed,
                  int d, int R, int block, int ties, double cut, int win) {
    Ocm *O = calloc(1, sizeof(Ocm));
    Perm *P = &O->P;
    perm_init(P, n, d, seed);
    P->pos = ocm_pos; P->out = ocm_out; P->cost = ocm_cost; P->move = ocm_move;
    O->nfix = nfix; O->st = st; O->adj = adj; O->w = w; O->cx = cx; O->ties = ties; O->block = block; O->win = win; O->R = R < 1 ? 1 : R;
    O->fen = malloc(sizeof(long) * (nfix + 1));
    O->where = malloc(sizeof(int) * n); O->queue = malloc(sizeof(int) * n); O->inq = calloc(n, sizeof(int));
    memcpy(P->cur, order, sizeof(int) * n);
    long xv, vx;
    P->T = 0;   // perm_accept at temperature 0: a result not above the current
    if (cut > 0 && n > 1) {   // the scans' cut: cut x the median |c(x, v) - c(v, x)| of 1023 random pairs
        long sm[1023];
        for (int r = 0; r < 1023; r++) {
            int x = rng_below(&P->rng, n), v = rng_below(&P->rng, n - 1);
            v += v >= x;
            ocm_pair(O, x, v, &xv, &vx);
            sm[r] = labs(xv - vx) * w[x] * w[v];
            for (int q = r; q > 0 && sm[q - 1] > sm[q]; q--) { long y = sm[q]; sm[q] = sm[q - 1]; sm[q - 1] = y; }
        }
        O->cut = (long)(cut * sm[511]) + 1;
    }
    long s = ocm_cost(P, P->cur, n);
    for (int j = 0; j < n; j++) { O->where[P->cur[j]] = j; P->ord[j] = P->cur[j]; }
    rng_shuffle(&P->rng, P->ord, n);
    O->qh = O->ql = 0;
    for (int j = 0; j < n; j++) ocm_push(O, &O->qh, &O->ql, P->ord[j]);
    P->cc = P->bc = s;   // the descent over every item runs in the first slices
    memcpy(P->best, P->cur, sizeof(int) * n);
    return O;
}

void pfa_ocm_free(void *h) {
    Ocm *O = h;
    perm_release(&O->P);
    free(O->fen); free(O->where); free(O->queue); free(O->inq);
    free(h);
}

long pfa_ocm_work(void *h) { return ((Ocm *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, work
void pfa_ocm_books(void *h, int64_t *out) {
    Perm *P = &((Ocm *)h)->P;
    out[0] = P->kicks; out[1] = P->folds; out[2] = P->fold_falls; out[3] = P->work;
}

long pfa_ocm_best(void *h, int *out) {
    Perm *P = &((Ocm *)h)->P;
    memcpy(out, P->best, sizeof(int) * P->n);
    return P->bc;
}

// kicks (d items each moved at most R positions, priced on the way), the descent from the queue, the acceptance; no
// step past the run's end (common.c's cap): a kick refused before its descent is dropped, one refused in it accepted as
// it stands
long pfa_ocm_slice(void *h, long left) {
    Ocm *O = h;
    Perm *P = &O->P;
    int n = P->n, *t = P->tmp, *where = O->where;
    long until = P->work + (left > 0 ? left : 1), xv, vx;
    perm_open(P);
    if (O->ql) {   // the first descent, resumed
        for (int j = 0; j < n; j++) where[P->cur[j]] = j;
        ocm_descend(O, P->cur, &P->cc, &O->qh, &O->ql, until);
        P->bc = P->cc;
        memcpy(P->best, P->cur, sizeof(int) * n);
        perm_shut(P);
        return P->bc;
    }
    while (P->work < until && !P->capped) {
        memcpy(t, P->cur, sizeof(int) * n);
        long s = P->cc;
        int head = 0, len = 0, kd = 0;
        if (O->block > 1) {   // a block of consecutive items shuffled, priced by its pairs
            int L = O->block < n ? O->block : n, i1 = rng_below(&P->rng, n - L + 1);
            for (int a = i1; a < i1 + L; a++)
                for (int b = a + 1; b < i1 + L; b++) { ocm_pair(O, t[a], t[b], &xv, &vx); s -= O->w[t[a]] * O->w[t[b]] * xv; }
            rng_shuffle(&P->rng, t + i1, L);
            for (int a = i1; a < i1 + L; a++) {
                for (int b = a + 1; b < i1 + L; b++) { ocm_pair(O, t[a], t[b], &xv, &vx); s += O->w[t[a]] * O->w[t[b]] * xv; }
                P->rem[kd++] = t[a];
            }
        }
        for (int r = 0; r < (O->block > 1 ? 0 : P->d); r++) {
            int i = rng_below(&P->rng, n), j = i + (int)rng_below(&P->rng, 2 * O->R + 1) - O->R;
            if (j < 0) j = 0;
            if (j > n - 1) j = n - 1;
            if (j == i) continue;
            int x = t[i];
            if (j > i) {
                for (int q = i + 1; q <= j; q++) { ocm_pair(O, x, t[q], &xv, &vx); s += O->w[x] * O->w[t[q]] * (vx - xv); }
                memmove(t + i, t + i + 1, sizeof(int) * (j - i));
            } else {
                for (int q = j; q < i; q++) { ocm_pair(O, x, t[q], &xv, &vx); s += O->w[x] * O->w[t[q]] * (xv - vx); }
                memmove(t + j + 1, t + j, sizeof(int) * (i - j));
            }
            t[j] = x;
            P->rem[kd++] = x;
        }
        if (P->capped || !perm_fits(P, n / 8 + 1)) break;
        for (int j = 0; j < n; j++) where[t[j]] = j;
        P->work += n / 8 + 1;
        for (int r = 0; r < kd; r++) {   // the kicked items and their neighbours
            int x = P->rem[r], at = where[x];
            ocm_push(O, &head, &len, x);
            if (at > 0) ocm_push(O, &head, &len, t[at - 1]);
            if (at + 1 < n) ocm_push(O, &head, &len, t[at + 1]);
        }
        ocm_descend(O, t, &s, &head, &len, LONG_MAX);
        for (int r = 0; P->capped && r < len; r++) O->inq[O->queue[(head + r) % n]] = 0;   // the queue dropped
        P->kicks++;
        perm_accept(P, s);
    }
    perm_shut(P);
    return P->bc;
}

// the fold of the walk's order with other, no step past the run's end; the items taken out (0: nothing done)
int pfa_ocm_fold(void *h, const int *other) {
    Perm *P = &((Ocm *)h)->P;
    perm_open(P);
    int r = perm_fold(P, other);
    perm_shut(P);
    return r;
}

int pfa_ocm_take(void *h, const int *x, long s) { return perm_take(&((Ocm *)h)->P, x, s); }

// the crossings of an order of n vertices (unit weights), by a Fenwick tree over the nfix fixed vertices
long pfa_ocm_count(int n, int nfix, const int *st, const int *adj, const int *order) {
    long *f = calloc(nfix + 1, sizeof(long)), tot = 0, c = 0;
    for (int i = 0; i < n; i++) {
        int x = order[i];
        for (int e = st[x]; e < st[x + 1]; e++) {
            long le = 0;
            for (int p = adj[e] + 1; p > 0; p -= p & -p) le += f[p];
            c += tot - le;
        }
        for (int e = st[x]; e < st[x + 1]; e++) {
            for (int p = adj[e] + 1; p <= nfix; p += p & -p) f[p]++;
            tot++;
        }
    }
    free(f);
    return c;
}

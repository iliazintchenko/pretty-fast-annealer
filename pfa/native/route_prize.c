// Prizes, the team orienteering problem on route()'s kernel and loop (included by pfa.c after route_fold.c): nc
// customers, each with a prize, m vehicles, each route from the start to the end within a time limit, each customer
// served within its window if it has one; the visited customers of greatest total prize. A customer may be unvisited
// (rof -1 in the kernel; in a cycle, the route holding the marker nc). The descent's cost: the unvisited customers'
// prizes (pz, each prize times a weight that puts one unit of prize above any length), plus the routes' length, plus
// mu per unit of time warp: of a depot window [ready, limit] and the customers' windows, read by Vidal's segments.
// The depot's row of D is from the start, its column to the end (they may differ; route.c reads D from, to). Moves:
// route()'s (relocate, swap, 2-opt, 2-opt*, SWAP*) on the visited customers; an unvisited customer inserted at its
// best place in any route, or in place of a visited candidate; a visited one removed. The descent alternates
// route()'s descent and a pass of these until neither improves.

// One pass of the prize moves over the customers (in the iterated local search an insertion only beside a candidate);
// returns those applied. ck, cm (or NULL; with prom): per customer the clock of its last test that failed (negative:
// unvisited then) and the mu of it; a test whose routes have not changed since, at that mu, is not made again (it reads
// only c's route, or its candidates' routes and the empty ones: it fails again). ord (or NULL: by index): the
// customers in the order they are taken.
static int pz_pass(LS *S, int *ck, double *cm, const int *ord) {
    int applied = 0;
    const double mu = S->mu;
    for (int q = 0; q < S->nc; q++) {
        const int c = ord ? ord[q] : q + 1;
        if (S->rof[c] >= 0) {   // c removed
            const int r = S->rof[c], i = S->pof[c];
            Route *R = &S->R[r];
            if (ck && ck[c] > 0 && cm[c] == mu && R->stamp <= ck[c]) continue;
            const double d = ls_d(S, ls_city(R, i - 1), ls_city(R, i + 1));
            double g = S->pz[c] + d - R->e[i] - R->e[i + 1];
            if (g - mu * R->warp < -S->eps && !ls_flat(S, R, g, d - R->e[i] - R->e[i + 1], R->warp, -S->eps)) {   // the time warp falls at most to zero
                g += mu * (sg_movein(S, R, i, 0, 0) - R->warp);
                if (g < -S->eps) { if (S->prom) ls_promote(S, c); ls_remove(R, i, 1); ls_update(S, r); S->rof[c] = -1; S->moves++; applied++; continue; }
            }
            if (ck) { ck[c] = S->clock; cm[c] = mu; }
            continue;
        }
        if (ck && ck[c] < 0 && cm[c] == mu) {
            int same = 1;
            for (int k = 0; k < S->K && same; k++) { const int r = S->rof[S->nn[(c - 1) * S->K + k]]; same = r < 0 || S->R[r].stamp <= -ck[c]; }
            for (int r = 0; r < S->m && same; r++) same = S->R[r].len || S->R[r].stamp <= -ck[c];
            if (same) continue;
        }
        double best = -S->eps;
        int br = -1, bp = -2, bv = 0, empty = 0;
#define try_in(r, p) do { Route *R = &S->R[r]; \
            const double d1 = ls_d(S, ls_city(R, p), c), d2 = ls_d(S, c, ls_city(R, (p) + 1)); \
            double g = -S->pz[c] + d1 + d2 - R->e[(p) + 1]; \
            if (g < best && !ls_flat(S, R, g, d1 + d2 - R->e[(p) + 1], R->warp, best)) { \
                g += mu * (sg_movein(S, R, -1, p, c) - R->warp); if (g < best) { best = g; br = r; bp = p; bv = 0; } } \
        } while (0)   /* an insertion adds no less than zero time warp: priced only when its length gain beats the best */
        if (S->prom) {   // the iterated local search: c beside a visited candidate, or alone in an empty route
            for (int k = 0; k < S->K; k++) {
                const int v = S->nn[(c - 1) * S->K + k], r = S->rof[v];
                if (r >= 0) { try_in(r, S->pof[v] - 1); try_in(r, S->pof[v]); }
            }
            for (int r = 0; r < S->m; r++) if (S->R[r].len == 0) { try_in(r, -1); break; }
        } else
            for (int r = 0; r < S->m; r++) {   // c inserted after index p (-1 the start; one empty route, as any)
                if (S->R[r].len == 0 && empty++) continue;
                for (int p = -1; p < S->R[r].len; p++) try_in(r, p);
            }
#undef try_in
        for (int k = 0; k < S->K; k++) {   // c in place of a visited candidate v
            const int v = S->nn[(c - 1) * S->K + k], r = S->rof[v];
            if (r < 0) continue;
            Route *R = &S->R[r];
            const int j = S->pof[v], P = ls_city(R, j - 1), N = ls_city(R, j + 1);
            const double d1 = ls_d(S, P, c), d2 = ls_d(S, c, N);
            double g = S->pz[v] - S->pz[c] + d1 + d2 - R->e[j] - R->e[j + 1];
            if (g - mu * R->warp >= best || ls_flat(S, R, g, d1 + d2 - R->e[j] - R->e[j + 1], R->warp, best)) continue;
            g += mu * (sg_cat(S, sg_add(S, R->fw[j], c), R->bw[j + 1]).warp - R->warp);
            if (g < best) { best = g; br = r; bp = j; bv = v; }
        }
        if (br < 0) { if (ck) { ck[c] = -S->clock; cm[c] = mu; } continue; }
        Route *R = &S->R[br];
        if (bv) R->seq[bp] = c; else ls_insert(R, bp + 1, &c, 1);
        ls_update(S, br);
        if (bv) S->rof[bv] = -1;
        if (S->prom) ls_promote(S, c);
        S->moves++; applied++;
    }
    return applied;
}

// The kernel's state for prizes (S.pz the weighted prizes, pzl[0] 0), its routes empty; flat (route.c) without
// windows.
static void pz_open(LS *S, int nc, int m, const double *x, const double *y, int K, const int *nn, const double *D,
                    const double *tw, const double *pzl, const int *dem, double mu) {
    ls_open(S, nc, m, x, y, 0, dem, 1 << 30, 0.0, K, nn, D, NULL, 1, tw, mu, NULL, 0);
    S->pz = pzl;
    int flat = tw[0] == 0 && tw[2] == 0;
    for (int c = 1; c <= nc && flat; c++) flat = tw[3 * c] == 0 && tw[3 * c + 1] == tw[1] && tw[3 * c + 2] == 0;
    S->flat = flat ? tw[1] : 0.0;
    free(S->ang); S->ang = NULL;   // routes from a start to another end: no sectors about one point
}

// The cycle t (customers 0 .. nc - 1, the marker nc, copies nc + 1 .. nc + m + 1) read into S's routes.
static void pz_load(LS *S, const int *t) {
    const int nc = S->nc, m = S->m, n = nc + m + 2;
    int p0 = 0, nr = 0, L = 0, marked = 0, *b = S->buf;
    while (t[p0] <= nc) p0++;
    for (int q = 1; q <= n; q++) {   // the segments between copies; the marker's is the unvisited
        const int c = t[(p0 + q) % n];
        if (c == nc) { marked = 1; continue; }
        if (c < nc) { b[L++] = c + 1; continue; }
        if (L && !marked) {
            if (nr == m) abort();   // more routes than vehicles: a cycle the loop cannot make
            memcpy(S->R[nr].seq, b, sizeof(int) * L); S->R[nr++].len = L;
        }
        L = marked = 0;
    }
    for (int r = nr; r < m; r++) S->R[r].len = 0;
    for (int c = 0; c <= nc; c++) S->rof[c] = -1;
    for (int r = 0; r < m; r++) ls_update(S, r);
}

// S's routes written as a cycle t (the routes, then the last copy, the marker and the unvisited ascending). Returns the
// cost (unvisited prizes plus length), the time warp in *warp.
static double pz_store(const LS *S, int *t, double *warp) {
    const int nc = S->nc, m = S->m;
    int k = 0;
    double cost = 0.0, Wp = 0.0;
    for (int r = 0; r < m; r++) {
        t[k++] = nc + 1 + r;
        for (int i = 0; i < S->R[r].len; i++) t[k++] = S->R[r].seq[i] - 1;
        cost += S->R[r].dist; Wp += S->R[r].warp;
    }
    t[k++] = nc + 1 + m; t[k++] = nc;
    for (int c = 1; c <= nc; c++) if (S->rof[c] < 0) { t[k++] = c - 1; cost += S->pz[c]; }
    *warp = Wp < 1e-9 ? 0.0 : Wp;
    return cost;
}

// The descent of the cycle t at mu per unit of time warp, its passes stopped at the route deadline (route_late); t
// rewritten (pz_store's). Returns the cost, the time warp in *warp.
static double pz_descend(int nc, int m, const double *x, const double *y, int K, const int *nn, const double *D,
                         const double *tw, const double *pzl, const int *dem, double mu, int *t, double *warp) {
    LS S;
    pz_open(&S, nc, m, x, y, K, nn, D, tw, pzl, dem, mu);
    pz_load(&S, t);
    S.clock = 1;
    for (int r = 0; r < m; r++) S.R[r].stamp = 1;
    do ls_run(&S); while (!route_late() && pz_pass(&S, NULL, NULL, NULL));
    const double cost = pz_store(&S, t, warp);
    ls_close(&S);
    return cost;
}

// Split for prizes (Bouly, Dang and Moukrim's optimal split of a giant tour; an import): from each position of the
// order the longest run of customers that fits in the limit and their windows (tw, from the depot's ready time),
// then at most m disjoint runs of greatest total prize
// (by position, f[k][i]: the best from position i with k vehicles left). Writes the cycle as pz_descend reads it.
static void pz_split(int nc, int m, const int *order, const double *D, const double *tw, const double *pzc, int *t,
                     int *pos, int *jend, double *sc, double *f, unsigned char *take) {
    const double limit = tw[1];
    const long N1 = nc + 1;
#define DT(a, b) D[(long)(a) * N1 + (b)]   // a, b: 0 the depot, a customer c at c + 1
    int L = 0;
    for (int q = 0; q <= nc; q++) if (order[q] < nc) pos[L++] = order[q];
    for (int i = 0; i < L; i++) {   // T: the time service starts at pos[j]
        double T = fmax(tw[3 * (pos[i] + 1)], tw[0] + DT(0, pos[i] + 1)), s = pzc[pos[i]];
        int j = i;
        while (j + 1 < L) {
            const int a = pos[j] + 1, b = pos[j + 1] + 1;
            const double Tb = fmax(tw[3 * b], T + tw[3 * a + 2] + DT(a, b));
            if (Tb > tw[3 * b + 1] || Tb + tw[3 * b + 2] + DT(b, 0) > limit) break;
            T = Tb; j++; s += pzc[pos[j]];
        }
        jend[i] = j; sc[i] = s;
    }
#undef DT
    for (int k = 0; k <= m; k++) f[(long)k * (L + 1) + L] = 0.0;
    for (int i = 0; i < L; i++) f[i] = 0.0;
    for (int k = 1; k <= m; k++)
        for (int i = L - 1; i >= 0; i--) {
            const double skip = f[(long)k * (L + 1) + i + 1], use = sc[i] + f[(long)(k - 1) * (L + 1) + jend[i] + 1];
            take[(long)k * (L + 1) + i] = use > skip;
            f[(long)k * (L + 1) + i] = use > skip ? use : skip;
        }
    int k = 0, r = 0;
    unsigned char *in = take;   // reused below as the visited marks, the table read first
    int *runs = malloc(sizeof(int) * 2 * (m + 1)), nr = 0;
    for (int i = 0, left = m; i < L && left > 0;) {
        if (take[(long)left * (L + 1) + i]) { runs[2 * nr] = i; runs[2 * nr + 1] = jend[i]; nr++; i = jend[i] + 1; left--; }
        else i++;
    }
    memset(in, 0, nc);
    for (r = 0; r < nr; r++) {
        t[k++] = nc + 1 + r;
        for (int i = runs[2 * r]; i <= runs[2 * r + 1]; i++) { t[k++] = pos[i]; in[pos[i]] = 1; }
    }
    for (; r < m; r++) t[k++] = nc + 1 + r;
    t[k++] = nc + 1 + m; t[k++] = nc;
    for (int c = 0; c < nc; c++) if (!in[c]) t[k++] = c;
    free(runs);
}

// `restarts` restarts of the loop for prizes, route()'s loop: a pool of P solutions (pool, plen, cnt persist; route
// cycles of nc + 1 customers with the marker and m + 1 copies) by cost and diversity (par[2] > 0); a restart is a child
// of two members (each the better of two drawn) by order crossover and the split above, or every fourth (counted from
// par[3], the restarts made before the call) a walk biased
// to a member's route edges, then descended; a result over the limit is descended again at ten, a hundred, ... times
// mu (par[1] more), and a result within it offered to the pool and group-folded with every member (the unvisited as
// one route costed by its prizes). mu is the loop's, st[0], raised by a fifth every 20 descents when fewer than par[0]
// - 0.05 of them ended within the limit and lowered by 15 per cent when more than par[0] + 0.05 did (st[1], st[2]).
// x, y: nc + 1 (the customers, then the depot); nn: nc x K candidates, nnw: the same with a row for the marker (the
// walk's); D: (nc + 1)^2, the depot first (its row from the start, its column to the end); Dg: D with the marker last;
// tw: (nc + 1) x 3, ready, due and service times, the depot first (its due time the limit); pzc: nc + 1 weighted
// prizes, the marker's 0. Restarts stop at the route deadline (route_late). Returns the restarts after which
// the best fell.
int pfa_top_loop(int nc, int m, const double *x, const double *y, int K, const int *nn, const int *nnw, int restarts, uint64_t seed,
                 double share, int P, int *pool, double *plen, int *cnt, const double *D, const double *Dg,
                 const double *tw, const double *pzc, const double *par, double *st) {
    const int nc1 = nc + 1, m1 = m + 1, n = nc1 + m1, repair = (int)par[1], diverse = par[2] > 0;
    const double target = par[0];
    double *pzl = malloc(sizeof(double) * (nc + 1));
    pzl[0] = 0.0;
    for (int c = 0; c < nc; c++) pzl[c + 1] = pzc[c];
    int *dem = calloc(nc, sizeof(int)), *order = malloc(sizeof(int) * nc1), *t = malloc(sizeof(int) * n), *child = malloc(sizeof(int) * n);
    int *bn = malloc(sizeof(int) * 2 * nc1), *pos = malloc(sizeof(int) * nc), *jend = malloc(sizeof(int) * nc);
    double *sc = malloc(sizeof(double) * nc), *f = malloc(sizeof(double) * (m + 1) * (nc + 1)), *was = malloc(sizeof(double) * P);
    unsigned char *take = malloc((size_t)(m + 1) * (nc + 1) + nc1), *taken = malloc(nc1), *used = malloc(P);
    DivPool V;
    if (diverse) div_open(&V, P, nc1, m1, pool, plen);
#define offer(t_, l_) (diverse ? pool_offer_div(&V, P, nc1, m1, pool, plen, t_, l_, cnt) : pool_offer(P, nc1, m1, pool, plen, t_, l_, cnt))
    uint64_t rng = seed | 1;
    int improved = 0;
    for (int r = 0; r < restarts && !route_late(); r++) {
        int filled = 0;
        for (int i = 0; i < P; i++) filled += plen[i] < INFINITY;
        const double best0 = plen[pool_best(P, plen)];
        int j = -1, j2 = -1;
        for (int i = 0; i < P; i++) { was[i] = plen[i]; used[i] = 0; }
#define PICK(out) { int pick = rng_mod(&rng, filled); for (int i = 0; i < P; i++) if (plen[i] < INFINITY && pick-- == 0) { out = i; break; } }
        if (filled) {
            PICK(j); { int alt = j; PICK(alt); if (plen[alt] < plen[j]) j = alt; }
            if (filled >= 2) { do { PICK(j2); int alt = j2; PICK(alt); if (plen[alt] < plen[j2]) j2 = alt; } while (j2 == j); }
            pool_edges(nc1, m1, pool + (long)j * n, bn);
        }
#undef PICK
        const int crossed = j2 >= 0 && (r + (int)par[3]) % 4 != 3;
        if (crossed) pool_ox(nc1, m1, pool + (long)j * n, pool + (long)j2 * n, order, &rng, taken);
        else pfa_route_walk(nc1, x, y, K, nnw, j >= 0 ? bn : NULL, share, rng_next(&rng), order);
        pz_split(nc, m, order, D, tw, pzc, t, pos, jend, sc, f, take);
        double wp, len = pz_descend(nc, m, x, y, K, nn, D, tw, pzl, dem, st[0], t, &wp);
        if (target > 0) {
            st[1] += wp == 0; st[2] += 1;
            if (st[2] >= 20) {
                const double fr = st[1] / st[2];
                if (fr < target - 0.05) st[0] *= 1.2;
                else if (fr > target + 0.05) st[0] *= 0.85;
                st[1] = st[2] = 0;
            }
        }
        for (int q = 0, fm = 10; wp > 0 && q <= repair && !route_late(); q++, fm *= 10) len = pz_descend(nc, m, x, y, K, nn, D, tw, pzl, dem, fm * st[0], t, &wp);
        if (wp == 0) {
            offer(t, len);
            if (filled)
                for (int i = 0; i < P; i++) if (plen[i] < INFINITY) {
                    int tk, gr; const double pl = plen[i];
                    const double c = route_gfold(nc1, m1, x, y, 0, Dg, pool + (long)i * n, t, child, &tk, &gr, NULL, 0.0, NULL, pzc);
                    if (tk && c < fmin(pl, len) - 1e-9) { used[i] = 1; offer(child, c); }
                }
        }
        const int fell = plen[pool_best(P, plen)] < best0 - 1e-9;
        improved += fell;
        if (j >= 0) used[j] = 1;
        if (j2 >= 0) used[j2] = 1;
        for (int i = 0; i < P; i++) if (used[i] && plen[i] == was[i]) { cnt[2 * i]++; cnt[2 * i + 1] += fell; }
    }
#undef offer
    if (diverse) div_close(&V);
    free(pzl); free(dem); free(order); free(t); free(child); free(bn); free(pos); free(jend); free(sc); free(f); free(was); free(take); free(taken); free(used);
    return improved;
}

// The routes of the cycle t as pz_load reads them: route r's customers (0 .. nc - 1) at seq + r nc, len[r] of them.
static void pz_routes(int nc, int m, const int *t, int *seq, int *len, int *buf) {
    const int n = nc + m + 2;
    int p0 = 0, nr = 0, L = 0, marked = 0;
    while (t[p0] <= nc) p0++;
    for (int q = 1; q <= n; q++) {
        const int c = t[(p0 + q) % n];
        if (c == nc) { marked = 1; continue; }
        if (c < nc) { buf[L++] = c; continue; }
        if (L && !marked) { memcpy(seq + (long)nr * nc, buf, sizeof(int) * L); len[nr++] = L; }
        L = marked = 0;
    }
    for (; nr < m; nr++) len[nr] = 0;
}

// A child of the cycles a and b (m >= 2) by whole routes (Nagata and Braysy's SREX, its idea): 1 .. m - 1 of a's
// routes at random, then while a vehicle is free b's route of greatest prize among the customers not yet taken (those
// left out, b's order kept: no longer by the triangle inequality), descended at the loop's mu (st[0]) and again at ten,
// a hundred, ... times it (par[1] more) while over the limit; a result within it offered to the pool. t: the child as
// pz_store writes it. Returns its cost (infinite when over the limit).
double pfa_top_cross(int nc, int m, const double *x, const double *y, int K, const int *nn, const double *D, const double *tw,
                     const double *pzc, const double *par, const double *st, const int *a, const int *b, uint64_t seed,
                     int P, int *pool, double *plen, int *cnt, int *t) {
    const int repair = (int)par[1];
    int *sa = malloc(sizeof(int) * 2 * (size_t)m * nc), *sb = sa + (long)m * nc, *la = malloc(sizeof(int) * 3 * m), *lb = la + m, *pick = lb + m;
    int *buf = malloc(sizeof(int) * nc), *dem = calloc(nc, sizeof(int));
    unsigned char *in = calloc(nc + m, 1), *done = in + nc;
    double *pzl = malloc(sizeof(double) * (nc + 1));
    pzl[0] = 0.0;
    for (int c = 0; c < nc; c++) pzl[c + 1] = pzc[c];
    pz_routes(nc, m, a, sa, la, buf); pz_routes(nc, m, b, sb, lb, buf);
    uint64_t rng = seed | 1;
    for (int r = 0; r < m; r++) pick[r] = r;
    for (int r = m - 1; r > 0; r--) { const int j = rng_mod(&rng, r + 1), w = pick[r]; pick[r] = pick[j]; pick[j] = w; }
    const int ka = 1 + rng_mod(&rng, m - 1);
    int k = 0;
    for (int q = 0; q < ka; q++) {
        const int r = pick[q];
        t[k++] = nc + 1 + q;
        for (int i = 0; i < la[r]; i++) { const int c = sa[(long)r * nc + i]; t[k++] = c; in[c] = 1; }
    }
    for (int q = ka; q < m; q++) {
        int rb = -1;
        double bs = -1.0;
        for (int r = 0; r < m; r++) {
            if (done[r]) continue;
            double s = 0.0;
            for (int i = 0; i < lb[r]; i++) if (!in[sb[(long)r * nc + i]]) s += pzc[sb[(long)r * nc + i]];
            if (s > bs) { bs = s; rb = r; }
        }
        done[rb] = 1;
        t[k++] = nc + 1 + q;
        for (int i = 0; i < lb[rb]; i++) { const int c = sb[(long)rb * nc + i]; if (!in[c]) { t[k++] = c; in[c] = 1; } }
    }
    t[k++] = nc + 1 + m; t[k++] = nc;
    for (int c = 0; c < nc; c++) if (!in[c]) t[k++] = c;
    double wp, cost = pz_descend(nc, m, x, y, K, nn, D, tw, pzl, dem, st[0], t, &wp);
    for (int q = 0, fm = 10; wp > 0 && q <= repair; q++, fm *= 10) cost = pz_descend(nc, m, x, y, K, nn, D, tw, pzl, dem, fm * st[0], t, &wp);
    if (wp > 0) cost = INFINITY;
    else if (par[2] > 0) {
        DivPool V;
        div_open(&V, P, nc + 1, m + 1, pool, plen);
        pool_offer_div(&V, P, nc + 1, m + 1, pool, plen, t, cost, cnt);
        div_close(&V);
    } else pool_offer(P, nc + 1, m + 1, pool, plen, t, cost, cnt);
    free(sa); free(la); free(buf); free(dem); free(in); free(pzl);
    return cost;
}

// Route r's order (k = len + 1 cities, the depot 0; its distances symmetric) cut at three random places and
// reconnected A C B D (a double bridge), then descended by the tour kernel's chains (pfa_tour_descent, 5-opt basis)
// over each city's 8 nearest in the route, none starting at an edge of the order before the kick (LKH's repair of a
// kick); written back when not longer.
static void pz_retour(LS *S, int r, uint64_t *rng) {
    Route *R = &S->R[r];
    const int k = R->len + 1, K = 8;
    double *M = malloc(sizeof(double) * k * k);
    int *nn = malloc(sizeof(int) * K * k), *o = malloc(sizeof(int) * k), *id = malloc(sizeof(int) * k);
    for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) M[i * k + j] = ls_d(S, i ? R->seq[i - 1] : R->dep, j ? R->seq[j - 1] : R->dep);
    for (int i = 0; i < k; i++) {   // the K nearest by insertion
        int *row = nn + i * K, c = 0;
        for (int j = 0; j < k; j++) {
            if (j == i) continue;
            int q = c < K ? c++ : K;
            if (q == K && M[i * k + j] >= M[i * k + row[K - 1]]) continue;
            if (q == K) q = K - 1;
            while (q > 0 && M[i * k + row[q - 1]] > M[i * k + j]) { row[q] = row[q - 1]; q--; }
            row[q] = j;
        }
    }
    int p[3];
    for (int q = 0; q < 3; q++) p[q] = 1 + rng_mod(rng, k - 1);
    if (p[0] > p[1]) { int z = p[0]; p[0] = p[1]; p[1] = z; }
    if (p[1] > p[2]) { int z = p[1]; p[1] = p[2]; p[2] = z; }
    if (p[0] > p[1]) { int z = p[0]; p[0] = p[1]; p[1] = z; }
    if (p[0] == p[1] || p[1] == p[2]) goto out;
    int z = 0;
    for (int i = 0; i < k; i++) id[i] = i;
    for (int i = 0; i < p[0]; i++) o[z++] = i;
    for (int i = p[1]; i < p[2]; i++) o[z++] = i;
    for (int i = p[0]; i < p[1]; i++) o[z++] = i;
    for (int i = p[2]; i < k; i++) o[z++] = i;
    long chains = 0;
    if (pfa_tour_descent(k, M, M + k, 4, K, nn, NULL, o, 4, &chains, id) <= R->dist + 1e-9) {
        int at = 0;
        while (o[at]) at++;
        for (int i = 1; i < k; i++) nn[i] = R->seq[o[(at + i) % k] - 1];
        memcpy(R->seq, nn + 1, sizeof(int) * R->len);
        ls_update(S, r);
    }
out:
    free(M); free(nn); free(o); free(id);
}

// An iterated local search beside the pool (route()'s pfa_route_ils for prizes; few long routes, where a restart's
// whole descent is costly), from the current solution cur (the pool's best when cur[0] < 0): an iteration takes k
// (1 .. kmax) visited customers near a random one out and puts as many unvisited among its candidates in at their
// cheapest places whatever the limit (or, with probability par[5] when the random one is unvisited, empties a random
// route and puts it and k of its unvisited candidates in that route: a route moved across the map; else with
// probability par[7] takes strings out in place of the k customers: SISR's string removal, an import; or, with
// probability par[8], 0 unless the routes' distances are symmetric, kicks a random route's order: pz_retour), then
// descends (only the customers the changes touched retested; the prize moves taken by prize, largest first: SISR's
// recreate order, an import) at its own mu (ist: from a thousand times the loop's, steered
// towards par[4] of the descents within the limit), again at ten, a hundred, ... times it (par[1] more) while over
// the limit; a result within the limit is offered to the pool and kept when its cost is below the current one's plus
// T ln(1 / u), u uniform (SISR's annealed acceptance, T = par[6]), others undone. cur persists across calls, ist[3] the
// least cost it has held. Returns the iterations after which the pool's best fell.
int pfa_top_ils(int nc, int m, const double *x, const double *y, int K, const int *nn, int iters, uint64_t seed, int kmax,
                int *cur, int P, int *pool, double *plen, int *cnt, const double *D,
                const double *tw, const double *pzc, const double *par, const double *st, double *ist) {
    const int nc1 = nc + 1, m1 = m + 1, n = nc1 + m1, repair = (int)par[1], diverse = par[2] > 0;
    if (ist[0] == 0) ist[0] = 1000 * st[0];
    double mu = ist[0];
    if (!(plen[pool_best(P, plen)] < INFINITY)) return 0;
    double *pzl = malloc(sizeof(double) * (nc + 1));
    pzl[0] = 0.0;
    for (int c = 0; c < nc; c++) pzl[c + 1] = pzc[c];
    int *dem = calloc(nc, sizeof(int)), *t = malloc(sizeof(int) * n), *save = malloc(sizeof(int) * (size_t)m * (nc + 1));
    int *slen = malloc(sizeof(int) * m), *srof = malloc(sizeof(int) * (nc + 1)), *pick = malloc(sizeof(int) * 2 * (kmax + 1));
    int *pair = calloc((size_t)m * m, sizeof(int)), *mark = malloc(sizeof(int) * m), *rd = malloc(sizeof(int) * m);
    Ins3 *I1 = malloc(sizeof(Ins3) * (nc + 1)), *I2 = malloc(sizeof(Ins3) * (nc + 1));
    int *ck = calloc(nc + 1, sizeof(int)), *ord = malloc(sizeof(int) * nc);
    for (int a = 0; a < nc; a++) {   // the customers by prize, largest first
        int b = a;
        for (; b > 0 && pzc[ord[b - 1] - 1] < pzc[a]; b--) ord[b] = ord[b - 1];
        ord[b] = a + 1;
    }
    double *cm = malloc(sizeof(double) * (nc + 1));
    LS S;
    pz_open(&S, nc, m, x, y, K, nn, D, tw, pzl, dem, mu);
    S.prom = malloc(nc + 1);
    if (cur[0] < 0) memcpy(cur, pool + (long)pool_best(P, plen) * n, sizeof(int) * n);
    pz_load(&S, cur);
    memset(S.prom, 0, nc + 1);
    double wp, now = pz_store(&S, t, &wp);
    if (now < ist[3]) ist[3] = now;
    DivPool V;
    if (diverse) div_open(&V, P, nc1, m1, pool, plen);
    uint64_t rng = seed | 1;
    int improved = 0;
    for (int i = 0; i < iters && !route_late(); i++) {
        mu = S.mu = ist[0];
        const double best0 = plen[pool_best(P, plen)];
        for (int r = 0; r < m; r++) { memcpy(save + (long)r * (nc + 1), S.R[r].seq, sizeof(int) * S.R[r].len); slen[r] = S.R[r].len; }
        memcpy(srof, S.rof, sizeof(int) * (nc + 1));
        const int c0 = S.clock, k = 1 + rng_mod(&rng, kmax);
        const int s = 1 + rng_mod(&rng, nc);
        int no = 0, ni = 0, *in = pick + kmax + 1, only = -1, strings = 0, retour = 0;
        if (par[8] > 0 && rng_unit(&rng) < par[8]) {   // a random route's order kicked and descended (pz_retour)
            const int r = rng_mod(&rng, m);
            retour = 1;
            if (S.R[r].len >= 8) pz_retour(&S, r, &rng);   // the prize pass then fills the length it frees
        } else if (S.rof[s] < 0 && rng_unit(&rng) < par[5]) {   // a route emptied, grown again from the unvisited s
            only = rng_mod(&rng, m);
            Route *R = &S.R[only];
            for (int i = 0; i < R->len; i++) { ls_promote(&S, R->seq[i]); S.rof[R->seq[i]] = -1; }
            R->len = 0; ls_update(&S, only);
            in[ni++] = s;
        } else strings = rng_unit(&rng) < par[7];
        for (int q = -1; !retour && q < K && (no < k || ni < k); q++) {   // s and its candidates: the visited out, the unvisited in
            const int c = q < 0 ? s : S.nn[(s - 1) * K + q];
            if (q >= 0 && c == s) continue;   // one customer: its own candidate
            if (only >= 0) { if (q >= 0 && S.rof[c] < 0 && ni <= k) in[ni++] = c; continue; }
            if (S.rof[c] >= 0 && no < k && !strings) pick[no++] = c;
            else if (S.rof[c] < 0 && ni < k) in[ni++] = c;
        }
        for (int q = 0; q < no; q++) { const int c = pick[q], r = S.rof[c]; ls_promote(&S, c); ls_remove(&S.R[r], S.pof[c], 1); ls_update(&S, r); S.rof[c] = -1; }
        if (strings) {   // 1 .. 4 c / (1 + L) strings (c = 10, the mean customers out), each of 1 .. L = min(10, the mean
            int vis = 0, nr = 0;   // route's length) customers about s or a candidate, from routes cut once each
            for (int r = 0; r < m; r++) { vis += S.R[r].len; rd[r] = 0; }
            const double L = fmin(10.0, (double)vis / m);
            int ks = 1 + (int)(rng_unit(&rng) * fmax(0.0, 40.0 / (1.0 + L) - 1.0));
            if (ks > m) ks = m;
            for (int q = -1; q < K && nr < ks; q++) {   // s and its candidates, each in a route not yet cut
                const int c = q < 0 ? s : S.nn[(s - 1) * K + q], r = S.rof[c];
                if (r < 0 || rd[r]) continue;
                Route *R = &S.R[r];
                const int l = 1 + (int)(rng_unit(&rng) * fmin(R->len, L)), i = S.pof[c];
                const int lo = i - l + 1 > 0 ? i - l + 1 : 0, hi = R->len - l < i ? R->len - l : i, a = lo + rng_mod(&rng, hi - lo + 1);
                for (int j = a; j < a + l; j++) ls_promote(&S, R->seq[j]);
                for (int j = a; j < a + l; j++) S.rof[R->seq[j]] = -1;
                ls_remove(R, a, l); ls_update(&S, r);
                rd[r] = 1; nr++;
            }
        }
        for (int q = ni - 1; q > (only >= 0); q--) { const int j = (only >= 0) + rng_mod(&rng, q + 1 - (only >= 0)), w = in[q]; in[q] = in[j]; in[j] = w; }
        for (int q = 0; q < ni; q++) {   // at its cheapest place (one empty route, as any; the emptied route's only)
            const int c = in[q];
            double best = INFINITY;
            int br = -1, bp = 0, empty = 0;
            for (int r = 0; r < m; r++) {
                Route *R = &S.R[r];
                if ((only >= 0 && r != only) || (R->len == 0 && empty++)) continue;
                for (int p = -1; p < R->len; p++) {
                    const double g = ls_d(&S, ls_city(R, p), c) + ls_d(&S, c, ls_city(R, p + 1)) - R->e[p + 1];
                    if (g < best) { best = g; br = r; bp = p; }
                }
            }
            ls_insert(&S.R[br], bp + 1, &c, 1); ls_update(&S, br); ls_promote(&S, c);
        }
        do ls_run_(&S, pair, mark, I1, I2); while (pz_pass(&S, ck, cm, ord));
        double cost = pz_store(&S, t, &wp);
        ist[1] += wp == 0; ist[2] += 1;
        if (ist[2] >= 20) {   // steered as the loop's, towards par[4] within the limit
            const double fr = ist[1] / ist[2];
            if (fr < par[4] - 0.05) ist[0] *= 1.2; else if (fr > par[4] + 0.05) ist[0] *= 0.85;
            ist[1] = ist[2] = 0;
        }
        for (int q = 0, fm = 10; wp > 0 && q <= repair; q++, fm *= 10) {
            S.mu = fm * mu;
            do ls_run_(&S, pair, mark, I1, I2); while (pz_pass(&S, ck, cm, ord));
            cost = pz_store(&S, t, &wp);
        }
        S.mu = mu;
        if (wp == 0) {
            if (diverse) pool_offer_div(&V, P, nc1, m1, pool, plen, t, cost, cnt); else pool_offer(P, nc1, m1, pool, plen, t, cost, cnt);
        }
        const int take = wp == 0 && cost < now - par[6] * log(1.0 - rng_unit(&rng));
        if (take) memcpy(cur, t, sizeof(int) * n);
        else {   // rejected: the changed routes put back, the unvisited unvisited again
            for (int r = 0; r < m; r++) if (S.R[r].stamp > c0) { memcpy(S.R[r].seq, save + (long)r * (nc + 1), sizeof(int) * slen[r]); S.R[r].len = slen[r]; S.R[r].stamp = -1; }
            for (int r = 0; r < m; r++) if (S.R[r].stamp == -1) ls_update(&S, r);
            for (int c = 1; c <= nc; c++) if (srof[c] < 0) S.rof[c] = -1;
        }
        if (take) { now = cost; if (cost < ist[3]) ist[3] = cost; }
        improved += plen[pool_best(P, plen)] < best0 - 1e-9;
    }
    if (diverse) div_close(&V);
    free(S.prom); S.prom = NULL;
    ls_close(&S);
    free(pzl); free(dem); free(t); free(save); free(slen); free(srof); free(pick); free(pair); free(mark); free(rd); free(I1); free(I2); free(ck); free(cm); free(ord);
    return improved;
}

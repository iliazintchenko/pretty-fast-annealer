// Customers with two orientations (included by route.c before the descent): a required edge of arc routing is a
// customer served one way or the other. The distance from a to b is then that from a's end to b's start: DA, the
// matrix over the oriented customers 2c + o (c 0 .. nc, the depot 0 its two rows alike, width 2 (nc + 1)). A route's
// sequence is the state; its orientations are each customer's current one (ori), the best for the sequence after the
// descent (arc_orient, Beullens' and Lacomme's split over the two orientations). Reversing a stretch flips each of its
// customers and leaves the stretch's own length unchanged (the shortest paths are symmetric), so the moves read only
// their new edges: relocate and swap put a moved customer in its better orientation, the pair relocate and the
// 2-opt moves flip what they reverse, and a customer may flip in place. Every move is O(1), as route.c's.
static inline double arc_d(const double *DA, int nc, int a, int oa, int b, int ob) { return DA[(long)(2 * a + oa) * (2 * nc + 2) + 2 * b + ob]; }
static inline int arc_o(const LS *S, int c) { return c ? S->ori[c] : 0; }
static inline double arc_f(const LS *S, int a, int oa, int b, int ob) { return arc_d(S->DA, S->nc, a, oa, b, ob); }
static inline double arc_e(const LS *S, int a, int b) { return arc_f(S, a, arc_o(S, a), b, arc_o(S, b)); }
// u between a and b (their orientations as they stand) in its better orientation, out in *o
static inline double arc_ins(const LS *S, int a, int u, int b, int *o) {
    const int oa = arc_o(S, a), ob = arc_o(S, b);
    const double c0 = arc_f(S, a, oa, u, 0) + arc_f(S, u, 0, b, ob), c1 = arc_f(S, a, oa, u, 1) + arc_f(S, u, 1, b, ob);
    *o = c1 < c0;
    return c1 < c0 ? c1 : c0;
}

// The least length of the route seq[0 .. len) (customers 1 .. nc) over its orientations, from the depot and back;
// the orientations out in ori (by customer) when given. back: scratch, 2 len.
static double arc_orient(const double *DA, int nc, const int *seq, int len, int *ori, int *back) {
    if (len == 0) return 0.0;
    double f0 = arc_d(DA, nc, 0, 0, seq[0], 0), f1 = arc_d(DA, nc, 0, 0, seq[0], 1);
    for (int i = 1; i < len; i++) {
        const int a = seq[i - 1], b = seq[i];
        double g[2];
        for (int o = 0; o < 2; o++) {
            const double x0 = f0 + arc_d(DA, nc, a, 0, b, o), x1 = f1 + arc_d(DA, nc, a, 1, b, o);
            g[o] = x1 < x0 ? x1 : x0; back[2 * i + o] = x1 < x0;
        }
        f0 = g[0]; f1 = g[1];
    }
    const int z = seq[len - 1];
    const double e0 = f0 + arc_d(DA, nc, z, 0, 0, 0), e1 = f1 + arc_d(DA, nc, z, 1, 0, 0);
    if (ori) {
        int o = e1 < e0;
        for (int i = len - 1; i >= 0; i--) { ori[seq[i]] = o; if (i) o = back[2 * i + o]; }
    }
    return e1 < e0 ? e1 : e0;
}

static inline void arc_flip(LS *S, const Route *R, int lo, int hi) { for (int q = lo; q <= hi; q++) S->ori[R->seq[q]] ^= 1; }

// u (route ru, index i) against the place after index j of route rv, as ls_try_. Returns 1 when a move was applied.
static int arc_try_(LS *S, int u, int rv, int j) {
    const int ru = S->rof[u], i = S->pof[u];
    Route *RU = &S->R[ru], *RV = &S->R[rv];
    const int inter = ru != rv;
    const int P = ls_city(RU, i - 1), N = ls_city(RU, i + 1), N2 = ls_city(RU, i + 2);
    const int v = ls_city(RV, j), Nv = ls_city(RV, j + 1);
    if (v == u) return 0;
    const int ou = S->ori[u], du = S->dem[u], dv = j >= 0 ? S->dem[v] : 0;
    const int x = i + 1 < RU->len ? RU->seq[i + 1] : 0, dx = x ? S->dem[x] : 0;
    const double *EU = RU->e, *EV = RV->e;
    double g;
    int o, o2;
    if (!inter && j < 0) {   // u flipped in place
        g = arc_f(S, P, arc_o(S, P), u, !ou) + arc_f(S, u, !ou, N, arc_o(S, N)) - EU[i] - EU[i + 1];
        if (g < -S->eps) { S->ori[u] ^= 1; ls_update(S, ru); S->moves++; return 1; }
    }
    // relocate u after v, in its better orientation
    if (!(ru == rv && (j == i || j == i - 1))) {
        g = arc_e(S, P, N) - EU[i] - EU[i + 1] + arc_ins(S, v, u, Nv, &o) - EV[j + 1];
        if (inter) g += ls_dpen2(S, RU->load, RV->load, du);
        if (g < -S->eps) { S->ori[u] = o; ls_relocate(S, ru, i, 1, rv, j, 0); return 1; }
    }
    // relocate (u, x) after v, as is or reversed (both flipped)
    if (x && !(ru == rv && (j == i || j == i + 1 || j == i - 1))) {
        double base = arc_e(S, P, N2) - EU[i] - EU[i + 2] - EV[j + 1];
        if (inter) base += ls_dpen2(S, RU->load, RV->load, du + dx);
        const int ov = arc_o(S, v), oN = arc_o(S, Nv), ox = S->ori[x];
        const double g1 = base + arc_f(S, v, ov, u, ou) + arc_f(S, x, ox, Nv, oN), g2 = base + arc_f(S, v, ov, x, !ox) + arc_f(S, u, !ou, Nv, oN);
        if (g1 < -S->eps || g2 < -S->eps) {
            if (g2 < g1) { S->ori[u] ^= 1; S->ori[x] ^= 1; }
            ls_relocate(S, ru, i, 2, rv, j, g2 < g1); return 1;
        }
    }
    if (j < 0) {   // v is the depot: the 2-opt* with the route's whole tail
        if (!inter) return 0;
        const int tailU = RU->load - RU->cum[i + 1];
        g = arc_e(S, u, Nv) + arc_e(S, 0, N) - EU[i + 1] - EV[0]
            + ls_pen(S, RU->cum[i + 1] + RV->load) + ls_pen(S, tailU) - ls_pen(S, RU->load) - ls_pen(S, RV->load);
        if (g < -S->eps) {
            int *b = S->buf, lenT = RU->len - i - 1;
            ls_room(RU, i + 1 + RV->len); ls_room(RV, lenT);
            memcpy(b, RU->seq + i + 1, sizeof(int) * lenT);
            memcpy(RU->seq + i + 1, RV->seq, sizeof(int) * RV->len); RU->len = i + 1 + RV->len;
            memcpy(RV->seq, b, sizeof(int) * lenT); RV->len = lenT;
            ls_update(S, ru); ls_update(S, rv); S->moves++; return 1;
        }
        g = arc_e(S, u, 0) + (N ? arc_f(S, N, !S->ori[N], Nv, arc_o(S, Nv)) : arc_e(S, 0, Nv)) - EU[i + 1] - EV[0]
            + ls_pen(S, RU->cum[i + 1]) + ls_pen(S, tailU + RV->load) - ls_pen(S, RU->load) - ls_pen(S, RV->load);
        if (g < -S->eps) {
            int *b = S->buf, lenT = RU->len - i - 1;
            ls_room(RV, RV->len + lenT);
            arc_flip(S, RU, i + 1, RU->len - 1);
            for (int q = 0; q < lenT; q++) b[q] = RU->seq[RU->len - 1 - q];
            memmove(RV->seq + lenT, RV->seq, sizeof(int) * RV->len); memcpy(RV->seq, b, sizeof(int) * lenT); RV->len += lenT;
            RU->len = i + 1;
            ls_update(S, ru); ls_update(S, rv); S->moves++; return 1;
        }
        return 0;
    }
    // swap u and v, each in its better orientation
    const int Pv = ls_city(RV, j - 1);
    if (!(ru == rv && (j == i - 1 || j == i + 1 || j == i))) {
        g = arc_ins(S, P, v, N, &o2) + arc_ins(S, Pv, u, Nv, &o) - EU[i] - EU[i + 1] - EV[j] - EV[j + 1];
        if (inter) g += ls_dpen2(S, RU->load, RV->load, du - dv);
        if (g < -S->eps) { S->ori[u] = o; S->ori[v] = o2; ls_swap_blocks(S, ru, i, 1, rv, j, 1); return 1; }
    }
    if (!inter) {   // 2-opt: the path strictly between u and v's successor edges reversed, its customers flipped
        const int a = i < j ? i : j, b = i < j ? j : i;
        if (b == a + 1) return 0;
        const int ca = RU->seq[a], cb = RU->seq[b], na = RU->seq[a + 1], nb = ls_city(RU, b + 1);
        g = arc_f(S, ca, S->ori[ca], cb, !S->ori[cb]) + arc_f(S, na, !S->ori[na], nb, arc_o(S, nb)) - EU[a + 1] - EU[b + 1];
        if (g < -S->eps) {
            arc_flip(S, RU, a + 1, b);
            for (int lo = a + 1, hi = b; lo < hi; lo++, hi--) { int t = RU->seq[lo]; RU->seq[lo] = RU->seq[hi]; RU->seq[hi] = t; }
            ls_update(S, ru); S->moves++; return 1;
        }
        return 0;
    }
    {   // 2-opt* across routes
        const int headU = RU->cum[i + 1], headV = RV->cum[j + 1], tailU = RU->load - headU, tailV = RV->load - headV;
        g = arc_e(S, u, Nv) + arc_e(S, v, N) - EU[i + 1] - EV[j + 1] + ls_pen(S, headU + tailV) + ls_pen(S, headV + tailU) - ls_pen(S, RU->load) - ls_pen(S, RV->load);
        if (g < -S->eps) {
            int *b = S->buf, lenTU = RU->len - i - 1, lenTV = RV->len - j - 1;
            ls_room(RU, i + 1 + lenTV); ls_room(RV, j + 1 + lenTU);
            memcpy(b, RU->seq + i + 1, sizeof(int) * lenTU);
            memcpy(RU->seq + i + 1, RV->seq + j + 1, sizeof(int) * lenTV); RU->len = i + 1 + lenTV;
            memcpy(RV->seq + j + 1, b, sizeof(int) * lenTU); RV->len = j + 1 + lenTU;
            ls_update(S, ru); ls_update(S, rv); S->moves++; return 1;
        }
        // u's head then v's head reversed; u's tail reversed then v's tail (the reversed parts flipped)
        g = arc_f(S, u, ou, v, !S->ori[v]) + (N ? arc_f(S, N, !S->ori[N], Nv, arc_o(S, Nv)) : arc_e(S, 0, Nv)) - EU[i + 1] - EV[j + 1]
            + ls_pen(S, headU + headV) + ls_pen(S, tailU + tailV) - ls_pen(S, RU->load) - ls_pen(S, RV->load);
        if (g < -S->eps) {
            arc_flip(S, RU, i + 1, RU->len - 1); arc_flip(S, RV, 0, j);
            int *b = S->buf, *b2 = S->buf + S->nc + 1, lenTU = RU->len - i - 1, lenHV = j + 1;
            ls_room(RU, i + 1 + lenHV); ls_room(RV, lenTU + RV->len - j - 1);
            for (int q = 0; q < lenTU; q++) b[q] = RU->seq[RU->len - 1 - q];
            for (int q = 0; q < lenHV; q++) b2[q] = RV->seq[j - q];
            memcpy(RU->seq + i + 1, b2, sizeof(int) * lenHV); RU->len = i + 1 + lenHV;
            memmove(RV->seq + lenTU, RV->seq + j + 1, sizeof(int) * (RV->len - j - 1)); memcpy(RV->seq, b, sizeof(int) * lenTU); RV->len = lenTU + (RV->len - j - 1);
            ls_update(S, ru); ls_update(S, rv); S->moves++; return 1;
        }
    }
    return 0;
}

// SWAP* with orientations: as ls_swapstar_pair_, each insertion in the customer's better orientation
static void arc_ins3(const LS *S, int u, const Route *R, Ins3 *I) {
    for (int q = 0; q < 3; q++) { I->p[q] = -2; I->c[q] = INFINITY; }
    int o;
    for (int p = -1; p < R->len; p++) {
        double c = arc_ins(S, ls_city(R, p), u, ls_city(R, p + 1), &o) - R->e[p + 1];
        if (c < I->c[2]) {
            int q = 2;
            while (q > 0 && c < I->c[q - 1]) { I->p[q] = I->p[q - 1]; I->c[q] = I->c[q - 1]; q--; }
            I->p[q] = p; I->c[q] = c;
        }
    }
}
static inline double arc_best_ins(const LS *S, int u, const Route *R, const Ins3 *I, int j, double dpn, int *pos) {
    double best = INFINITY;
    int o;
    for (int q = 0; q < 3; q++) if (I->p[q] != -2 && I->p[q] != j && I->p[q] != j - 1 && I->c[q] < best) { best = I->c[q]; *pos = I->p[q]; }
    const double inplace = arc_ins(S, ls_city(R, j - 1), u, ls_city(R, j + 1), &o) - dpn;
    if (inplace < best) { best = inplace; *pos = j - 1; }
    return best;
}
static void ls_ins3c(LS *S, int u, int r, Ins3 *I);
static int arc_swapstar_pair_(LS *S, int r1, int r2, Ins3 *I1, Ins3 *I2) {
    Route *A = &S->R[r1], *B = &S->R[r2];
    if (A->len == 0 || B->len == 0) return 0;
    for (int i = 0; i < A->len; i++) ls_ins3c(S, A->seq[i], r2, &I1[i]);
    for (int j = 0; j < B->len; j++) ls_ins3c(S, B->seq[j], r1, &I2[j]);
    double best = -S->eps, *remB = S->sw, *pnB = S->sw + S->nc + 1;
    int bi = -1, bj = -1, bpu = 0, bpv = 0, o;
    for (int j = 0; j < B->len; j++) { pnB[j] = arc_e(S, ls_city(B, j - 1), ls_city(B, j + 1)); remB[j] = B->e[j] + B->e[j + 1] - pnB[j]; }
    for (int i = 0; i < A->len; i++) {
        const int u = A->seq[i], Pu = ls_city(A, i - 1), Nu = ls_city(A, i + 1);
        const double pnA = arc_e(S, Pu, Nu), rem_u = A->e[i] + A->e[i + 1] - pnA;
        for (int j = 0; j < B->len; j++) {
            const int v = B->seq[j], Pv = ls_city(B, j - 1), Nv = ls_city(B, j + 1);
            const double pen = ls_pen(S, A->load - S->dem[u] + S->dem[v]) + ls_pen(S, B->load - S->dem[v] + S->dem[u]) - ls_pen(S, A->load) - ls_pen(S, B->load);
            const double inpl_u = arc_ins(S, Pv, u, Nv, &o) - pnB[j], inpl_v = arc_ins(S, Pu, v, Nu, &o) - pnA;
            const double bound = -rem_u - remB[j] + pen + (inpl_u < I1[i].c[0] ? inpl_u : I1[i].c[0]) + (inpl_v < I2[j].c[0] ? inpl_v : I2[j].c[0]);
            if (bound >= best) continue;
            int pu, pv;
            const double g = -rem_u - remB[j] + pen + arc_best_ins(S, u, B, &I1[i], j, pnB[j], &pu) + arc_best_ins(S, v, A, &I2[j], i, pnA, &pv);
            if (g < best) { best = g; bi = i; bj = j; bpu = pu; bpv = pv; }
        }
    }
    int reloc = 0;
    for (int i = 0; i < A->len; i++) {
        const int u = A->seq[i];
        const double g = arc_e(S, ls_city(A, i - 1), ls_city(A, i + 1)) - A->e[i] - A->e[i + 1] + I1[i].c[0]
                         + ls_pen(S, A->load - S->dem[u]) + ls_pen(S, B->load + S->dem[u]) - ls_pen(S, A->load) - ls_pen(S, B->load);
        if (g < best) { best = g; bi = i; bj = -1; bpu = I1[i].p[0]; reloc = 1; }
    }
    for (int j = 0; j < B->len; j++) {
        const int v = B->seq[j];
        const double g = pnB[j] - B->e[j] - B->e[j + 1] + I2[j].c[0]
                         + ls_pen(S, B->load - S->dem[v]) + ls_pen(S, A->load + S->dem[v]) - ls_pen(S, A->load) - ls_pen(S, B->load);
        if (g < best) { best = g; bj = j; bi = -1; bpv = I2[j].p[0]; reloc = 2; }
    }
    if (bi < 0 && bj < 0) return 0;
    // the orientations at the chosen places, read with the moved customers out (their neighbours' orientations stand)
    if (reloc == 1) { const int u = A->seq[bi]; arc_ins(S, ls_city(B, bpu), u, ls_city(B, bpu + 1), &S->ori[u]); ls_remove(A, bi, 1); ls_insert(B, bpu + 1, &u, 1); ls_update(S, r1); ls_update(S, r2); S->moves++; return 1; }
    if (reloc == 2) { const int v = B->seq[bj]; arc_ins(S, ls_city(A, bpv), v, ls_city(A, bpv + 1), &S->ori[v]); ls_remove(B, bj, 1); ls_insert(A, bpv + 1, &v, 1); ls_update(S, r1); ls_update(S, r2); S->moves++; return 1; }
    const int u = A->seq[bi], v = B->seq[bj];
    ls_remove(A, bi, 1); ls_remove(B, bj, 1);
    if (bpv >= bi) bpv--;
    if (bpu >= bj) bpu--;
    int ou, ov;
    arc_ins(S, ls_city(A, bpv), v, ls_city(A, bpv + 1), &ov); arc_ins(S, ls_city(B, bpu), u, ls_city(B, bpu + 1), &ou);
    S->ori[u] = ou; S->ori[v] = ov;
    ls_insert(A, bpv + 1, &v, 1); ls_insert(B, bpu + 1, &u, 1);
    ls_update(S, r1); ls_update(S, r2); S->moves++;
    return 1;
}

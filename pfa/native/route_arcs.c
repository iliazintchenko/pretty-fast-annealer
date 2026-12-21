// Customers with two orientations (included by route.c before the descent): a required edge of arc routing is a
// customer served one way or the other. The distance from a to b is then that from a's end to b's start: DA, the
// matrix over the oriented customers 2c + o (c 0 .. nc, the depot 0 its two rows alike, width 2 (nc + 1)). A route's
// sequence is the state; its orientations are each customer's current one (ori), the best for the sequence after the
// descent (arc_orient, Beullens' and Lacomme's split over the two orientations). Reversing a stretch flips each of its
// customers and leaves the stretch's own length unchanged (the shortest paths are symmetric), so the moves read only
// their new edges: relocate and swap put a moved customer in its better orientation, the pair relocate and the
// 2-opt moves flip what they reverse, and a customer may flip in place. Every move is O(1), as route.c's.
static inline double arc_d(const double *DA, int nc, int a, int oa, int b, int ob) { return DA[(long)(2 * a + oa) * (2 * nc + 2) + 2 * b + ob]; }
static inline int arc_o(const LS *S, int c) { return S->ori[c]; }   // the depot keeps its initial zero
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
    return choice_path(DA, 2L * (nc + 1), 2, seq, len, ori, back);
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

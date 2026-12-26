"""The spin kernel's noise against the exact law. A slice of the kernel (uhps_anneal_spin, as _Spins.walk calls it)
draws one Gumbel vector and reads it at a random offset each step, so the draws of successive steps share entries. The
ideal sampler draws fresh noise each step, p_j proportional to e^(-beta dE_j); at a fixed beta and without the tabu
its stationary law is known (pi(x) proportional to e^(-2 beta E(x)) Z(x), Z(x) the sum of the moves' weights), found
here by enumeration of every state. Every step flips one spin and a slice makes an even number of flips, so the
state at a slice's end keeps the start's parity: it is compared with pi on that half of the states.
Checks: the closed form is stationary (pi P = pi); calls of two flips, each read from noise used once (the first by
its argmax, the second from a vector of its own), reach pi. --gap: the production slices' gap from pi, without and with
the tabu (the README's Equilibrium). No data.
Usage: PYTHONPATH=. python3 tests/test_noise.py [--gap] (from the repository root)."""
import ctypes
import os
import sys

import numpy as np

import uhps
from uhps import anneal

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)), flush=True)
L = anneal._lib
W = anneal.W   # sweeps per slice: one noise vector serves W n steps


def instance(n, seed):
    """couplings N(0, 1) / sqrt(n), fields N(0, 1/4)"""
    r = np.random.default_rng(seed)
    J = np.triu(r.normal(size=(n, n)), 1) / np.sqrt(n)
    return np.ascontiguousarray(J + J.T), r.normal(size=n) * 0.5


def states(n):
    """every state, x of index i: spin j is -1 when bit j of i is set"""
    i = np.arange(2 ** n)
    return 1 - 2 * ((i[:, None] >> np.arange(n)) & 1)


class Exact:
    """the chain p(x -> x^j) proportional to e^(-beta dE_j(x)) on every state: its stationary law pi in closed form
    (checked stationary: pi P = pi), restricted to the states of even parity (an even number of spins at -1, those a
    walk from all +1 holds after an even number of flips; pi restricted there is stationary for two steps)"""

    def __init__(self, J, h):
        x = states(len(h))
        self.n, self.E = len(h), 0.5 * np.einsum("si,ij,sj->s", x, J, x) + x @ h
        self.dE = -2.0 * x * (h + x @ J)
        self.even = (x < 0).sum(axis=1) % 2 == 0

    def law(self, beta, check=True):
        a = -2.0 * beta * self.E + np.log(np.exp(-beta * self.dE).sum(axis=1))
        pi = np.exp(a - a.max())
        pi /= pi.sum()
        if check:
            w = np.exp(-beta * (self.dE - self.dE.min(axis=1, keepdims=True)))
            P = w / w.sum(axis=1, keepdims=True)
            i, nxt = np.arange(2 ** self.n), np.zeros_like(pi)
            for j in range(self.n):
                nxt[i ^ (1 << j)] += pi * P[:, j]
            assert np.abs(nxt - pi).sum() < 1e-12, "pi is not stationary"
        pi = np.where(self.even, pi, 0.0)
        return pi / pi.sum()

    def beta_of(self, mean, beta):
        """the beta at which pi's mean energy is mean (bisection; pi's mean energy falls as beta rises)"""
        lo, hi = beta / 16, beta * 16
        for _ in range(60):
            mid = (lo * hi) ** 0.5
            if self.law(mid, False) @ self.E > mean:
                lo = mid
            else:
                hi = mid
        return (lo * hi) ** 0.5


def walk(J, h, beta, calls, flips, seed, lam=0.0, tenure=0, once=False):
    """calls of the spin kernel at a fixed beta, flips each, every call as _Spins.walk makes a slice (a new noise
    vector, the first spin by its argmax), from all +1; once: the kernel gets a vector of its own, not the one the
    first spin's argmax read. Returns the state after each call, as an index."""
    n = len(h)
    rng = np.random.default_rng(seed)
    s = np.ones(n, dtype=np.float32)
    phi = 0.5 * (h + J @ s.astype(np.float64))
    energy = ctypes.c_double(0.5 * s @ J @ s + h @ s)
    bits, out = 1 << np.arange(n), np.empty(calls, dtype=np.int64)
    for k in range(calls):
        first_c, late_c, marks = ctypes.c_double(energy.value), ctypes.c_double(), np.zeros(4)
        s_first, s_late = s.copy(), np.empty(n, dtype=np.float32)
        noise_vec = -np.log(-np.log(rng.random(n)))
        kernel_vec = -np.log(-np.log(rng.random(n))) if once else noise_vec
        noise = np.concatenate((kernel_vec, kernel_vec)).astype(np.float32)
        first = int(np.argmax(4.0 * beta * s.astype(np.float64) * phi + noise_vec))
        L.uhps_anneal_spin(J, phi, s, noise, n, flips, beta, beta, first, ctypes.byref(energy), ctypes.byref(first_c),
                          s_first, ctypes.byref(late_c), s_late, marks, int(rng.integers(1, 2 ** 63)), lam, tenure,
                          0, 0.0)
        out[k] = bits[s < 0].sum()
    x = states(n)[out[-1]]
    assert abs(0.5 * x @ J @ x + h @ x - energy.value) < 1e-9, "the last state is not at the kernel's energy"
    return out


def gap(ex, J, h, beta, calls, flips, seed, lam=0.0, tenure=0, reps=4, full=True, once=False):
    """over reps independent walks, the states after each call: the occupancy's total variation from pi (pooled;
    full only, else nan), the mean energy's difference from pi's in pi's standard deviations (its standard error from
    the reps) and the beta at which pi has the walks' mean energy, over beta"""
    pi = ex.law(beta)
    sd = np.sqrt(pi @ ex.E ** 2 - (pi @ ex.E) ** 2)
    occ, means = np.zeros(2 ** ex.n), []
    for r in range(reps):
        o = np.bincount(walk(J, h, beta, calls, flips, seed + 7919 * r, lam, tenure, once), minlength=2 ** ex.n) / calls
        occ += o / reps
        means.append(o @ ex.E)
    m = np.mean(means)
    tv = 0.5 * np.abs(occ - pi).sum() if full else np.nan
    return tv, (m - pi @ ex.E) / sd, np.std(means, ddof=1) / np.sqrt(reps) / sd, ex.beta_of(m, beta) / beta


def tests():
    n = 6
    J, h = instance(n, 3)
    ex = Exact(J, h)
    beta = 1.0 / np.mean(np.abs(ex.dE))
    tv, de, se, rb = gap(ex, J, h, beta, 100000, 2, 11, once=True)
    assert tv < 0.02 and abs(de) < 5 * se + 2e-3, ("noise used once is off pi", tv, de, se, rb)
    print(f"noise used once vs pi: tv {tv:.4f}, mean energy {de:+.4f} sd (se {se:.4f}), beta {rb:.3f}: ok", flush=True)


def table():
    """the README's Equilibrium numbers: per n and beta (in units of one over the mean |dE| of a flip over all
    states), the gap from pi of noise used once (two flips a call), of production slices (W n flips) and of
    production slices with the default tabu (lambda 3, tenure n/4); occupancy total variation up to 12 spins"""
    calls = 50000
    print("n.inst beta|dE| | sampler: occupancy tv, mean energy - pi's in sd (se), beta at that mean / beta",
          flush=True)
    for n in (4, 8, 12, 16, 20):
        for inst in (1, 2):
            J, h = instance(n, 100 * n + inst)
            ex = Exact(J, h)
            scale = np.mean(np.abs(ex.dE))
            for bt in (0.5, 1.0, 2.0):
                beta = bt / scale
                row = [f"{n:2d}.{inst} {bt:3.1f}"]
                for name, flips, lam, ten, once in (("once", 2, 0.0, 0, True), ("prod", W * n, 0.0, 0, False),
                                                    ("tabu", W * n, 3.0, int(0.25 * n), False)):
                    tv, de, se, rb = gap(ex, J, h, beta, calls, flips, 1, lam, ten, full=n <= 12, once=once)
                    row.append(f"{name} {tv:.4f} {de:+.3f}({se:.3f}) {rb:.3f}")
                print(" | ".join(row), flush=True)


if __name__ == "__main__":
    tests()
    if "--gap" in sys.argv:
        table()

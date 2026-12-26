"""Measure counted steps per process CPU second for a dense spin solve, including setup."""
import numpy as np

import uhps

n = 1000
rng = np.random.default_rng(0)
couplings = np.triu(rng.normal(0, 1, (n, n)), 1)
couplings += couplings.T
fields = rng.normal(0, 1, n)

books = {}
uhps.ising(couplings, fields, num_steps=100 * n, seed=42, books=books)
record = books["record"]
rate = record["spent"] / record["cpu"]
print(f"{n} spins, {uhps.simd_path()}, {rate / 1e6:.2f} million steps per CPU second")

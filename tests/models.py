"""binary_program()'s inputs from files and generators, outside the library:
- read_mps(path): a pure-binary MPS model (plain or .gz) as (c, rows), minimised (an OBJSENSE MAX objective negated),
  read as Local-MIP 2.0.10 reads it: the rows in the ROWS order, the first N row the objective (other N rows ignored),
  zero coefficients dropped, one RHS set and one BOUNDS set (the first named). Every column must be binary: integer
  (inside INTORG markers) with bounds 0 and 1, or BV. A RANGES section with any entry, a column with other bounds and an
  unknown row or column raise ValueError.
- read_gap(path): an OR-Library GAP instance (m n; costs m x n; weights m x n; capacities m) as (c, rows): variable
  x_ij at j * m + i (job j on agent i), the n job rows ("=", 1) and then the m agent rows ("<=", capacity), the order
  of a 0-1 MPS written job by job.
- gap(rng, n, m, kind): a generated GAP of n jobs and m agents in the same layout, "D" (costs falling with the weight,
  capacities 0.8 of the mean load) or "E" (costs falling exponentially with the weight)."""
import gzip

import numpy as np


def read_mps(path):
    f = gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)
    rows, rindex, free, cols, vindex, terms, obj = [], {}, [], [], {}, [], None
    rhsname = bndname = None; sec = None; integer = False; maximise = False
    lo, up, kind, bv, touched = {}, {}, {}, set(), set()
    for line in f:
        if not line.strip() or line.startswith("*"):
            continue
        t = line.split()
        if not line[0].isspace():
            sec = t[0]
            if sec == "OBJSENSE" and len(t) > 1:
                maximise = t[1] in ("MAX", "MAXIMIZE")
            elif sec not in ("NAME", "ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA", "OBJSENSE"):
                raise ValueError(f"{path}: section {sec}")
            if sec == "COLUMNS":
                obj = free[0] if free else None
            continue
        if sec == "OBJSENSE":
            maximise = t[0] in ("MAX", "MAXIMIZE")
        elif sec == "ROWS":
            if t[0] == "N":
                free.append(t[1])
            elif t[0] in ("L", "G", "E"):
                rindex[t[1]] = len(rows); rows.append([[], [], {"L": "<=", "G": ">=", "E": "="}[t[0]], 0.0])
            else:
                raise ValueError(f"{path}: row type {t[0]}")
        elif sec == "COLUMNS":
            if len(t) >= 3 and t[1] == "'MARKER'":
                integer = t[2] == "'INTORG'"
                continue
            if t[0] not in vindex:
                vindex[t[0]] = len(cols); cols.append(t[0]); kind[t[0]] = integer; terms.append(0.0)
            v = vindex[t[0]]
            for p in range(1, len(t) - 1, 2):
                name, co = t[p], float(t[p + 1])
                if name in free[1:] or co == 0.0 or abs(co) < 1e-9:
                    continue
                if name == obj:
                    terms[v] = co
                elif name in rindex:
                    rows[rindex[name]][0].append(v); rows[rindex[name]][1].append(co)
                else:
                    raise ValueError(f"{path}: unknown row {name}")
        elif sec == "RHS":
            rhsname = rhsname or t[0]
            if t[0] != rhsname:
                continue
            for p in range(1, len(t) - 1, 2):
                if t[p] in rindex:
                    rows[rindex[t[p]]][3] = float(t[p + 1])
        elif sec == "RANGES":
            raise ValueError(f"{path}: a RANGES entry ({' '.join(t)}): ranges are outside binary_program()")
        elif sec == "BOUNDS":
            bndname = bndname or t[1]
            if t[1] != bndname:
                continue
            if t[2] not in vindex:
                raise ValueError(f"{path}: a bound on an unknown column {t[2]}")
            val = float(t[3]) if len(t) > 3 else 0.0
            if t[0] == "BV":
                bv.add(t[2]); lo[t[2]], up[t[2]] = 0.0, 1.0
            elif t[0] in ("UP", "LO"):
                touched.add(t[2]); (up if t[0] == "UP" else lo)[t[2]] = val
            else:
                raise ValueError(f"{path}: bound type {t[0]}")
    for name in cols:   # Local-MIP's binary columns: BV; integer without bounds (0 and 1); integer with bounds 0 and 1
        ok = name in bv or kind[name] and (name not in touched or (lo.get(name, 0.0), up.get(name, np.inf)) == (0.0, 1.0))
        if not ok:
            raise ValueError(f"{path}: column {name} is not binary")
    c = -np.array(terms) if maximise else np.array(terms)
    return c, [tuple(r) for r in rows]


def read_gap(path):
    v = [int(t) for t in open(path).read().split()]
    m, n = v[0], v[1]
    c = np.array(v[2:2 + m * n]).reshape(m, n); a = np.array(v[2 + m * n:2 + 2 * m * n]).reshape(m, n); b = v[2 + 2 * m * n:2 + 2 * m * n + m]
    assert len(b) == m
    return layout(c, a, b)


def layout(c, a, b):
    """costs and weights m x n, capacities m, as (c, rows): x_ij at j * m + i, the job rows, then the agent rows"""
    m, n = c.shape
    rows = [(list(range(j * m, j * m + m)), [1] * m, "=", 1) for j in range(n)]
    rows += [(list(range(i, n * m, m)), [int(a[i, j]) for j in range(n)], "<=", int(b[i])) for i in range(m)]
    return np.array([int(c[i, j]) for j in range(n) for i in range(m)]), rows


def gap(rng, n, m, kind="D"):
    """Chu and Beasley's types: D, weights 1-100 and costs 111 - weight + U[-10, 10]; E, weights 1 - 10 ln U and costs
    1000 / weight - 10 U; capacities 0.8 of the mean load, at least the heaviest job"""
    if kind == "D":
        a = rng.integers(1, 101, (m, n)); c = 111 - a + rng.integers(-10, 11, (m, n))
    else:
        a = (1 - 10 * np.log(rng.uniform(1e-9, 1, (m, n)))).astype(int); c = (1000 / a - 10 * rng.uniform(0, 1, (m, n))).astype(int)
    b = np.maximum((0.8 * a.sum(axis=1) / m).astype(int), a.max(axis=1))
    return layout(c, a, b)

"""PSPLIB's .sm files as project()'s arguments (from schedule/r27/rcpsp.py's read_sm: the same parse, the arrays as the
entry point takes them), and the best-known table. Activities numbered from 0, the file's dummies kept."""
import re

import numpy as np


def read_sm(path):
    txt = open(path).read()
    n = int(re.search(r"jobs \(incl. supersource/sink \):\s*(\d+)", txt).group(1))
    K = int(re.search(r"- renewable\s*:\s*(\d+)", txt).group(1))
    prec = txt.split("PRECEDENCE RELATIONS:")[1].split("****")[0].strip().splitlines()[1:]
    succ = [[] for _ in range(n)]
    for line in prec:
        v = list(map(int, line.split()))
        succ[v[0] - 1] = [x - 1 for x in v[3:3 + v[2]]]
    req_lines = txt.split("REQUESTS/DURATIONS:")[1].split("****")[0].strip().splitlines()[2:]
    dur = np.zeros(n, np.int64); req = np.zeros((n, K), np.int64)
    for line in req_lines:
        v = list(map(int, line.split()))
        dur[v[0] - 1] = v[2]; req[v[0] - 1] = v[3:3 + K]
    cap = np.array(list(map(int, txt.split("RESOURCEAVAILABILITIES:")[1].strip().splitlines()[1].split())), np.int64)
    return dur, req, cap, succ


def table(path):
    out = {}
    for line in open(path):
        v = line.split()
        if len(v) >= 3 and v[0].isdigit() and v[1].isdigit():
            out[(int(v[0]), int(v[1]))] = int(v[2])
    return out


def check(dur, req, cap, succ, start):
    """an independent check of a schedule in the caller's labels: every arc, every resource at every time; the makespan"""
    n = len(dur)
    for a in range(n):
        for b in succ[a]:
            assert start[b] >= start[a] + dur[a], ("precedence", a, b)
    T = int(max(start[a] + dur[a] for a in range(n)))
    use = np.zeros((T + 1, len(cap)), np.int64)
    for a in range(n):
        use[start[a]:start[a] + dur[a]] += req[a]
    assert (use <= cap).all(), "resources"
    return T

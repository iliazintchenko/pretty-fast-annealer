"""The one loop (_drive) with two Python moves (A lowers the energy, B never does): the hand-over, the stall, the shares,
A alone equal to its pulls in a row, the yield's evidence and the lead. No data. Usage: PYTHONPATH=. python tests/test_drive.py"""
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import uhps
import uhps.anneal as A
from uhps._anneal.bindings import _lib
from uhps._anneal.drive import _Move, _loop, _refused
from uhps._anneal.loop import _Phase, _Split, _clocked, _drive, _end, _resume, _tree_move
from uhps._anneal.run import _walk_over, _walks_until

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def callback_errors():
    def fail():
        raise RuntimeError("failed poll")

    def go(e, x, rng):
        return e, x, 1

    with np.testing.assert_raises_regex(RuntimeError, "failed poll"):
        _drive((1., 1, 0), [_Move(go)], 2, None, end=fail)
    with np.testing.assert_raises_regex(RuntimeError, "failed poll"):
        _drive((1., 1, 0), [_Move(go, own=fail)], 2, None, lanes=lambda k: [])
    with np.testing.assert_raises_regex(RuntimeError, "failed poll"):
        _drive((1., 1, 0), [_Move(go, done=fail)], 2, None)


def finished_moves():
    @_clocked
    def solve(lanes, num_steps=10, cpu_limit=0.):
        def move(polls):
            return _Move(lambda e, x, rng: (e, x, 1), own=lambda: 1, done=iter(polls).__next__)

        # A completed slot must never be polled again, even to identify the reason for stopping.
        _drive((1, 1, 0), [move([True]), move([False, True])], num_steps, None, lanes=lanes)

    for lanes in (None, lambda k: []):
        books = {}
        solve(lanes, num_steps=10, books=books)
        record = books["record"]
        assert record["why"] == "done" and record["spent"] == 3, record


def stop_record():
    # Read exactly one event, just as a routing entry point would on its final slice.
    @_clocked(stop=True)
    def route(num_steps=10, cpu_limit=0.):
        return _end(0, 0)()

    events = iter([True, False])
    books = {}
    assert route(num_steps=10, stop=events.__next__, books=books)
    assert books["record"]["why"] == "stop" and list(events) == [False], books


def reused_books():
    # The greedy solution is already maximum. No walk reports a work count.
    books = {"spent": 1000}
    uhps.kplex([(0, 1), (1, 2), (2, 0)], 1, num_steps=100, books=books)
    assert "spent" not in books and books["record"]["spent"] is None and books["record"]["why"] == "done", books


def phases():
    assert _Phase(10, 4, 7).part(0).deadline == 7
    split = _Split(.75, opening=1)
    calls = []
    def take(left):
        calls.append(left)
        return min(left, 6)
    assert split.run(8, take, take) == 8 and calls == [6, 2]
    assert split.run(8, lambda n: n + 3, take, carry=True) == 8 and calls[-1] == 3
    assert split.run(8, take, take, carry=True) == 8 and calls[-2:] == [8, 2] and split.debt == 1
    # Work after publication counts at once. The new incumbent is visible on the next pull.
    move = _resume(lambda rng, left: 1, lambda: calls[-1], after=lambda used, left: take(left))
    assert move.go(9, None, None, 2) == (2, None, 2)
    assert move.go(2, None, None, 1) == (1, None, 1)


phases()
callback_errors()
finished_moves()
print("finished moves retired once, with and without lanes")
stop_record()
reused_books()
print("callback exceptions propagated, stop and work recorded from this solve alone")


class World:
    def __init__(self):
        self.work_a = 0; self.calls = 0; self.declined = 0; self.taken = 0; self.b_slices = 0; self.b_after_fall = 0; self.fell = False

    def a_go(self, e, x, rng, left):
        w = max(1, left)
        drop = (self.work_a + w) // 100 - self.work_a // 100
        self.work_a += w
        if drop > 0 and e > 0:
            self.fell = True
        return max(0, e - drop), x, w

    def b_go(self, e, x, rng, left):
        self.b_slices += 1
        self.b_after_fall += self.fell
        self.fell = False
        return e, x, max(1, left)

    def b_take(self, e, x, rng):
        self.calls += 1
        if self.declined < 2:
            self.declined += 1
            return False, 0
        self.taken += 1
        return True, 5

    def b_stalled(self):
        return True


W = World()
books = {}
e, _ = _drive((10000.0, None, 0), [_Move(W.a_go, cut=True), _Move(W.b_go, cut=True, take=W.b_take, stalled=W.b_stalled)],
                4000, None, unit=10.0, books=books)
a, b = books["moves"]
print(f"two moves, budget 4000, cycle 40: energy 10000 -> {e:.0f}, work {books['spent']}")
print(f"  A: work {a['work']:.0f}, slices {a['slices']:.0f}, share {a['share']:.3f}")
print(f"  B: work {b['work']:.0f}, slices {b['slices']:.0f}, turns passed over {b['passed_over']:.0f}, takes in the books {b['takes']:.0f}, share {b['share']:.3f}")
print(f"  B's take called {W.calls} times: declined {W.declined}, taken {W.taken}; B's slices {W.b_slices}, of them after a fall {W.b_after_fall}, at the end of a wait {W.b_slices - 1 - W.b_after_fall}")
ok1 = W.declined == 2 and W.calls == W.declined + W.taken and b["takes"] == W.taken and W.taken >= 1
# every slice but the first follows a fall of the best, or ends one of B's waits, which double at each return that
# brings nothing (loop.c): at most log2(4000 / 5) < 10 of those
ok2 = b["passed_over"] > 0 and W.b_slices - 1 - W.b_after_fall <= 10
ok3 = abs(b["share"] - 0.125) < 1e-12 and abs(a["share"] - 0.875) < 1e-12
print(f"1. the hand-over: {'holds' if ok1 else 'FAILS'}")
print(f"2. the stall: {'holds' if ok2 else 'FAILS'}")
print(f"3. the shares: {'holds' if ok3 else 'FAILS'}")

V = World()
books1 = {}
e1, _ = _drive((10000.0, None, 0), [_Move(V.a_go, cut=True)], 4000, None, unit=10.0, books=books1)
R = World(); er, spent = 10000.0, 0
while spent < 4000:
    er, _, w = R.a_go(er, None, None, 40)
    spent += w
ok4 = e1 == er and books1["spent"] == spent
print(f"4. one move: _drive {e1:.0f} at {books1['spent']}, pulls in a row {er:.0f} at {spent}: {'holds' if ok4 else 'FAILS'}")


def alternate(evidence):   # whole pulls: A lowers the best on every third, B never; B's slices before A's fourth fall
    seq = []

    def a(e, x, rng):
        seq.append("a")
        return (e - 1 if seq.count("a") % 3 == 0 else e), x, 1

    def b(e, x, rng):
        seq.append("b")
        return e, x, 1
    _drive((100.0, None, 0), [_Move(a, evidence=evidence), _Move(b, evidence=evidence)], 200, None)
    cut = [i for i, m in enumerate(seq) if m == "a"][11]   # A's twelfth pull, its fourth fall
    return seq[:cut].count("b")


y1, y4 = alternate(1), alternate(4)
ok5 = y4 == 11 and y1 < y4   # evidence 4: B asked each cycle until A's fourth fall; evidence 1: B sits out from A's first
print(f"5. the yield's evidence: B's slices before A's fourth fall {y1} (evidence 1), {y4} (evidence 4): {'holds' if ok5 else 'FAILS'}")


def lead(flag):   # routes first (1000 a route): A (the restarts) lowers the length on every pull and drops a route on its
    seq = []      # second; B (elimination, the lead) drops a route on every second pull up to its tenth, nothing else

    def a(e, x, rng):
        seq.append("a")
        return e - (1000 if seq.count("a") == 2 else 1), x, 1

    def b(e, x, rng):
        seq.append("b")
        return e - (1000 if seq.count("b") in (2, 4, 6, 8, 10) else 0), x, 1
    lv = lambda e: e // 1000
    _drive((100500.0, None, 0), [_Move(a, evidence=8, level=lv), _Move(b, evidence=8, level=lv, lead=flag)], 60, None)
    return seq[10:40].count("b"), "a" in seq[-6:]


(lb, la), (nb, na) = lead(True), lead(False)
ok6 = lb >= 25 and la and nb <= 16   # B holds the run while its routes pay, then A has turns again; no lead: turns
print(f"6. the lead: B's slices in the 30 from the tenth {lb} (lead), {nb} (none); A has turns once the lead ends: {la}: {'holds' if ok6 else 'FAILS'}")


# 7. the LP tree as a move (_tree_move): a slice whose last LP solve reaches a leaf reports it; the root's LP is that
# leaf (cost 5), each solve one unit of LP work, the slice one unit, then the search is not resumed (the run ended)
for dives in (None, __import__("numpy").random.default_rng(1)):
    lp = [0]

    def node(path):
        lp[0] += 1
        return (5.0, [], (5.0, "leaf")) if not path else None
    if dives is not None:
        node.dive_from = 0   # the random dives from the root (_lp_dives) at once
    mv = _tree_move(node, lambda b: b, lambda: lp[0], 1.0, [float("inf")], draw=dives)
    e, x, w = mv.go(9.0, "start", None, 1)
    ok7 = lp[0] == 1 and (e, x) == (5.0, "leaf")
    print(f"7. LP tree, {'dives' if dives is not None else 'passes'}: after one solve the slice reports {(e, x)}: "
          f"{'holds' if ok7 else 'FAILS'}")
    assert ok7, "the leaf of the slice's last solve was not reported"

assert ok1 and ok2 and ok3 and ok4 and ok5 and ok6, "a check failed"


def thread_limits():
    with ThreadPoolExecutor(1) as other:
        with _walks_until(1e-12):
            with _walks_until(0):
                assert _walk_over()
                expired = other.submit(_walk_over).result()
        refused = _refused()
        other.submit(_loop, _lib.uhps_cap_refuse).result()
        # Another thread sets its yield between this thread's setting and loop entry.
        set_yield = _lib.uhps_loop_yield

        def overlap(y):
            set_yield(y)
            other.submit(set_yield, 0).result()

        with patch.object(_lib, "uhps_loop_yield", overlap):
            turns = alternate(1)
        observed = expired, _refused() - refused, turns
        assert observed == (False, 0, y1), observed


thread_limits()
print("walk deadline, refusal counter and yield isolated across threads")

for slots in (32, 0):
    with patch.object(A, "LOOP_TABLE", slots), np.testing.assert_raises_regex(ValueError, "slots"):
        _drive((1., None, 0), [_Move(W.a_go, cut=True, own=lambda: 1.)], 1, None, lanes=lambda k: [])
print("invalid move table sizes refused before native entry")
print("ok: every test passed")

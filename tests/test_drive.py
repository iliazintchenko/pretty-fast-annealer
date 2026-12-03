"""The one loop (_drive) with two Python moves: seconds, no data.
Usage: PYTHONPATH=. python tests/test_drive.py   (from the repository root)
The world: an energy that A lowers by one every 100 units of work it is given (one cycle in three or so) (A can be cut: it works what the slice
gives it) and B never lowers. B's hand-over declines its first two offers and takes the rest (5 units each); B says it
is stalled after every slice. A third test runs A alone and compares it with its pulls in a row.
What must hold:
  1. the hand-over: B's take is called once more after each decline (the offer stands), the books count only the
     offers it took, and every take after the first two is taken;
  2. the stall: B, stalled after each slice, sits out the turns in which the best has not fallen since, and is back
     after A lowers it or when its wait (doubling at each return) ends: its turns passed over are counted, and its
     slices that follow no fall are at most the doublings that fit in the budget;
  3. the shares: B, which never lowers the best, has the floor (1 / 8) at the end, and A the rest;
  4. one move: A alone under _drive ends where its pulls in a row end, with the same work."""
import os

import pfa
import pfa.anneal as A

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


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
e, _ = A._drive((10000.0, None, 0), [A._Move(W.a_go, cut=True), A._Move(W.b_go, cut=True, take=W.b_take, stalled=W.b_stalled)],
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
e1, _ = A._drive((10000.0, None, 0), [A._Move(V.a_go, cut=True)], 4000, None, unit=10.0, books=books1)
R = World(); er, spent = 10000.0, 0
while spent < 4000:
    er, _, w = R.a_go(er, None, None, 40)
    spent += w
ok4 = e1 == er and books1["spent"] == spent
print(f"4. one move: _drive {e1:.0f} at {books1['spent']}, pulls in a row {er:.0f} at {spent}: {'holds' if ok4 else 'FAILS'}")
assert ok1 and ok2 and ok3 and ok4, "a check failed"
print("ok: every test passed")

"""The depot deadline includes service and the trip home, even at a large clock offset."""
import uhps


B = 2**54


def solve(due, **kw):
    return uhps.route([[0, 0]] + [[4, 0]] * 3, [0, 1, 1, 1], 3,
                     windows=[[B - 4, due, 0]] + [[B, B + 12, 3]] * 3, num_steps=1, **kw)


routes = solve(B + 12)
assert sorted(c for r in routes for c in r) == [1, 2, 3]
assert len(routes) == 2 and all(B + 3 * len(r) + 4 <= B + 12 for r in routes), routes
# The two deadlines round to the same double. Returning exactly at closing time is feasible.
assert len(solve(B + 13)) == 1
assert len(solve(B + 12, pickups=[0, 1, 1, 1])) == 2
try:
    solve(B + 6)
except RuntimeError as e:
    assert "no routes" in str(e)
else:
    raise AssertionError("Even one customer requires a return at B + 7")
print("depot deadline kept", routes)

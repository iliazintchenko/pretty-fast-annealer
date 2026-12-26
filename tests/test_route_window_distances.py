"""Replay the legs of a time window route before rounding away the depot offset."""
import uhps


t = 2**54
points = [[t, 0]] + [[t + 1, 0]] * 3
for rounding in (None, "nint", "ceil", "floor"):
    try:
        uhps.route(points, [0, 1, 1, 1], 3, windows=[[0, 1, 0]] * 4, rounding=rounding, num_steps=1)
    except RuntimeError as error:
        assert "no routes" in str(error)
    else:
        raise AssertionError("a two-unit round trip missed the depot deadline")

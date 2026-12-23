"""Positive overtime excludes a route even on very short shifts."""
import pfa


points, demands = [[0, 0]] * 4, [0, 1, 1, 1]
u = 2**-32
service = [0, u, u, u]
accepted = {}
for solve in (pfa.mdvrp, pfa.mtvrp):
    args = (3, 1, 1) if solve is pfa.mdvrp else (3, 1)
    for duration in (u, 3 * u):
        try:
            answer = solve(points, demands, *args, duration=duration, service=service, num_steps=1)
        except RuntimeError:
            if duration == 3 * u:
                raise
        else:
            if duration < 3 * u:
                accepted[solve.__name__] = answer
assert not accepted, accepted

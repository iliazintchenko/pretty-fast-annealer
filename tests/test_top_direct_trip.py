"""Even an empty team route has to reach the finish by the deadline."""
import uhps

points = [[0, 0], [5, 0], [10, 0]]
for limit, ready, feasible in [(9, 0, False), (10, 0, True), (11, 2, False), (12, 2, True)]:
    options = dict(windows=[[ready, limit]] * 3) if ready else {}
    for budget in (dict(num_steps=1000), dict(cpu_limit=1e-15)):
        books = {}
        score, routes = uhps.top(points, [0, 1, 0], 1, limit, end=2, books=books, **options, **budget)
        assert books["record"]["feasible"] == feasible, (limit, ready, books)
        if not feasible or "cpu_limit" in budget:
            assert (score, routes) == (0, [[]])

"""Both labs are full. An exchange frees both students' seats together."""
import uhps


times = [[(1, 1, s, 1, 0)] for s in (0, 1, 2, 2, 0, 1, 3, 3)]
cost, _, _, sections = uhps.courses(
    1, 1, [1] * 4, times, [[]] * 8, [[0]], [[]], [],
    [[[[0, 1], [2, 3]]], [[[4, 5], [6, 7]]]], [-1, -1, 0, 1, -1, -1, 4, 5],
    [2, 1, 1, 1] * 2, [[0, 1]] * 2, num_steps=100_000)
assert cost == 0 and sorted(map(tuple, sections)) == [(0, 2, 5, 7), (1, 3, 4, 6)], (cost, sections)

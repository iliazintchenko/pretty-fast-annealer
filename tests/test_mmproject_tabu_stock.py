"""Changing an activity back can be the only way to finish a stock repair."""
import uhps


use = [[[5, 0], [0, 8]], [[4, 0], [0, 5]], [[4, 0], [0, 5]], [[4, 0]]]
for seed in range(1, 5):
    mk, starts, modes = uhps.mmproject([[1] * len(c) for c in use], [[[0]] * len(c) for c in use],
                                      use, [1], [10, 10], [[]] * 4, num_steps=1, seed=seed)
    assert mk == 1 and not starts.any() and modes.tolist() == [0, 1, 1, 0]
    print("seed", seed, "makespan", mk, "modes", modes)

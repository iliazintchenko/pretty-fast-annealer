"""Choose four parcel lockers. Run from the built checkout with python3 -m examples.lockers."""
import numpy as np

import uhps


def data():
    # City blocks on a grid. Each extra block adds one minute to a walk.
    rng = np.random.default_rng(413)
    points = rng.choice(40 * 30, 18 + 90, replace=False)
    xy = np.column_stack(divmod(points, 30))
    sites, homes = xy[:18], xy[18:]
    walks = np.abs(sites[:, None] - homes).sum(axis=2)
    visits = rng.integers(1, 8, size=len(homes))
    return walks * visits, 4  # one-way minutes per week, one row per candidate


def assignments(costs, p, result):
    minutes, mask = result
    assert mask.shape == (len(costs),) and np.isin(mask, [0, 1]).all()
    sites = np.flatnonzero(mask)
    assert len(sites) == p
    user_site = sites[costs[sites].argmin(axis=0)]
    assert costs[user_site, np.arange(len(user_site))].sum() == minutes
    return user_site


if __name__ == "__main__":
    costs, p = data()
    books = {}
    result = uhps.pmedian(costs, p, num_steps=500_000, seed=42, books=books)
    users = assignments(costs, p, result)
    print(result[0], "one-way walking minutes per week")
    for i in np.flatnonzero(result[1]):
        print("Site", i, "serves", (users == i).sum(), "households")
    record = books["record"]
    print(record["status"], "stopped on", record["why"])

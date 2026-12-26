"""Moving zero-time jobs between machines must terminate even without a deadline."""
import signal

import uhps

signal.alarm(30)   # a run that cycles is ended by SIGALRM's default action, even inside native code
p = [[0, 0, 1], [1, 0, 0]]
for limit in (0.01, 0.):
    mk, machines = uhps.rcmax(p, num_steps=1, cpu_limit=limit)
    jobs = [(j, i) for i, seq in enumerate(machines) for j in seq]
    assert sorted(j for j, i in jobs) == [0, 1]
    assert mk == 0 and all(p[j][i] == 0 for j, i in jobs)
    print("cpu_limit", limit, "makespan", mk)
signal.alarm(0)

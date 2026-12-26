"""Relocating a distant customer must not cycle when its links cancel."""
import signal

import uhps

signal.alarm(30)   # a run that cycles is ended by SIGALRM's default action, even inside native code
routes = uhps.mdvrp([[0, 0], [2**26, 0], [0, 2**-28], [0, -2**-28]],
                    [0, 1, 1, 1], 3, depots=1, fleet=1, num_steps=1)
signal.alarm(0)
assert len(routes) == 1 and routes[0][0] == 0 and sorted(routes[0][1]) == [1, 2, 3], routes
print("mdvrp returned", routes)

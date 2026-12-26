"""A capacity beyond C int range must still admit one whole delivery."""
import signal

import uhps

# The native delivery loop precedes deadline polling: a loop that never ends is ended by SIGALRM's default action.
signal.alarm(30)
for capacity in (2**32, 2**31, 2**80):
    routes = uhps.sdvrp([[0, 0], [1, 0]], [0, 1], capacity=capacity, num_steps=1)
    assert routes == [[(1, 1)]], routes
signal.alarm(0)
print("one delivery for every oversized capacity")

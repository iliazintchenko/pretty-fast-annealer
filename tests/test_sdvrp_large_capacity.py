"""A capacity beyond C int range must still admit one whole delivery."""
import subprocess
import sys


# Bound a regression in the native delivery loop, which precedes deadline polling.
subprocess.run([sys.executable, "-c", """
import uhps
for capacity in (2**32, 2**31, 2**80):
    routes = uhps.sdvrp([[0, 0], [1, 0]], [0, 1], capacity=capacity, num_steps=1)
    assert routes == [[(1, 1)]], routes
print("one delivery for every oversized capacity")
"""], timeout=5, check=True)

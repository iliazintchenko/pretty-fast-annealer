"""Rounding the customers onto the depot's x coordinate would hide overtime."""
import uhps


T = 2**57
try:
    uhps.mtvrp([[T, 0], [T+8, 1], [T+8, 2], [T+8, 3]], [0, 1, 1, 1], 3, 1, 12, num_steps=1)
    raise AssertionError("accepted an impossible round trip")
except ValueError:
    pass

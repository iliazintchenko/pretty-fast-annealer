"""Two jobs can both attain their shortest serial duration on disjoint machine sets."""
import uhps


jobs = [[[(k, 1), (k + 30, 1)]] * 32 for k in range(2)]
b = {}
mk, orders = uhps.fjsp(jobs, num_steps=3, books=b)
assert mk == 32 and sum(map(len, orders)) == 64
assert b["iterations"] == 0 and b["restarts"] == 1, b
assert b["record"]["status"] == "proven_optimal"

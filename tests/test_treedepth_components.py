"""An exact component stops both its own walk and a lift that attains the same depth."""
import uhps


cycle = [(i, (i + 1) % 5) for i in range(5)]
b, lifted = {}, {}
depth, parent = uhps.treedepth(5, cycle, num_steps=1_000_000, books=b)
assert depth == 4 and b["walks"][0]["kicks"] == 0
root = parent.tolist().index(-1)
edges = cycle + [(root, i) for i in range(5, 15)]
depth, _ = uhps.treedepth(15, edges, num_steps=1_000_000, books=lifted)
assert depth == 4 and lifted["walks"][0]["kicks"] == 0
assert lifted["record"]["spent"] == lifted["spent"] == b["spent"] + lifted["walks"][0]["work"]
print("exact kernel counted once", lifted["spent"])

"""Count extensions only between free vertices with compatible labels."""
import uhps


labels = [0, 1, 2]
size, f = uhps.mcs(3, [(0, 1)], 3, [(0, 2)], labels1=labels, labels2=labels, num_steps=165)
assert size == 2 and f.tolist() == [-1, 1, 2], (size, f)
print("label-compatible extensions", size, f)

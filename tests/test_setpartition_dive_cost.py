"""The dive incumbent retains every bit of an integer partition cost."""
import pfa


price = 2**53 + 1
books = {}
cost, x = pfa.setpartition([[0]], costs=[price], num_steps=1, books=books)
assert books["dive"] == cost == price and x.tolist() == [1], (cost, x, books)
print("partition cost", cost)

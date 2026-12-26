"""Only the backward pass fits the lags within the decoder's retry limit."""
import uhps

lags = [(i, i+1, 1) for i in range(10)] + [(i, i-1, -1) for i in range(2, 11, 2)]
mk, st = uhps.lagproject([3]*11, [[1], [0]]*5 + [[1]], [1], lags, num_steps=4)
assert mk == 18 and st.tolist() == [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15]

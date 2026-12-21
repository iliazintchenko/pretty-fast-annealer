"""A Kempe chain needs a second period in both the ordinary and timed walks."""
from unittest.mock import patch

import pfa

lib = pfa.anneal._lib
new = lib.pfa_ex_new


def one_period(*args):
    kempe = args[-2]
    assert kempe == 0, kempe
    return new(*args)


with patch.object(lib, "pfa_ex_new", one_period), patch.object(lib, "pfa_ex_kwork", wraps=lib.pfa_ex_kwork) as adapt, \
     patch.object(pfa.anneal, "EX_PROBE", 1000), patch.object(pfa.anneal, "EX_MANY", float("inf")):
    for limit in (0, 1):
        cost, period, room = pfa.exams([[0]], [60], [0], [60], [1], period_penalties=[1],
                                       num_steps=100000, cpu_limit=limit)
        assert cost == 1 and period.tolist() == room.tolist() == [0]
    assert adapt.call_count == 1 and adapt.call_args.args[1] == 0
print("one period: no Kempe draws, penalty 1 in both walks")

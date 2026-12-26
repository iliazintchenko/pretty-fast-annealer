"""Checks shared by the tests of the budget contract (num_steps, cpu_limit, target). Importing it runs nothing.
- cpu_within(spent, limit, full=True): a call given cpu_limit=limit took spent seconds of process CPU, at most the
  limit plus 2 % and 5 ms (the clock is read between steps, and the call returns after the last one); with full (the
  call had work for longer than the limit), at least 95 % of the limit."""


def cpu_within(spent, limit, full=True):
    assert spent <= 1.02 * limit + .005, (spent, limit)
    assert not full or spent >= .95 * limit, (spent, limit)

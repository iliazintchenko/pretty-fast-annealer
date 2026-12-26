"""HiGHS sessions for the column-generation masters (bin packing's relax-and-fix, the path cover of routes with
backhauls): a model with its options set, and a run within a process-time end. Loaded with the library, not inside a
call's CPU limit."""
import time

from scipy.optimize._highspy._core import _Highs, HighsStatus


def _highs_model(**options):
    """An empty HiGHS model with these options set."""
    h = _Highs()
    for k, v in options.items():
        h.setOptionValue(k, v)
    return h


def _highs_run(h, end):
    """h solved within the process time end (None or 0: no limit; HiGHS's time limit is on its run clock, summed over
    its runs). Returns its model status as a string, None when no time was left to begin. A run refused by HiGHS's
    process-wide scheduler (an earlier LP may have started it with more threads) is run again on it, serially."""
    if end:
        left = end - time.process_time()
        if left <= 0:
            return None
        h.setOptionValue("time_limit", h.getRunTime() + left)
    if h.run() == HighsStatus.kError:
        h.setOptionValue("threads", 0)
        h.setOptionValue("parallel", "off")
        h.run()
    return h.modelStatusToString(h.getModelStatus())

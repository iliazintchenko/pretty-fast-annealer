"""Decision walks keep the last feasible state across ties, skipped targets and slice boundaries."""
import numpy as np

from uhps._anneal.drive import _decision_search
from uhps._anneal.bindings import _lib
from uhps._anneal.location import _rank_rows


saved = np.array([1, 2], dtype=np.int32)
candidate = np.empty_like(saved)
targets = []


def attempt(target, until):
    targets.append(target)
    if len(targets) == 1:
        candidate[:] = [3, 4]
        return 5
    candidate[:] = [5, 6]
    if len(targets) == 2:
        return 5   # tie
    return None


assert _decision_search(9, 0, saved, candidate, 20, attempt) == 5
assert targets == [8, 4, 4] and saved.tolist() == [3, 4]
assert _decision_search(5, 5, saved, candidate, 20, attempt) == 5
assert len(targets) == 3


def failed(target, until):
    raise ArithmeticError


with np.testing.assert_raises(ArithmeticError):
    _decision_search(5, 0, saved, candidate, 20, failed)

# A cover's radius and its copy fit, but the incidence at the next radius does not.
# A fresh cap must finish the rebuild without charging for a second copy.
lib = _lib
a = np.array([[3, 3, 3], [0, 8, 8], [9, 0, 1], [9, 2, 0]], dtype=np.int32)
users, facilities = _rank_rows(a.T).ravel(), _rank_rows(a).ravel()
h = lib.uhps_pcen_new(4, 3, a.ravel(), users, facilities, 1, 0, 0)
outer = lib.uhps_cap_get(), lib.uhps_cap_bare()
books = np.empty(6, dtype=np.int64)
try:
    assert lib.uhps_pcen_slice(h, 1) == 8   # one exchange leaves a cover
    lib.uhps_cap(13, 0)   # (p + 2) * m + n
    before = lib.uhps_cap_refused()
    assert lib.uhps_pcen_slice(h, 1) == 3
    lib.uhps_pcen_books(h, books)
    assert lib.uhps_cap_refused() == before + 1 and books[4] == 7
    lib.uhps_cap(-1, 0)
    assert lib.uhps_pcen_slice(h, 1) == 3
    lib.uhps_pcen_books(h, books)
    assert books.tolist() == [1, 3, 0, 0, 2, 2684], books
finally:
    lib.uhps_cap(*outer)
    lib.uhps_pcen_free(h)
print("decision records, bound, callback errors and deferred rebuild passed")

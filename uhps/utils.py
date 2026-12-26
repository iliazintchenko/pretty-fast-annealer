import numpy as np


def energy(
    state: np.ndarray,
    couplings: np.ndarray,
    *,
    fields: np.ndarray | None = None,
    offset: float | None = None,
) -> float:
    """
    The energy of a state, +-1 spins or 0/1 variables:

    energy = 0.5 * state @ (couplings @ state) + fields @ state + offset

    Parameters
    ----------
    state : np.ndarray
        A vector of length n.
    couplings : np.ndarray
        An n x n symmetric matrix with zero diagonal.
    fields : np.ndarray, optional
        A vector of length n. Defaults to zeros.
    offset: float, optional
        A constant. Defaults to 0.

    Returns
    -------
    float
        The energy.
    """

    state = np.asarray(state)
    if state.dtype.kind in "biu":   # run()'s int8 spins: the products and sums in float64, not in the narrow type
        state = state.astype(np.float64)
    value = 0.5 * state @ (couplings @ state)

    if fields is not None:
        value += np.dot(fields, state)

    if offset is not None:
        value += offset

    return value


def is_symmetric(matrix: np.ndarray) -> bool:
    """Exact symmetry, comparing the upper strip with the lower strip a block at a time (cache-friendly)."""
    n = len(matrix)
    return all(np.array_equal(matrix[i : i + 256, i:], matrix[i:, i : i + 256].T) for i in range(0, n, 256))


def validate(
    couplings: np.ndarray, *, fields: np.ndarray | None = None
) -> None:
    """
    Checks the couplings and fields: square, symmetric, zero diagonal, matching lengths.

    Parameters
    ----------
    couplings : np.ndarray
        An n x n matrix.
    fields : np.ndarray, optional
        A vector of length n.

    Raises
    ------
    ValueError
        If any of the checks fail.
    """

    shape = getattr(couplings, "shape", ())
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("couplings must be a square NumPy array or SciPy sparse matrix")
    if fields is not None and len(fields) != couplings.shape[0]:
        raise ValueError("Fields must have the same length as couplings matrix")
    sparse = hasattr(couplings, "tocsr")   # a scipy.sparse matrix
    if np.any((couplings.diagonal() if sparse else np.diag(couplings)) != 0):
        raise ValueError("Couplings diagonal must be zero")
    if (couplings != couplings.T).nnz if sparse else not is_symmetric(couplings):
        raise ValueError("Couplings must be symmetric matrix")


def from_binary(
    couplings: np.ndarray,
    *,
    fields: np.ndarray | None = None,
    offset: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Rewrites a problem over 0/1 variables x as one over +-1 spins s = 2 x - 1, with the same energies.

    Parameters
    ----------
    couplings : np.ndarray
        An n x n symmetric array with zero diagonal, the couplings between the 0/1 variables (not a sparse matrix).
    fields : np.ndarray, optional
        A vector of length n. Defaults to zeros.
    offset: float, optional
        A constant. Defaults to 0.

    Returns
    -------
    np.ndarray
        The couplings between the spins.
    np.ndarray
        The fields on the spins.
    float
        The constant.
    """

    validate(couplings, fields=fields)
    if hasattr(couplings, "tocsr"):
        raise ValueError("from_binary takes the couplings as a dense array")

    fields = np.zeros(len(couplings)) if fields is None else np.asarray(fields)
    dtype = np.result_type(couplings.dtype, fields.dtype, np.float64)

    def sum_type(a):
        # Widen before summing. Use Python integers for large totals so cancellation survives
        # conversion to float and the offset cannot wrap in int64.
        if a.dtype.kind in "iu" and a.size * (np.iinfo(a.dtype).max + 1) > 2**53:
            if a.size * max(-int(a.min()), int(a.max())) > 2**53:
                return object
        return dtype

    qtype, ftype = sum_type(couplings), sum_type(fields)
    if offset is None:
        offset = 0.0
    if (qtype is object or ftype is object) and couplings.dtype.kind in "iu" and fields.dtype.kind in "iu":
        # A large row sum can cancel a linear term. Round only the combined numerator.
        rows = np.sum(couplings, axis=1, dtype=object if qtype is object else np.int64)
        linear = fields.astype(object)
        offset += (4 * linear.sum() + rows.sum(dtype=object)) / 8
        fields = (2 * linear + rows).astype(dtype) / 4
    else:
        offset += np.sum(fields, dtype=ftype) / 2 + np.sum(couplings, dtype=qtype) / 8
        rows = np.sum(couplings, axis=1, dtype=qtype)
        fields = fields.astype(dtype, copy=False) / 2 + rows.astype(dtype, copy=False) / 4
    couplings = couplings.astype(dtype, copy=False) / 4

    return couplings, fields, offset

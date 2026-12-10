"""
Finite-difference Jacobians that learn their sparsity and perturb columns in groups.
"""

from collections.abc import Callable

import numpy as np
import scipy.sparse
import scipy.sparse.linalg


def color_columns(sparsity: scipy.sparse.csc_matrix) -> np.ndarray:
    """
    Greedy grouping of columns that share no nonzero row.

    Columns in one group can be perturbed together in a finite difference, since
    each row then sees the change of at most one of them.

    Parameters
    ----------
    sparsity : scipy.sparse.csc_matrix
        Nonzero pattern of the Jacobian, shaped (m, n).

    Returns
    -------
    np.ndarray
        Group index of each column, shaped (n,).

    """
    sparsity = scipy.sparse.csc_matrix(sparsity)
    n_rows, n_cols = sparsity.shape
    groups = np.empty(n_cols, dtype=int)
    used: list[np.ndarray] = []  # rows already touched by each group
    for column in range(n_cols):
        rows = sparsity.indices[sparsity.indptr[column] : sparsity.indptr[column + 1]]
        for group, taken in enumerate(used):
            if not taken[rows].any():
                break
        else:
            group = len(used)
            used.append(np.zeros(n_rows, dtype=bool))
        used[group][rows] = True
        groups[column] = group
    return groups


class FiniteDifferenceJacobian:
    r"""
    Forward-difference Jacobian of a vector function, with column grouping.

    The first Jacobian is dense (one evaluation per column); its nonzero pattern is
    stored and the columns are grouped (color_columns), so later Jacobians need one
    evaluation per group. Every dense Jacobian adds its pattern, and reset forces the
    next one to be dense, e.g. when a grouped Jacobian may have missed an entry.

    Notes
    -----
    .. math:: J_{:,G} \approx \frac{f\left(z + \sum_{i \in G} h_i e_i\right) - f(z)}{h}

    """

    def __init__(self):
        self.sparsity: scipy.sparse.csc_matrix | None = None
        self.groups: np.ndarray | None = None
        self.last_was_dense = False

    @property
    def n_groups(self) -> int | None:
        """Number of column groups (evaluations per grouped Jacobian), if learned."""
        return None if self.groups is None else int(self.groups.max()) + 1

    def reset(self):
        """Make the next Jacobian dense again (keeping the pattern learned so far)."""
        self.groups = None

    def __call__(
        self,
        fun: Callable[[np.ndarray], np.ndarray],
        z: np.ndarray,
        f0: np.ndarray | None = None,
    ) -> scipy.sparse.csc_matrix:
        """
        Jacobian of fun at z.

        Parameters
        ----------
        fun : callable
            Vector function f(z), shaped (m,).
        z : np.ndarray
            Point, shaped (n,).
        f0 : np.ndarray, optional
            fun(z), if already known.

        Returns
        -------
        scipy.sparse.csc_matrix
            Jacobian df/dz, shaped (m, n).

        """
        z = np.asarray(z, dtype=float)
        f0 = fun(z) if f0 is None else f0
        step = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(z))
        if self.groups is None:
            return self._dense(fun, z, f0, step)
        assert self.sparsity is not None
        self.last_was_dense = False

        n_groups = self.n_groups
        assert n_groups is not None  # groups is set
        differences = np.empty((n_groups, f0.size))
        for group in range(differences.shape[0]):
            z_step = z.copy()
            members = self.groups == group
            z_step[members] += step[members]
            differences[group] = fun(z_step) - f0
        pattern = self.sparsity.tocoo()
        rows, cols = pattern.row, pattern.col
        values = differences[self.groups[cols], rows] / step[cols]
        return scipy.sparse.csc_matrix((values, (rows, cols)), shape=pattern.shape)

    def _dense(self, fun, z, f0, step) -> scipy.sparse.csc_matrix:
        jacobian = np.empty((f0.size, z.size))
        for i in range(z.size):
            z_step = z.copy()
            z_step[i] += step[i]
            jacobian[:, i] = (fun(z_step) - f0) / step[i]
        pattern = scipy.sparse.csc_matrix(jacobian != 0)
        if self.sparsity is not None and self.sparsity.shape == pattern.shape:
            pattern = (pattern + self.sparsity).astype(bool)
        self.sparsity = scipy.sparse.csc_matrix(pattern)
        self.groups = color_columns(self.sparsity)
        self.last_was_dense = True
        return scipy.sparse.csc_matrix(jacobian)


class LinearSolver:
    """
    Factorized Jacobian for repeated Newton steps.

    Uses a sparse LU factorization; a singular Jacobian falls back to least squares.

    Parameters
    ----------
    jacobian : scipy.sparse.spmatrix
        Square Jacobian.

    """

    def __init__(self, jacobian):
        self.jacobian = scipy.sparse.csc_matrix(jacobian)
        try:
            self._lu = scipy.sparse.linalg.splu(self.jacobian)
        except RuntimeError:  # exactly singular
            self._lu = None

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """
        Solve J x = rhs.

        Returns
        -------
        np.ndarray
            Solution x (least squares if J is singular).

        """
        if self._lu is not None:
            x = self._lu.solve(rhs)
            if np.all(np.isfinite(x)):
                return x
        return np.linalg.lstsq(self.jacobian.toarray(), rhs, rcond=None)[0]

"""
Solvers of the resolved cell model that use its analytical Jacobian.
"""

import warnings

import numpy as np
import scipy.sparse

from nest.solvers import steadystate
from nest.solvers.steadystate import _VOLTAGE_SCALE


class AnalyticJacobian:
    """
    Jacobian ``dr/dz`` of the scaled steady equations of one solve.

    Called like :class:`nest.solvers.jacobian.FiniteDifferenceJacobian` by the
    Newton iteration of :class:`nest.solvers.steadystate.SteadyStateSolver`.

    Parameters
    ----------
    problem : nest.solvers.steadystate._SteadyProblem
        scaled equations of the solve; its cell is a :class:`nest.grad.cell.Cell`
    """

    last_was_dense = True
    """Like a dense finite-difference Jacobian: exact, so a failed step is final."""

    def __init__(self, problem):
        self.problem = problem

    def reset(self):
        """Nothing to forget (the finite-difference Jacobian drops its sparsity here)."""

    def __call__(self, residual, z, r):
        r"""
        Jacobian at the scaled unknowns z.

        .. math:: \frac{\partial r}{\partial z} = S_r \frac{\partial f}{\partial y} S_y

        Parameters
        ----------
        residual : callable
            not used
        z : numpy.ndarray
            scaled unknowns
        r : numpy.ndarray
            not used

        Returns
        -------
        scipy.sparse.csc_matrix
            Jacobian, shape (z.size, z.size)
        """
        problem = self.problem
        state, voltage = problem.unpack(z)
        point = problem.operating_point(voltage)
        d_state, d_voltage = problem.cell.state_derivative_jacobian(
            state, point, problem.degradation, problem.terms
        )
        row_scale = scipy.sparse.diags(problem.residual_scale)
        jacobian = row_scale @ d_state @ scipy.sparse.diags(problem.y_scale)
        if problem.mode == "voltage":
            return scipy.sparse.csc_matrix(jacobian)
        # Current mode: the voltage is an unknown, and the mean current is held
        d_current, d_current_dV = problem.cell.local_current_jacobian(
            state, point, problem.degradation, problem.terms
        )
        n_x = d_current.shape[0]
        mean_row = np.asarray(d_current.sum(axis=0)).ravel() / n_x * problem.y_scale
        voltage_column = problem.residual_scale * d_voltage * _VOLTAGE_SCALE
        corner = np.mean(d_current_dV) * _VOLTAGE_SCALE
        return scipy.sparse.bmat(
            [
                [jacobian, scipy.sparse.csr_matrix(voltage_column[:, None])],
                [scipy.sparse.csr_matrix(mean_row[None, :]), scipy.sparse.csr_matrix([[corner]])],
            ],
            format="csc",
        )


def supports_analytic_jacobian(cell) -> bool:
    """
    Whether :class:`AnalyticJacobian` covers the cell.

    Parameters
    ----------
    cell : nest.cell.Cell
        cell model

    Returns
    -------
    bool
        True for an isothermal :class:`nest.grad.cell.Cell` without a fuel support
    """
    from nest.grad.cell import Cell  # nest.grad.cell imports the layers; keep this module light

    return (
        isinstance(cell, Cell)
        and not cell.energy_balance
        and not (cell.fuel_support is not None and cell.grid.n_zs)
    )


class SteadyStateSolver(steadystate.SteadyStateSolver):
    """
    Newton solver for the steady state with the analytical Jacobian.

    Same parameters as :class:`nest.solvers.steadystate.SteadyStateSolver`, plus
    ``jacobian``.

    Parameters
    ----------
    jacobian : str, optional
        "analytic" (default) or "finite_difference". Cells the analytical Jacobian
        does not cover yet (:func:`supports_analytic_jacobian`) use finite differences,
        with a warning.
    """

    def __init__(
        self,
        tol: float = 1e-6,
        xtol: float = 1e-10,
        maxiter: int = 50,
        reuse_jacobian: bool = True,
        jacobian: str = "analytic",
    ):
        if jacobian not in ("analytic", "finite_difference"):
            raise ValueError(f"jacobian must be 'analytic' or 'finite_difference', not {jacobian!r}")
        super().__init__(tol=tol, xtol=xtol, maxiter=maxiter, reuse_jacobian=reuse_jacobian)
        self.jacobian = jacobian
        self._warned = False

    def _problem_jacobian(self, problem, key):
        """
        Newton Jacobian of a solve: analytical where supported.

        Returns
        -------
        nest.solvers.steadystate._NewtonJacobian
            kept between solves of the same problem; its evaluator is bound to this solve
        """
        if self.jacobian == "finite_difference":
            return super()._problem_jacobian(problem, key)
        if not supports_analytic_jacobian(problem.cell):
            if not self._warned:
                warnings.warn(
                    "analytic Jacobian not available for this cell (needs an isothermal "
                    "nest.grad.cell.Cell without fuel support); using finite differences",
                    stacklevel=3,
                )
                self._warned = True
            return super()._problem_jacobian(problem, key)
        newton = self._cached_jacobian(key + ("analytic",))
        newton.finite_difference = AnalyticJacobian(problem)
        return newton

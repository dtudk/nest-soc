"""
Solvers of the resolved cell model that use its analytical Jacobian.
"""

import copy
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from nest.grad import boundary as grad_boundary
from nest.solvers import steadystate
from nest.solvers.steadystate import _VOLTAGE_SCALE, _SteadyProblem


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
        True for an isothermal :class:`nest.grad.cell.Cell`
    """
    from nest.grad.cell import Cell  # nest.grad.cell imports the layers; keep this module light

    return isinstance(cell, Cell) and not cell.energy_balance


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
                    "nest.grad.cell.Cell); using finite differences",
                    stacklevel=3,
                )
                self._warned = True
            return super()._problem_jacobian(problem, key)
        newton = self._cached_jacobian(key + ("analytic",))
        newton.finite_difference = AnalyticJacobian(problem)
        return newton

    def linearize(self, cell, boundary, result, mode="voltage", degradation=None):
        """
        Linearization of the steady equations at a solution, for sensitivities.

        Parameters
        ----------
        cell : nest.grad.cell.Cell
            isothermal cell model
        boundary : BoundaryData
            operating point of the solve (constant load)
        result : SteadyStateResult
            the solution, from :meth:`solve` with the same arguments
        mode : str, optional
            "voltage" (default) or "current", as in the solve
        degradation : numpy.ndarray, optional
            degradation material variables, as in the solve

        Returns
        -------
        SteadyLinearization
            factorized Jacobian and parameter partials at the solution
        """
        if mode not in ("voltage", "current"):
            raise ValueError(f"mode must be 'voltage' or 'current', not {mode!r}")
        if not supports_analytic_jacobian(cell):
            raise NotImplementedError("sensitivities need an isothermal nest.grad.cell.Cell")
        grad_boundary.theta_slices(boundary)  # raises for a time-varying load
        state = result.cell_state
        point = copy.copy(boundary)
        if mode == "current":
            point.V = result.voltage
        y_scale, residual_scale = self._scales(cell, point, state)
        problem = _SteadyProblem(
            cell=cell,
            boundary=point,
            mode=mode,
            degradation=degradation,
            template=state,
            y_scale=y_scale,
            residual_scale=residual_scale,
            terms=cell.frozen_terms(float(point.T), degradation),
        )
        return SteadyLinearization(problem, result)


@dataclass
class Sensitivity:
    """
    Derivatives of a steady solution w.r.t. a set of parameters (one column each).

    Parameters
    ----------
    state : numpy.ndarray
        d(state vector)/dp, shape (state length, n_p), CellState.to_vector layout
    voltage : numpy.ndarray
        dV/dp [V], shape (n_p,); zero in voltage mode except for p = V
    current_density : numpy.ndarray
        d(local current density)/dp [A/m^2], shape (n_x, n_p)
    names : dict
        for boundary parameters, the columns of each name of
        :data:`nest.grad.boundary.THETA` as slices; empty otherwise
    """

    state: np.ndarray
    voltage: np.ndarray
    current_density: np.ndarray
    names: dict

    @property
    def mean_current_density(self) -> np.ndarray:
        """
        d(mean current density)/dp [A/m^2], shape (n_p,).

        Returns
        -------
        numpy.ndarray
            mean over the elements of current_density
        """
        return self.current_density.mean(axis=0)

    def __getitem__(self, name):
        """
        Columns of one boundary parameter.

        Returns
        -------
        Sensitivity
            the same derivatives, restricted to the columns of name
        """
        columns = self.names[name]
        return Sensitivity(
            self.state[:, columns], self.voltage[columns], self.current_density[:, columns], {}
        )


class SteadyLinearization:
    r"""
    Steady equations linearized at a solution: tangent and adjoint sensitivities.

    The unknowns x are the state and, in current mode, the voltage; the residual
    holds the state equations and, in current mode, the mean current density.

    .. math:: \frac{dx}{dp} = -\left(\frac{\partial r}{\partial x}\right)^{-1} \frac{\partial r}{\partial p}

    Parameters
    ----------
    problem : nest.solvers.steadystate._SteadyProblem
        scaled steady equations at the operating point
    result : SteadyStateResult
        the solution
    """

    def __init__(self, problem, result):
        self.problem = problem
        self.result = result
        self.state = result.cell_state
        self.cell = problem.cell
        z = self.state.to_vector() / problem.y_scale
        self.unknown_scale = problem.y_scale
        if problem.mode == "current":
            z = np.append(z, result.voltage / _VOLTAGE_SCALE)
            self.unknown_scale = np.append(problem.y_scale, _VOLTAGE_SCALE)
        self.z = z
        jacobian = AnalyticJacobian(problem)(None, z, None)
        self._lu = scipy.sparse.linalg.splu(scipy.sparse.csc_matrix(jacobian))
        d_current, d_current_dV = self.cell.local_current_jacobian(
            self.state, problem.boundary, problem.degradation, problem.terms
        )
        self._d_current = d_current
        self._d_current_dV = d_current_dV

    def _residual_partials(self, d_f, d_j):
        """
        Scaled residual partials from those of the state equations and local currents.

        Returns
        -------
        numpy.ndarray
            dr/dp, shape (number of unknowns, n_p)
        """
        rows = self.problem.residual_scale[:, None] * d_f
        if self.problem.mode == "current":
            rows = np.vstack((rows, d_j.mean(axis=0, keepdims=True)))
        return rows

    def boundary_partials(self):
        """
        Scaled residual partials w.r.t. the boundary data.

        Returns
        -------
        tuple
            ``dr/dθ`` (number of unknowns, len(θ)) in the layout of
            :func:`nest.grad.boundary.flatten`, ``dj/dθ`` at fixed unknowns, and the
            slices of each name
        """
        problem = self.problem
        partials = self.cell.boundary_jacobian(
            self.state, problem.boundary, problem.degradation, problem.terms
        )
        names = grad_boundary.theta_slices(problem.boundary)
        d_f = np.hstack([partials[name][0] for name in grad_boundary.THETA])
        d_j = np.hstack([partials[name][1] for name in grad_boundary.THETA])
        if problem.mode == "current":
            # V is an unknown; the residual holds the mean current at boundary.j
            d_f[:, names["V"]] = 0
            d_j[:, names["V"]] = 0
        d_r = self._residual_partials(d_f, d_j)
        if problem.mode == "current":
            d_r[-1, names["j"]] = -1.0
        return d_r, d_j, names

    def degradation_partials(self):
        """
        Scaled residual partials w.r.t. the degradation variables.

        Returns
        -------
        tuple
            ``dr/dm`` (number of unknowns, len(degradation)) and ``dj/dm`` at fixed unknowns
        """
        problem = self.problem
        if problem.degradation is None:
            raise ValueError("the solve has no degradation variables")
        d_f, d_j = self.cell.degradation_jacobian(
            self.state, problem.boundary, problem.degradation, problem.terms
        )
        return self._residual_partials(d_f, d_j), d_j

    def _tangent(self, d_r, d_j, names):
        """
        Sensitivity from residual partials.

        Returns
        -------
        Sensitivity
            derivatives of the state, voltage and local currents
        """
        d_x = -self._lu.solve(np.asarray(d_r, dtype=float)) * self.unknown_scale[:, None]
        n_states = self.problem.n_states
        d_state = d_x[:n_states]
        if self.problem.mode == "current":
            d_voltage = d_x[n_states]
        else:
            d_voltage = np.zeros(d_r.shape[1])
            if "V" in names:
                d_voltage[names["V"]] = 1.0
        d_current = self._d_current @ d_state + d_j
        if self.problem.mode == "current":
            d_current = d_current + np.outer(self._d_current_dV, d_voltage)
        return Sensitivity(d_state, d_voltage, d_current, names)

    def boundary_sensitivity(self):
        """
        Derivatives of the solution w.r.t. the boundary data.

        Returns
        -------
        Sensitivity
            one column per entry of :func:`nest.grad.boundary.flatten`; index by name,
            e.g. ``sensitivity["T"]``
        """
        return self._tangent(*self.boundary_partials())

    def degradation_sensitivity(self):
        """
        Derivatives of the solution w.r.t. the degradation variables.

        Returns
        -------
        Sensitivity
            one column per degradation variable
        """
        d_r, d_j = self.degradation_partials()
        return self._tangent(d_r, d_j, {})

    def adjoint(self, state=None, voltage=0.0, current_density=None):
        r"""
        Gradients of a scalar output g(state, V, j) of the solution.

        .. math:: \left(\frac{\partial r}{\partial x}\right)^T \lambda = \frac{\partial g}{\partial x}, \quad \frac{dg}{dp} = \frac{\partial g}{\partial p} - \lambda^T \frac{\partial r}{\partial p}

        Parameters
        ----------
        state : numpy.ndarray, optional
            dg/d(state vector), CellState.to_vector layout; zero if None
        voltage : float, optional
            dg/dV (in voltage mode V is a boundary parameter)
        current_density : numpy.ndarray, optional
            dg/d(local current density), shape (n_x,); zero if None

        Returns
        -------
        dict
            ``"theta"``: dg/dθ in the layout of :func:`nest.grad.boundary.flatten`;
            ``"degradation"``: dg/dm, or None without degradation variables;
            ``"multiplier"``: λ for the scaled residual
        """
        n_states = self.problem.n_states
        g_state = np.zeros(n_states) if state is None else np.asarray(state, dtype=float)
        g_current = None if current_density is None else np.asarray(current_density, dtype=float)
        g_x = g_state.copy()
        if g_current is not None:
            g_x = g_x + self._d_current.T @ g_current
        if self.problem.mode == "current":
            g_voltage = float(voltage)
            if g_current is not None:
                g_voltage += float(self._d_current_dV @ g_current)
            g_x = np.append(g_x, g_voltage)
        multiplier = self._lu.solve(g_x * self.unknown_scale, trans="T")

        d_r, d_j, names = self.boundary_partials()
        theta = -multiplier @ d_r
        if g_current is not None:
            theta = theta + g_current @ d_j
        if self.problem.mode == "voltage":
            theta[names["V"]] += float(voltage)
        gradients = {"theta": theta, "degradation": None, "multiplier": multiplier}
        if self.problem.degradation is not None:
            d_r, d_j = self.degradation_partials()
            m = -multiplier @ d_r
            if g_current is not None:
                m = m + g_current @ d_j
            gradients["degradation"] = m
        return gradients

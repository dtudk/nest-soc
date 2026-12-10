"""
Solvers of the resolved cell model that use its analytical Jacobian.
"""

import copy
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.integrate
import scipy.optimize
import scipy.sparse
import scipy.sparse.linalg

from nest.grad import boundary as grad_boundary
from nest.solvers import steadystate, time_integrator
from nest.solvers.jacobian import FiniteDifferenceJacobian
from nest.solvers.steadystate import _VOLTAGE_SCALE, _SteadyProblem


class AnalyticJacobian(FiniteDifferenceJacobian):
    """
    Jacobian ``dr/dz`` of the scaled steady equations of one solve.

    Takes the place of :class:`nest.solvers.jacobian.FiniteDifferenceJacobian` in the
    Newton iteration of :class:`nest.solvers.steadystate.SteadyStateSolver`.

    Parameters
    ----------
    problem : nest.solvers.steadystate._SteadyProblem
        scaled equations of the solve; its cell is a :class:`nest.grad.cell.Cell`
    """

    def __init__(self, problem):
        super().__init__()
        self.problem = problem
        # Like a dense finite-difference Jacobian: exact, so a failed step is final
        self.last_was_dense = True

    def reset(self):
        """Nothing to forget (the finite-difference Jacobian drops its sparsity here)."""

    def __call__(self, fun, z, f0=None):
        r"""
        Jacobian at the scaled unknowns z.

        .. math:: \frac{\partial r}{\partial z} = S_r \frac{\partial f}{\partial y} S_y

        Parameters
        ----------
        fun : callable
            residual; not used
        z : numpy.ndarray
            scaled unknowns
        f0 : numpy.ndarray, optional
            residual at z; not used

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
                [
                    scipy.sparse.csr_matrix(mean_row[None, :]),
                    scipy.sparse.csr_matrix([[corner]]),
                ],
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
        True for a :class:`nest.grad.cell.Cell`
    """
    from nest.grad.cell import (
        Cell,
    )  # nest.grad.cell imports the layers; keep this module light

    return isinstance(cell, Cell)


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
            raise ValueError(
                f"jacobian must be 'analytic' or 'finite_difference', not {jacobian!r}"
            )
        super().__init__(
            tol=tol, xtol=xtol, maxiter=maxiter, reuse_jacobian=reuse_jacobian
        )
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
                    "analytic Jacobian not available for this cell (needs a "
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
            cell model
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
            raise NotImplementedError("sensitivities need a nest.grad.cell.Cell")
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


class TransientSolver(time_integrator.TransientSolver):
    """
    Transient solver at frozen degradation with the analytical Jacobian.

    Same parameters as :class:`nest.solvers.time_integrator.TransientSolver`, plus
    ``jacobian``; the default steady solver is :class:`SteadyStateSolver`.

    Parameters
    ----------
    jacobian : str, optional
        "analytic" (default) or "finite_difference". It is used with "BDF" and
        "Radau" unless options give a jac; cells the analytical Jacobian does not
        cover (:func:`supports_analytic_jacobian`) use finite differences, with a
        warning.
    """

    def __init__(
        self,
        steady_solver=None,
        method="BDF",
        rtol=1e-6,
        atol=1e-9,
        jacobian="analytic",
    ):
        if jacobian not in ("analytic", "finite_difference"):
            raise ValueError(
                f"jacobian must be 'analytic' or 'finite_difference', not {jacobian!r}"
            )
        super().__init__(
            steady_solver=SteadyStateSolver()
            if steady_solver is None
            else steady_solver,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        self.jacobian = jacobian
        self._analytic = False
        self._warned = False

    def solve(
        self,
        cell,
        boundary,
        time,
        mode="voltage",
        initial_state=None,
        degradation=None,
        options=None,
        circuit=None,
    ):
        """
        Integrate the cell state in time, as the base solver.

        Returns
        -------
        TimeResult
            as :meth:`nest.solvers.time_integrator.TransientSolver.solve`
        """
        analytic = (
            self.jacobian == "analytic"
            and self.method in time_integrator._SPARSE_JACOBIAN_METHODS
            and "jac" not in (options or {})
        )
        if analytic and not supports_analytic_jacobian(cell):
            if not self._warned:
                warnings.warn(
                    "analytic Jacobian not available for this cell (needs a "
                    "nest.grad.cell.Cell); using finite differences",
                    stacklevel=2,
                )
                self._warned = True
            analytic = False
        self._analytic = analytic
        try:
            return super().solve(
                cell,
                boundary,
                time,
                mode=mode,
                initial_state=initial_state,
                degradation=degradation,
                options=options,
                circuit=circuit,
            )
        finally:
            self._analytic = False

    def _integrate(self, time, y0, options=None, **kwargs):
        # Each segment's finite-difference jac is replaced by the analytical one
        if self._analytic:
            options = dict(options or {})
            options["jac"] = lambda t, z: self.rhs_jacobian(t, z, **kwargs)
        return super()._integrate(time, y0, options, **kwargs)

    def rhs_jacobian(self, t, y, **kwargs):
        r"""
        Jacobian of :meth:`rhs` w.r.t. the scaled state.

        .. math:: \frac{\partial \dot z}{\partial z} = S^{-1} \left(\frac{\partial f}{\partial x} + \frac{\partial f}{\partial V} \frac{\partial V}{\partial x}\right) S

        Parameters
        ----------
        t : float
            time [s]
        y : numpy.ndarray
            scaled state, followed by the circuit current and capacitor voltage with
            a circuit
        **kwargs
            as :meth:`rhs`

        Returns
        -------
        scipy.sparse.csc_matrix
            Jacobian, shape (y.size, y.size)
        """
        cell = kwargs["cell"]
        boundary = kwargs["boundary"]
        y_scale = kwargs["y_scale"]
        degradation = kwargs["degradation"]
        terms = kwargs.get("terms")
        mode = kwargs["mode"]
        start, end = kwargs["segment"]
        circuit = kwargs.get("circuit")
        t_load = min(t, np.nextafter(end, start))

        x = y * y_scale
        j = None
        if circuit is not None:
            x, (current, _) = x[:-2], x[-2:]
            j = current / cell.area
        state = kwargs["template"].from_vector(x)
        point = copy.copy(boundary)
        point.V = self._voltage(
            cell, state, boundary, t_load, mode, degradation, terms, j
        )
        d_state, d_voltage = cell.state_derivative_jacobian(
            state, point, degradation, terms
        )
        n_cell = x.size

        # dV/d(state) and dV/d(current): zero under a held voltage
        d_V = np.zeros(y.size)
        if mode == "current":
            resistance = (
                cell.resistance(float(boundary.T), degradation)
                if terms is None
                else terms.resistance
            )
            conductance = np.broadcast_to(
                1 / np.asarray(resistance, dtype=float), (cell.elements,)
            )
            indices, _ = cell._indices(state)
            weight = conductance / np.sum(conductance)
            d_V[indices["pa"][0]] += weight
            d_V[indices["pf"][-1]] -= weight
            if circuit is not None:
                d_V[n_cell] = -1 / (cell.area * np.mean(conductance))

        if circuit is not None:
            d_state = scipy.sparse.block_diag(
                (d_state, scipy.sparse.csr_matrix((2, 2)))
            )
            d_voltage = np.r_[d_voltage, 1 / circuit.inductance, 0.0]
            circuit_rows = scipy.sparse.csr_matrix(
                (
                    [
                        -circuit.resistance / circuit.inductance,
                        -1 / circuit.inductance,
                        1 / circuit.capacitance,
                    ],
                    ([n_cell, n_cell, n_cell + 1], [n_cell, n_cell + 1, n_cell]),
                ),
                shape=(y.size, y.size),
            )
            d_state = d_state + circuit_rows
        jacobian = d_state + scipy.sparse.csr_matrix(
            d_voltage[:, None]
        ) @ scipy.sparse.csr_matrix(d_V[None, :])
        scale = scipy.sparse.diags(y_scale)
        return scipy.sparse.csc_matrix(
            scipy.sparse.diags(1 / y_scale) @ jacobian @ scale
        )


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
            self.state[:, columns],
            self.voltage[columns],
            self.current_density[:, columns],
            {},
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
        d_x = (
            -self._lu.solve(np.asarray(d_r, dtype=float)) * self.unknown_scale[:, None]
        )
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
        g_state = (
            np.zeros(n_states) if state is None else np.asarray(state, dtype=float)
        )
        g_current = (
            None
            if current_density is None
            else np.asarray(current_density, dtype=float)
        )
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


class VoltageLimit:
    """
    Terminal event of :class:`AsymptoticSolver`: the steady voltage reaches a limit.

    Differentiated exactly by :meth:`AsymptoticSolver.gradient`, also through the
    boundary data (an event written as a plain function of (t, y) is differentiated
    by central differences in t and y only).

    Parameters
    ----------
    solver : AsymptoticSolver
        solver whose steady states give the voltage
    cell : nest.grad.cell.Cell
        cell model
    boundary : BoundaryData
        operating point
    limit : float
        voltage limit [V]
    mode : str, optional
        "current" (default) or "voltage", as in the solve
    direction : float, optional
        solve_ivp event direction; default -1 (falling voltage)
    """

    terminal = True

    def __init__(self, solver, cell, boundary, limit, mode="current", direction=-1.0):
        self.solver, self.cell, self.boundary = solver, cell, boundary
        self.limit, self.mode, self.direction = float(limit), mode, direction

    def __call__(self, t, y):
        """
        Event function: steady voltage minus the limit.

        Returns
        -------
        float
            V(y) - limit [V]
        """
        result, _ = self.solver._steady_state(self.cell, self.boundary, self.mode, y)
        return float(result.voltage) - self.limit

    def partials(self, t, y):
        """
        Derivatives of the event function.

        Returns
        -------
        tuple
            ``(psi_t, psi_y, psi_theta)``; psi_theta in the layout of
            :func:`nest.grad.boundary.flatten`
        """
        _, sens_y, sens_theta = self.solver._steady_sensitivities(
            self.cell, self.boundary, self.mode, y
        )
        return 0.0, sens_y.voltage, sens_theta.voltage


class AsymptoticSolver(time_integrator.AsymptoticSolver):
    r"""
    Quasi-steady degradation solver with adjoint gradients.

    Same parameters as :class:`nest.solvers.time_integrator.AsymptoticSolver`; the
    steady solver defaults to :class:`SteadyStateSolver` (analytical Jacobian).

    Parameters
    ----------
    adjoint_t_min : float, optional
        fraction of the final time below which the adjoint is not integrated: the
        rest is added with the values there, since oxidation rates make the Jacobian
        singular at t = 0. Default 1e-6.

    Notes
    -----
    .. math:: \frac{d\lambda}{dt} = -J_y^T \lambda, \quad \frac{d\mu}{dt} = -J_\theta^T \lambda
    """

    steady_solver: SteadyStateSolver

    def __init__(
        self,
        steady_solver=None,
        method="RK23",
        rtol=1e-3,
        atol=1e-6,
        adjoint_t_min=1e-6,
    ):
        super().__init__(
            SteadyStateSolver() if steady_solver is None else steady_solver,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if not hasattr(self.steady_solver, "linearize"):
            raise TypeError(
                "the steady solver must be a nest.grad.solvers.SteadyStateSolver"
            )
        self.adjoint_t_min = adjoint_t_min

    def _steady_sensitivities(self, cell, boundary, mode, y):
        """
        Steady state for y and its sensitivities to y and to the boundary data.

        Returns
        -------
        tuple
            ``(result, operating_point)`` of _steady_state, and the Sensitivity
            objects w.r.t. y and θ
        """
        steady = self._steady_state(cell, boundary, mode, y)
        linear = self.steady_solver.linearize(cell, boundary, steady[0], mode, y)
        return steady, linear.degradation_sensitivity(), linear.boundary_sensitivity()

    def reduced_jacobians(self, cell, boundary, mode, y, t=0.0):
        r"""
        Rates of the reduced dynamics and their Jacobians.

        .. math:: J_y = \frac{\partial g}{\partial y} + \frac{\partial g}{\partial x}\frac{dx_{ss}}{dy}, \quad J_\theta = \frac{\partial g}{\partial \theta} + \frac{\partial g}{\partial x}\frac{dx_{ss}}{d\theta}

        Parameters
        ----------
        cell : nest.grad.cell.Cell
            cell model with nest.grad degradation models
        boundary : BoundaryData
            operating point (constant load)
        mode : str
            "current" or "voltage"
        y : numpy.ndarray
            material variables, then the integrated power density
        t : float, optional
            time [h]

        Returns
        -------
        tuple
            ``f`` (n_y,), ``J_y`` (n_y, n_y) and ``J_theta`` (n_y, len(θ)) in the
            layout of :func:`nest.grad.boundary.flatten`
        """
        (result, point), sens_y, sens_theta = self._steady_sensitivities(
            cell, boundary, mode, y
        )
        state = result.cell_state
        rate = cell.degradation_rate_jacobian(state, point, y, t)
        f = cell.degradation_rate(state, point, y, t)
        J_y = (
            rate["state"] @ sens_y.state
            + np.outer(rate["voltage"], sens_y.voltage)
            + rate["y"]
        )
        J_theta = rate["state"] @ sens_theta.state + np.outer(
            rate["voltage"], sens_theta.voltage
        )
        for name in ("T", "P", "fuel_pressure", "air_pressure", "n_fuel", "n_air"):
            J_theta[:, sens_theta.names[name]] += rate[name].reshape(len(f), -1)
        return f, J_y, J_theta

    def _forward(self, cell, boundary, mode, time_final, options):
        """
        Forward solve with dense output, as solve does.

        Returns
        -------
        scipy.integrate.OdeResult
            solve_ivp result
        """
        self._state, self._voltage = None, None
        settings: dict[str, Any] = {
            "method": self.method,
            "rtol": self.rtol,
            "atol": self.atol,
        }
        settings.update(options or {})
        events = settings.pop("events", None)
        sol = scipy.integrate.solve_ivp(
            lambda t, y: self.rhs(t, y, cell=cell, boundary=boundary, mode=mode),
            (0.0, float(time_final)),
            cell.initial_degradation(),
            events=events,
            dense_output=True,
            **settings,
        )
        if sol.status == -1:
            raise RuntimeError(f"Time integration failed: {sol.message}")
        sol.event_functions = (
            [] if events is None else ([events] if callable(events) else list(events))
        )
        return sol

    @staticmethod
    def _saturations(cell, sol):
        """
        Times where a Ni agglomeration radius reaches r_ed_max, after which its rate is 0.

        Returns
        -------
        list
            ``(time, slot)``, latest first
        """
        n_x, n_pol = cell.elements, cell.count_pol_deg()
        crossings = []
        i = 0
        for electrode in (cell.electrode_fuel, cell.electrode_air):
            model = electrode.degradation
            if not model.pol_active:
                continue
            if hasattr(model, "r_ed_max"):
                limit = model.r_ed_max * 1e6  # the material variable is in um
                for e in range(n_x):
                    slot = i + e * n_pol
                    above = np.nonzero(sol.y[slot] > limit)[0]
                    if above.size and above[0] > 0:
                        k = above[0]
                        time = scipy.optimize.brentq(
                            lambda t, slot=slot: sol.sol(t)[slot] - limit,
                            sol.t[k - 1],
                            sol.t[k],
                        )
                        crossings.append((time, slot))
            i += 1
        return sorted(crossings, reverse=True)

    def _event_end(self, cell, boundary, mode, sol, g_y, g_t, n_theta):
        """
        Adjoint end values at a terminal event (the end time moves with the parameters).

        .. math:: \\kappa = \\frac{g_t + g_y f}{\\psi_t + \\psi_y f}

        Returns
        -------
        tuple
            ``(lambda, mu, index)``: adjoint values and the event that fired, or
            ``(g_y, 0, None)`` without one
        """
        fired = [
            k
            for k, times in enumerate(sol.t_events or [])
            if len(times) and times[-1] == sol.t[-1]
        ]
        if sol.status != 1 or not fired:
            return g_y, np.zeros(n_theta), None
        index = fired[0]
        event = sol.event_functions[index]
        t, y = float(sol.t[-1]), sol.y[:, -1]
        f = self.rhs(t, y, cell=cell, boundary=boundary, mode=mode)
        if hasattr(event, "partials"):
            psi_t, psi_y, psi_theta = event.partials(t, y)
        else:
            warnings.warn(
                "terminal event: derivatives in t and y by central differences; "
                "a dependence on the boundary data is not differentiated",
                RuntimeWarning,
                stacklevel=3,
            )
            h_t = 1e-6 * max(abs(t), 1.0)
            psi_t = (event(t + h_t, y) - event(t - h_t, y)) / (2 * h_t)
            steps = 1e-6 * np.maximum(np.abs(y), 1e-12)
            psi_y = np.array(
                [
                    (event(t, y + h * e) - event(t, y - h * e)) / (2 * h)
                    for h, e in zip(steps, np.eye(y.size))
                ]
            )
            psi_theta = np.zeros(n_theta)
        kappa = (g_t + g_y @ f) / (psi_t + psi_y @ f)
        return g_y - kappa * psi_y, -kappa * np.asarray(psi_theta, dtype=float), index

    def gradient(
        self,
        cell,
        boundary,
        time_final,
        mode="current",
        objective_grad=None,
        objective_time_grad=0.0,
        options=None,
    ):
        r"""
        Adjoint gradient of an objective of the final degradation state.

        The objective g(y(t_e), t_e) is taken at time_final, or at a terminal event
        (options["events"]), whose time then moves with the parameters.

        .. math:: \frac{dg}{d\theta} = \mu(0), \quad \frac{dg}{dy_0} = \lambda(0)

        Parameters
        ----------
        cell : nest.grad.cell.Cell
            cell model with nest.grad degradation models
        boundary : BoundaryData
            operating point (constant load)
        time_final : float
            final time [h]
        mode : str, optional
            "current" (default) or "voltage"
        objective_grad : callable, optional
            dg/dy at the final state, ``objective_grad(y)``; default: the integrated
            power density (last entry of y)
        objective_time_grad : float, optional
            dg/dt at the final time, e.g. 1 for the lifetime to an event. Default 0.
        options : dict, optional
            solve_ivp options of the forward solve, as in solve (events: terminal
            events; :class:`VoltageLimit` is differentiated exactly)

        Returns
        -------
        dict
            ``"theta"``: dg/dθ in the layout of :func:`nest.grad.boundary.flatten`;
            ``"names"``: its slices by name; ``"initial"``: dg/dy0 (taken at
            adjoint_t_min * time); ``"time"``: final or event time [h]; ``"y"``: final
            state; ``"event"``: index of the terminal event, or None
        """
        if mode not in ("voltage", "current"):
            raise ValueError(f"mode must be 'voltage' or 'current', not {mode!r}")
        names = grad_boundary.theta_slices(boundary)
        n_theta = sum(s.stop - s.start for s in names.values())
        sol = self._forward(cell, boundary, mode, time_final, options)
        t_end, y_end = float(sol.t[-1]), sol.y[:, -1].copy()
        n_y = y_end.size
        g_y = np.zeros(n_y)
        g_y[-1] = 1.0
        if objective_grad is not None:
            g_y = np.asarray(objective_grad(y_end), dtype=float).reshape(n_y)
        lam, mu, event = self._event_end(
            cell, boundary, mode, sol, g_y, float(objective_time_grad), n_theta
        )

        cache = {}

        def jacobians(t):
            if t not in cache:
                cache[t] = self.reduced_jacobians(cell, boundary, mode, sol.sol(t), t)[
                    1:
                ]
            return cache[t]

        # Backward in s = sqrt(t): the t^(-1/2) of J_y from oxidation cancels
        def rhs(s, a):
            J_y, J_theta = jacobians(s * s)
            return -2 * s * np.concatenate((J_y.T @ a[:n_y], J_theta.T @ a[:n_y]))

        t_eps = self.adjoint_t_min * t_end
        g_scale = max(np.max(np.abs(lam)), np.finfo(float).tiny)
        y_scale = np.maximum(np.max(np.abs(sol.y), axis=1), np.finfo(float).tiny)
        backward = {
            "method": "RK45",
            "rtol": self.rtol,
            "atol": self.rtol
            * g_scale
            * np.concatenate((y_scale[-1] / y_scale, np.full(n_theta, 1.0))),
        }
        a = np.concatenate((lam, mu))
        top = t_end
        for t_cross, slot in self._saturations(cell, sol) + [(t_eps, None)]:
            if t_cross >= top:
                continue
            step = scipy.integrate.solve_ivp(
                rhs, (np.sqrt(top), np.sqrt(t_cross)), a, **backward
            )
            if step.status == -1:
                raise RuntimeError(f"adjoint solve failed: {step.message}")
            a = step.y[:, -1].copy()
            if slot is not None:
                # The radius stops at r_ed_max: it no longer depends on its past
                a[slot] = 0.0
            top = t_cross
        # (0, t_eps) with the values at t_eps
        _, J_theta = jacobians(t_eps)
        a[n_y:] += J_theta.T @ a[:n_y] * t_eps
        return {
            "theta": a[n_y:],
            "names": names,
            "initial": a[:n_y],
            "time": t_end,
            "y": y_end,
            "event": event,
        }

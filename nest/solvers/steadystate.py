"""
Steady-state solver for the Cell model.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING
import numpy as np

from nest.cell import CellState, FrozenTerms
from nest.constants import F, R
from nest.solvers.abstract import NestResult, Solver
from nest.solvers.jacobian import FiniteDifferenceJacobian, LinearSolver

if TYPE_CHECKING:
    from nest.boundary import BoundaryData
    from nest.cell import Cell

_VOLTAGE_SCALE = 0.1  # [V]; typical size of potentials, used to scale the unknowns
# A reused Jacobian is replaced when a step reduces the residual norm by less than this
_REFRESH_RATIO = 0.3
# Shortest line-search step tried with a reused Jacobian before replacing it
_STALE_MIN_STEP = 0.1
_MAX_CACHED_JACOBIANS = 8


def _roundoff_step(z: np.ndarray) -> np.ndarray:
    """
    Finite-difference step of each unknown: smaller changes are not resolved.

    Returns
    -------
    np.ndarray
        Step of each scaled unknown, shaped like z.

    """
    return np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(z))


class _NewtonJacobian:
    """Finite-difference Jacobian (with its learned sparsity) and its factorization."""

    def __init__(self):
        self.finite_difference = FiniteDifferenceJacobian()
        self.linear: LinearSolver | None = None


@dataclass
class _SteadyProblem:
    """
    Scaled steady equations of one solve: unknowns z, residual r(z) [A/m^2].

    The state part of z is the CellState vector divided by y_scale; in "current"
    mode the last entry is the voltage divided by _VOLTAGE_SCALE, and the last
    residual is the mean current density minus boundary.j.
    """

    cell: Cell
    boundary: BoundaryData
    mode: str
    degradation: np.ndarray | None
    template: CellState
    y_scale: np.ndarray
    residual_scale: np.ndarray
    terms: FrozenTerms

    @property
    def n_states(self) -> int:
        return self.y_scale.size

    def unpack(self, z: np.ndarray) -> tuple[CellState, float]:
        """
        Cell state and voltage of the scaled unknowns.

        Returns
        -------
        tuple[CellState, float]
            State and voltage [V].

        """
        state = self.template.from_vector(z[: self.n_states] * self.y_scale)
        voltage = (
            z[self.n_states] * _VOLTAGE_SCALE
            if self.mode == "current"
            else self.boundary.V
        )
        return state, float(voltage)

    def operating_point(self, voltage: float) -> BoundaryData:
        """
        Copy of the boundary at the given voltage.

        Returns
        -------
        BoundaryData
            Boundary with V = voltage.

        """
        operating_point = copy.copy(self.boundary)
        operating_point.V = voltage
        return operating_point

    def local_current(self, state: CellState, voltage: float) -> np.ndarray:
        """
        Current of each element [A/m^2], at the energy-balance temperature if enabled.

        Returns
        -------
        np.ndarray
            Current density, shaped (n_x,).

        """
        return self.cell.local_current(
            state, self.operating_point(voltage), self.degradation, self.terms
        )

    def residual(self, z: np.ndarray) -> np.ndarray:
        """
        Scaled residual of the steady equations [A/m^2].

        Returns
        -------
        np.ndarray
            Residual, shaped like z.

        """
        state, voltage = self.unpack(z)
        derivatives = self.cell._voltage_state_derivative(
            state, self.operating_point(voltage), self.degradation, self.terms
        )
        balances = self.residual_scale * derivatives.to_vector()
        if self.mode == "voltage":
            return balances
        mean_current = np.mean(self.local_current(state, voltage))
        return np.append(balances, mean_current - self.boundary.j)


@dataclass
class SteadyStateResult(NestResult):
    """
    Steady-state solution of the cell.

    Parameters
    ----------
    voltage : float
        Cell voltage, air minus fuel [V].
    current_density : np.ndarray
        Local current density along the channel [A/m^2], shaped (n_x,); positive in
        fuel-cell operation.
    cell_state : CellState
        Steady cell state.
    residual : float
        Largest scaled residual of the steady equations [A/m^2].
    iterations : int
        Number of Newton iterations.

    """

    voltage: float
    current_density: np.ndarray
    residual: float
    iterations: int


class SteadyStateSolver(Solver):
    """
    Newton solver for the steady state of a cell, where all state derivatives are zero.

    Parameters
    ----------
    tol : float, optional
        Largest allowed scaled residual [A/m^2]. Default is 1e-6.
    xtol : float, optional
        Also converged when the largest Newton step in scaled unknowns
        (0.1 V for potentials, inlet total concentration for gases) is below this.
        Default is 1e-10.
    maxiter : int, optional
        Maximum number of Newton iterations. Default is 50.
    reuse_jacobian : bool, optional
        Keep the factorized Jacobian between Newton steps and between solves of the
        same cell and mode, and replace it only when the residual stops dropping
        fast. Default is True; False recomputes it at every step (plain Newton).

    Notes
    -----
    Each residual is scaled to a current density [A/m^2], so one tolerance covers
    the charge, pore-gas, and channel-gas balances.

    The Jacobian is a forward difference: the first one per cell and mode is dense,
    and its nonzero pattern then lets columns that share no row be perturbed
    together (nest.solvers.jacobian.FiniteDifferenceJacobian).

    Special case: for an electrode with infinite ionic conductivity
    (Conductivity(sigma0=np.inf)), the solver uses one potential unknown per element
    instead of one per node across the electrode (Layer.potential_nodes). This
    removes the stiff ionic coupling between nodes, which a finite but very large
    conductivity causes, and lets the finite-difference Newton converge robustly.

    """

    def __init__(
        self,
        tol: float = 1e-6,
        xtol: float = 1e-10,
        maxiter: int = 50,
        reuse_jacobian: bool = True,
    ):
        self.tol = tol
        self.xtol = xtol
        self.maxiter = maxiter
        self.reuse_jacobian = reuse_jacobian
        # Jacobians by (cell id, mode, number of unknowns, energy_balance), oldest first
        self._jacobians: dict[tuple, _NewtonJacobian] = {}

    def _cached_jacobian(self, key: tuple) -> _NewtonJacobian:
        """
        Jacobian kept for this problem; the sparsity is always kept, the
        factorization only with reuse_jacobian.

        Returns
        -------
        _NewtonJacobian
            Cached (or new) Jacobian for key.

        """
        jacobian = self._jacobians.pop(key, None)
        if jacobian is None:
            jacobian = _NewtonJacobian()
            if len(self._jacobians) >= _MAX_CACHED_JACOBIANS:
                self._jacobians.pop(next(iter(self._jacobians)))
        if not self.reuse_jacobian:
            jacobian.linear = None
        self._jacobians[key] = jacobian
        return jacobian

    def _problem_jacobian(self, problem: _SteadyProblem, key: tuple) -> _NewtonJacobian:
        """
        Newton Jacobian of a solve; subclasses may supply another dr/dz evaluator.

        Returns
        -------
        _NewtonJacobian
            Jacobian kept for key (see _cached_jacobian).

        """
        return self._cached_jacobian(key)

    def solve(
        self,
        cell: Cell,
        boundary: BoundaryData,
        mode: str = "voltage",
        initial_state: CellState | None = None,
        degradation: np.ndarray | None = None,
    ) -> SteadyStateResult:
        """
        Find the state where all time derivatives are zero.

        Parameters
        ----------
        cell: Cell
            Cell model to find solve for
        boundary : BoundaryData
            Operating point; boundary.V is held in "voltage" mode and boundary.j
            (mean current density [A/m^2]) in "current" mode.
        mode : str, optional
            "voltage" (default) or "current".
        initial_state : CellState, optional
            Starting guess; defaults to initial_state(cell, boundary, boundary.j).
        degradation : np.ndarray, optional
            Degradation material variables y (layout of Cell.degradation_by_layer);
            None (default) for no degradation.

        Returns
        -------
        SteadyStateResult
            Steady state, voltage, and local current density.

        """
        if mode not in ("voltage", "current"):
            raise ValueError(f"mode must be 'voltage' or 'current', not {mode!r}")
        if cell.energy_balance and mode == "current":
            # The voltage drives the heat of every element at once, which makes a
            # joint Newton in (state, V) fragile: iterate on V with voltage solves,
            # from a state with the heat switched on in steps when starting cold.
            # boundary.V is the voltage guess (that of initial_state, if known)
            guess = copy.copy(boundary)
            if initial_state is None:
                initial_state, guess.V = self._energy_balance_start(
                    cell, boundary, mode, degradation
                )
            return self._solve_current_by_voltage(
                cell, guess, initial_state, degradation
            )
        if cell.energy_balance and initial_state is None:
            initial_state, _ = self._energy_balance_start(
                cell, boundary, mode, degradation
            )
        T = float(boundary.T)
        template = (
            self.initial_state(cell, boundary, current_density=float(boundary.j))
            if initial_state is None
            else initial_state
        )
        y_scale, residual_scale = self._scales(cell, boundary, template)
        problem = _SteadyProblem(
            cell=cell,
            boundary=boundary,
            mode=mode,
            degradation=degradation,
            template=template,
            y_scale=y_scale,
            residual_scale=residual_scale,
            terms=cell.frozen_terms(T, degradation),
        )

        z = template.to_vector() / y_scale
        # Concentrations must stay positive; potentials (first two fields) and voltage may not
        sizes = [field.size for field in template.unpack_states()]
        positive = np.repeat([False, False, True, True, True, True, True], sizes)
        if mode == "current":
            # Voltage that gives the target mean current for the starting state: a
            # converged warm start then needs no iterations
            voltage_guess = self._voltage_for_current(
                cell, template, float(boundary.j), T, degradation
            )
            z = np.append(z, voltage_guess / _VOLTAGE_SCALE)
            positive = np.append(positive, False)

        # energy_balance adds couplings (each element's temperature depends on the
        # upstream elements), so it must not reuse the isothermal sparsity
        jacobian = self._problem_jacobian(
            problem, (id(cell), mode, z.size, cell.energy_balance)
        )
        z, max_residual, iterations = self._newton(
            problem.residual, z, positive, jacobian
        )

        state, voltage = problem.unpack(z)
        return SteadyStateResult(
            voltage=voltage,
            current_density=problem.local_current(state, voltage),
            cell_state=state,
            residual=max_residual,
            iterations=iterations,
        )

    def _solve_current_by_voltage(
        self,
        cell: Cell,
        boundary: BoundaryData,
        initial_state: CellState,
        degradation: np.ndarray | None,
        maxiter: int = 30,
        max_step: float = 0.05,
        max_backoffs: int = 8,
    ) -> SteadyStateResult:
        r"""
        Current-mode steady state of a cell with energy_balance, by a secant
        iteration on the voltage around voltage-mode solves (as the lumped model).

        The iteration starts at boundary.V, the voltage guess (the voltage of
        initial_state, when it is known); each voltage solve starts from the last
        state. Far above the thermoneutral voltage, a fixed voltage can have no
        steady state (the heat raises the current): a voltage step is at most
        max_step [V], and a voltage whose solve fails is moved halfway back to the
        last one that converged.

        Returns
        -------
        SteadyStateResult
            Steady state at the voltage that carries boundary.j; iterations is the
            total number of Newton iterations.

        Raises
        ------
        RuntimeError
            If the mean current does not reach boundary.j within maxiter voltages.

        Notes
        -----
        .. math:: V_{k+1} = V_k - \left(\bar{j}(V_k) - j\right) \frac{V_k - V_{k-1}}{\bar{j}(V_k) - \bar{j}(V_{k-1})}

        """
        target = float(boundary.j)
        tolerance = self.tol + 1e-9 * abs(target)
        state = initial_state
        voltage = float(boundary.V)

        operating_point = copy.copy(boundary)
        iterations = backoffs = 0
        previous: tuple[float, float] | None = None
        for _ in range(maxiter):
            operating_point.V = voltage
            try:
                result = self.solve(
                    cell,
                    operating_point,
                    "voltage",
                    initial_state=state,
                    degradation=degradation,
                )
            except RuntimeError:
                backoffs += 1
                if previous is None or backoffs > max_backoffs:
                    raise
                voltage = 0.5 * (voltage + previous[0])
                continue
            iterations += result.iterations
            state = result.cell_state
            error = float(np.mean(result.current_density)) - target
            if abs(error) <= tolerance:
                result.iterations = iterations
                return result
            if previous is None or previous[1] == error:
                # First step: the ohmic slope dj/dV = -1/R (the true slope is smaller)
                resistance = np.mean(cell.resistance(float(boundary.T), degradation))
                step = -error * resistance
            else:
                step = error * (voltage - previous[0]) / (error - previous[1])
            previous = (voltage, error)
            voltage -= float(np.clip(step, -max_step, max_step))
        raise RuntimeError(
            "Steady solver with energy_balance did not reach the mean current "
            f"{target:.6g} A/m^2 in {maxiter} voltages"
        )

    def _energy_balance_start(
        self,
        cell: Cell,
        boundary: BoundaryData,
        mode: str,
        degradation: np.ndarray | None,
        min_step: float = 1 / 64,
    ) -> tuple[CellState, float]:
        r"""
        Starting state for a cell with energy_balance, by continuation in the heat.

        The default guess has unbalanced currents, which would heat the cell far
        off. Starting from the isothermal steady state, the heat of the energy
        balance is switched on in steps (Cell._heat_scale from 0 to 1), each solved
        from the last state (and, in current mode, from its voltage); a step that
        fails is halved.

        Returns
        -------
        CellState
            Steady state with the full heat.
        float
            Its voltage [V].

        Raises
        ------
        RuntimeError
            If a step below min_step still fails.

        Notes
        -----
        .. math:: \lambda: 0 \rightarrow 1, \quad q_k \rightarrow \lambda q_k

        """
        stepped = copy.copy(cell)
        stepped.energy_balance = False
        point = copy.copy(boundary)  # carries the last voltage as the next guess
        result = self.solve(stepped, point, mode, degradation=degradation)
        state, point.V = result.cell_state, result.voltage
        stepped.energy_balance = True
        scale, step = 0.0, 1.0
        while scale < 1.0:
            trial = min(1.0, scale + step)
            stepped._heat_scale = trial
            try:
                result = self.solve(
                    stepped,
                    point,
                    mode,
                    initial_state=state,
                    degradation=degradation,
                )
                state, point.V = result.cell_state, result.voltage
            except RuntimeError:
                step /= 2
                if step < min_step:
                    raise RuntimeError(
                        "Steady solver with energy_balance did not converge: "
                        f"continuation stalled at {scale:.0%} of the heat"
                    ) from None
                continue
            scale = trial
        return state, float(point.V)

    def initial_state(
        self, cell: Cell, boundary: BoundaryData, current_density: float = 0.0
    ) -> CellState:
        r"""
        Starting guess: channel gas converted at a uniform current density, the same
        gas across each electrode and support, and zero activation overpotentials.

        With current_density = 0 (default) this is the inlet gas everywhere, the open
        circuit state. solve passes boundary.j: with fast kinetics (large gamma) the
        electrode potentials must follow the local Nernst voltage, and starting from
        the inlet gas the Newton iteration stalls (e.g. Activity 2 in
        2_degradation.ipynb at 75% fuel utilisation).

        Parameters
        ----------
        cell: Cell
            Cell model for state extraction
        boundary : BoundaryData
            Temperature [K], channel pressures [Pa], and inlet molar flows [mol/s].
        current_density : float, optional
            Guessed mean current density [A/m^2]; positive in fuel-cell operation.
            Default is 0 (open circuit).

        Returns
        -------
        CellState
            Initial cell state.

        Notes
        -----
        .. math:: n_i(x) = n_{i,in} + \frac{\nu_i\, j A}{n_e F} \frac{x}{L}

        """
        T = float(boundary.T)
        n_x = cell.elements
        n_zf, n_za = cell.electrode_fuel.elements, cell.electrode_air.elements
        n_zs = cell.grid.n_zs if cell.fuel_support is not None else 0
        # Fraction of the active area upstream of each element's outlet face
        x_faces = np.arange(1, n_x + 1) / n_x

        def channel_concentrations(flows, kinetic, pressure):
            # Faraday's law at a uniform current density, shaped (n_s, n_x)
            flows = np.asarray(flows, dtype=float)
            nu = np.zeros(flows.size)
            nu[: np.size(kinetic.nu)] = kinetic.nu
            converted = current_density * cell.area / (kinetic.n_e * F)
            local = flows[:, None] + np.outer(nu, converted * x_faces)
            # Keep every species present, also beyond full utilisation
            local = np.maximum(local, 1e-6 * flows.sum())
            return local / local.sum(axis=0) * pressure / (R * T)

        c_cf = channel_concentrations(
            boundary.n_fuel, cell.electrode_fuel.kinetic, boundary.fuel_pressure
        )
        c_ca = channel_concentrations(
            boundary.n_air, cell.electrode_air.kinetic, boundary.air_pressure
        )
        # Gas seen by the electrodes, the same across each layer
        c_f = cell.channel_electrode_concentrations(
            c_cf, boundary.n_fuel, boundary.fuel_pressure, T
        )
        c_a = cell.channel_electrode_concentrations(
            c_ca, boundary.n_air, boundary.air_pressure, T
        )

        def across(c, n_z):
            return np.repeat(c[:, None, :], n_z, axis=1)

        # Potentials on the potential grid (one node for an infinite ionic conductivity)
        n_pf = cell.electrode_fuel.potential_nodes
        n_pa = cell.electrode_air.potential_nodes
        return CellState(
            fuel_channel_concentrations=c_cf,
            fuel_pore_concentrations=across(c_f, n_zf),
            fuel_electrode_potentials=np.asarray(
                cell.electrode_fuel.kinetic.V_nernst_half(T, R * T * across(c_f, n_pf))
            ),
            air_electrode_potentials=-np.asarray(
                cell.electrode_air.kinetic.V_nernst_half(T, R * T * across(c_a, n_pa))
            ),
            air_pore_concentrations=across(c_a, n_za),
            air_channel_concentrations=c_ca,
            support_pore_concentrations=across(c_f, n_zs),
        )

    def _current_density(
        self,
        cell: Cell,
        state: CellState,
        voltage: float,
        T: float,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> np.ndarray:
        """
        Local electrolyte current density [A/m^2], shaped (n_x,).

        terms (Cell.frozen_terms at T and degradation) gives the resistance, if known.

        Returns
        -------
        np.ndarray
            Current density along the channel [A/m^2]; positive in fuel-cell operation.

        """
        psi_f, psi_a = state.fuel_electrode_potentials, state.air_electrode_potentials
        resistance = (
            cell.resistance(T, degradation) if terms is None else terms.resistance
        )
        return (-voltage - psi_f[-1] + psi_a[0]) / resistance

    @staticmethod
    def _open_circuit_voltage(state: CellState) -> float:
        """
        Voltage at which the mean current of the state is zero [V].

        Returns
        -------
        float
            Open-circuit voltage of the state [V].

        """
        psi_f, psi_a = state.fuel_electrode_potentials, state.air_electrode_potentials
        return float(np.mean(psi_a[0] - psi_f[-1]))

    @staticmethod
    def _voltage_for_current(
        cell: Cell,
        state: CellState,
        current_density: float,
        T: float,
        degradation: np.ndarray | None = None,
    ) -> float:
        r"""
        Voltage at which the state carries the given mean current density [V].

        Returns
        -------
        float
            Voltage [V].

        Notes
        -----
        .. math:: V = \overline{\psi_a^{(0)} - \psi_f^{(-1)} - j R}

        """
        psi_f, psi_a = state.fuel_electrode_potentials, state.air_electrode_potentials
        resistance = cell.resistance(T, degradation)
        return float(np.mean(psi_a[0] - psi_f[-1] - current_density * resistance))

    def _scales(
        self, cell: Cell, boundary: BoundaryData, template: CellState
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Scales for the unknowns and the residuals, in unpack_states order.

        Returns
        -------
        y_scale : np.ndarray
            Typical size of each unknown [V or mol/m^3].
        residual_scale : np.ndarray
            Converts each time derivative to a current density [A/m^2 per unit/s].

        """
        cell, T = cell, float(boundary.T)
        fuel, air, support = cell.electrode_fuel, cell.electrode_air, cell.fuel_support
        if cell.fuel_channel is None or cell.air_channel is None:
            raise ValueError("Steady solver requires fuel_channel and air_channel")

        def charge_scale(electrode):
            # C_vol * potential element thickness (the end nodes hold half of it); the
            # capacitance cancels in the steady state, and charge_balance uses 1 F/m^3
            # when it is not given
            capacitance = electrode.capacitance_volumetric or 1.0
            return capacitance * electrode.delta / electrode.potential_elements

        dz_f, dz_a = fuel.delta / fuel.elements, air.delta / air.elements
        c_ref_f = boundary.fuel_pressure / (R * T)
        c_ref_a = boundary.air_pressure / (R * T)

        def channel_scale(geometry):
            return F * geometry.width * geometry.height * geometry.length / cell.area

        support_scale = (
            0.0
            if support is None or not cell.grid.n_zs
            else F
            * support.porous_transport().epsilon
            * support.delta
            / support.elements
        )
        # psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps
        y_scales = (
            _VOLTAGE_SCALE,
            _VOLTAGE_SCALE,
            c_ref_f,
            c_ref_a,
            c_ref_f,
            c_ref_a,
            c_ref_f,
        )
        residual_scales = (
            charge_scale(fuel),
            charge_scale(air),
            F * fuel.porous_transport().epsilon * dz_f,
            F * air.porous_transport().epsilon * dz_a,
            channel_scale(cell.fuel_channel),
            channel_scale(cell.air_channel),
            support_scale,
        )
        sizes = [field.size for field in template.unpack_states()]
        return np.repeat(y_scales, sizes), np.repeat(residual_scales, sizes)

    def _newton(
        self,
        residual,
        z: np.ndarray,
        positive: np.ndarray | None = None,
        jacobian: _NewtonJacobian | None = None,
    ) -> tuple[np.ndarray, float, int]:
        """
        Damped Newton iteration with a finite-difference Jacobian.

        With reuse_jacobian the factorized Jacobian is kept while each step reduces
        the residual norm by at least _REFRESH_RATIO; a reused Jacobian whose step
        fails the line search is replaced, so only a fresh one can fail the solve.

        Parameters
        ----------
        residual : callable
            Scaled residual r(z) [A/m^2].
        z : np.ndarray
            Scaled starting guess.
        positive : np.ndarray, optional
            Boolean mask of unknowns that must stay positive (concentrations).
        jacobian : _NewtonJacobian, optional
            Jacobian kept from an earlier solve of the same problem; None starts anew.

        Returns
        -------
        z : np.ndarray
            Scaled solution.
        max_residual : float
            Largest residual at the solution [A/m^2].
        iterations : int
            Number of Newton iterations.

        """
        jacobian = _NewtonJacobian() if jacobian is None else jacobian
        r = residual(z)
        fresh = False  # whether the Jacobian was evaluated at the current z
        for iteration in range(self.maxiter + 1):
            max_residual = float(np.max(np.abs(r)))
            if max_residual <= self.tol:
                return z, max_residual, iteration
            if iteration == self.maxiter:
                break

            while True:
                if jacobian.linear is None:
                    jacobian.linear = LinearSolver(
                        jacobian.finite_difference(residual, z, r)
                    )
                    fresh = True
                step = jacobian.linear.solve(-r)
                if np.max(np.abs(step)) <= self.xtol:
                    # Converged to roundoff: stiff balances can keep the residual
                    # above tol. Only a fresh Jacobian can tell.
                    if fresh:
                        return z, max_residual, iteration
                    jacobian.linear = None
                    continue
                accepted = self._line_search(
                    residual, z, r, step, positive, 1e-8 if fresh else _STALE_MIN_STEP
                )
                if accepted is not None:
                    break
                if fresh and np.all(np.abs(step) <= _roundoff_step(z)):
                    # Smaller than the finite-difference step: at the roundoff floor
                    return z, max_residual, iteration
                if fresh and jacobian.finite_difference.last_was_dense:
                    raise RuntimeError(
                        f"Steady solver line search failed at iteration {iteration}; "
                        f"max residual {max_residual:.3g} A/m^2"
                    )
                # A reused Jacobian: evaluate it anew. A fresh grouped one may have
                # missed a nonzero: make the next one dense.
                if fresh:
                    jacobian.finite_difference.reset()
                jacobian.linear = None

            z_new, r_new = accepted
            if not self.reuse_jacobian or np.linalg.norm(
                r_new
            ) > _REFRESH_RATIO * np.linalg.norm(r):
                jacobian.linear = None
            fresh = False
            z, r = z_new, r_new

        raise RuntimeError(
            f"Steady solver did not converge in {self.maxiter} iterations; "
            f"max residual {max_residual:.3g} A/m^2"
        )

    def _line_search(
        self,
        residual,
        z: np.ndarray,
        r: np.ndarray,
        step: np.ndarray,
        positive: np.ndarray | None,
        min_alpha: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        r"""
        Backtracking along the Newton step until the residual norm decreases.

        Starts from the largest step that keeps the concentrations positive and
        halves it while it is at least min_alpha.

        Returns
        -------
        tuple[np.ndarray, np.ndarray] or None
            New unknowns and their residual, or None if no step was accepted.

        Notes
        -----
        .. math:: \|r(z + \alpha \Delta z)\| < (1 - 10^{-4}\alpha) \|r(z)\|

        """
        norm = np.linalg.norm(r)
        alpha = self._max_step(z, step, positive)
        while alpha >= min_alpha:
            z_new = z + alpha * step
            r_new = residual(z_new)
            if (
                np.all(np.isfinite(r_new))
                and np.linalg.norm(r_new) < (1 - 1e-4 * alpha) * norm
            ):
                return z_new, r_new
            alpha /= 2
        return None

    @staticmethod
    def _max_step(
        z: np.ndarray,
        step: np.ndarray,
        positive: np.ndarray | None,
        fraction: float = 0.99,
    ) -> float:
        r"""
        Largest step length (at most 1) that keeps the positive unknowns positive.

        Parameters
        ----------
        z : np.ndarray
            Current scaled unknowns.
        step : np.ndarray
            Newton step.
        positive : np.ndarray or None
            Boolean mask of unknowns that must stay positive; None means no limit.
        fraction : float, optional
            Fraction of the distance to zero that may be covered. Default is 0.99.

        Returns
        -------
        float
            Step length alpha in (0, 1].

        Notes
        -----
        .. math:: \alpha = \min\left(1, \; f \min_{i:\, \Delta z_i < 0} \frac{z_i}{-\Delta z_i}\right)

        """
        if positive is None:
            return 1.0
        # Only unknowns that are positive now and decrease along the step can cross zero
        shrinking = positive & (step < 0) & (z > 0)
        if not np.any(shrinking):
            return 1.0
        return float(min(1.0, fraction * np.min(z[shrinking] / -step[shrinking])))

    @staticmethod
    def _jacobian(residual, z: np.ndarray, r: np.ndarray) -> np.ndarray:
        """
        Forward-difference Jacobian of the residual.

        Returns
        -------
        np.ndarray
            Jacobian dr/dz, shaped (r.size, z.size).

        """
        step = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(z))
        jacobian = np.empty((r.size, z.size))
        for i in range(z.size):
            z_step = z.copy()
            z_step[i] += step[i]
            jacobian[:, i] = (residual(z_step) - r) / step[i]
        return jacobian

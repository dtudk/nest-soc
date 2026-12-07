"""
Time-integration solvers for the Cell model.
"""

from __future__ import annotations

import copy
import dataclasses
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.integrate

from nest.solvers.abstract import NestResult, Solver
from nest.solvers.jacobian import FiniteDifferenceJacobian
from nest.solvers.steadystate import SteadyStateResult, SteadyStateSolver

if TYPE_CHECKING:
    from nest.boundary import BoundaryData
    from nest.cell import Cell, CellState, FrozenTerms
    from nest.circuit import ExternalCircuit

# solve_ivp methods that accept a sparse Jacobian from a callable
_SPARSE_JACOBIAN_METHODS = ("BDF", "Radau")


class _CarriedJacobian:
    r"""
    Grouped finite-difference Jacobian of the scaled rhs, kept across segments.

    solve_ivp evaluates the Jacobian when a segment starts; the state is continuous
    over a breakpoint, so the last Jacobian of the previous segment is returned
    there, and the integrator asks for a new one only when its Newton iteration
    stalls. Later Jacobians perturb grouped columns (FiniteDifferenceJacobian).

    Notes
    -----
    .. math:: J = \partial f / \partial z
    """

    def __init__(self, rhs, finite_difference: FiniteDifferenceJacobian):
        self.rhs = rhs
        self.finite_difference = finite_difference
        self.last = None

    def for_segment(self, rhs_kwargs: dict):
        """
        Jacobian callable jac(t, z) for solve_ivp on one segment.

        Returns
        -------
        callable
            Returns the carried Jacobian on its first call, then new ones.

        """
        carried = self.last

        def jac(t, z):
            nonlocal carried
            if carried is not None:
                matrix, carried = carried, None
            else:
                matrix = self.finite_difference(
                    lambda z_: self.rhs(t, z_, **rhs_kwargs), z
                )
            self.last = matrix
            return matrix

        return jac


@dataclass
class TimeResult(NestResult):
    """
    Time-resolved solution of the cell.

    Parameters
    ----------
    voltage : np.ndarray
        Cell voltage at the output times [V], shaped (n_t,).
    current_density : np.ndarray
        Local current density at the output times [A/m^2], shaped (n_t, n_x).
    cell_state : CellState
        Cell state at the last output time.
    time : np.ndarray
        Output times, shaped (n_t,) ([s], or [h] for AsymptoticSolver).
    solution : np.ndarray
        State vectors at the output times, shaped (n_t, n_y).
    circuit : ExternalCircuit, optional
        External circuit of a TransientSolver solve, with its source voltage set;
        None without one.
    capacitor_voltage : np.ndarray, optional
        Capacitor voltage of the circuit at the output times [V], shaped (n_t,);
        None without a circuit.

    """

    voltage: np.ndarray
    current_density: np.ndarray
    time: np.ndarray
    solution: np.ndarray
    circuit: ExternalCircuit | None = None
    capacitor_voltage: np.ndarray | None = None

    @property
    def mean_current_density(self) -> np.ndarray:
        """
        Mean current density at the output times [A/m^2], shaped (n_t,).

        Returns
        -------
        np.ndarray
            Mean current density over the channel [A/m^2].

        """
        return self.current_density.mean(axis=1)

    def impedance(
        self,
        frequency: float | np.ndarray,
        start: float | None = None,
        voltage_before: float | None = None,
        current_before: float | None = None,
        voltage: np.ndarray | None = None,
    ) -> np.ndarray:
        r"""
        Impedance from the voltage and mean-current transient after a load change.

        The record is the output times from start on, as a piecewise-linear signal
        (the times may be unevenly spaced, e.g. logarithmic); its derivative is
        Fourier transformed exactly on each interval. The signals are taken constant
        after the record, so record until the cell has relaxed and resolve the
        fastest response. A small load change gives the small-signal impedance.

        Parameters
        ----------
        frequency : float or np.ndarray
            Frequencies [Hz].
        start : float, optional
            Time of the load change [s]; defaults to the first output time.
        voltage_before : float, optional
            Steady voltage before the load change [V]; defaults to the voltage at
            the last output time before start, or else at start.
        current_before : float, optional
            Steady mean current density before the load change [A/m^2]; defaults
            as voltage_before.
        voltage : np.ndarray, optional
            Measured voltage at the output times [V], shaped (n_t,), e.g. including
            an external voltage drop; defaults to the cell voltage.

        Returns
        -------
        np.ndarray
            Complex area-specific impedance [ohm m^2], shaped like frequency; NaN
            where the current is not excited.

        Notes
        -----
        .. math:: Z(f) = -\mathcal{F}\{dV/dt\} / \mathcal{F}\{d\bar{j}/dt\}

        """
        time = self.time
        voltage = self.voltage if voltage is None else np.asarray(voltage, float)
        current = self.mean_current_density
        start = float(time[0]) if start is None else float(start)
        before = np.flatnonzero(time < start)
        k = before[-1] if before.size else int(np.searchsorted(time, start))
        voltage_before = voltage[k] if voltage_before is None else voltage_before
        current_before = current[k] if current_before is None else current_before

        record = time >= start
        time = time[record] - start
        voltage, current = voltage[record], current[record]
        frequency = np.asarray(frequency, dtype=float)
        f = frequency.reshape(-1, 1)
        # Transform of a constant slope over each interval, shaped (n_f, n_t - 1)
        dt = np.diff(time)
        weight = np.exp(-1j * np.pi * f * (time[:-1] + time[1:])) * np.sinc(f * dt)
        v_star = voltage[0] - voltage_before + weight @ np.diff(voltage)
        j_star = current[0] - current_before + weight @ np.diff(current)

        excitation = abs(current[0] - current_before) + np.abs(np.diff(current)).sum()
        excited = np.abs(j_star) > 1e-12 * excitation
        Z = np.where(excited, -v_star / np.where(excited, j_star, 1.0), np.nan)
        return Z.reshape(frequency.shape)


class TimeSolver(Solver):
    """
    Abstract solver that integrates the cell state in time.

    Subclasses define rhs and build the result in solve; the integration itself
    is handled generically by _integrate.

    Parameters
    ----------
    method : str, optional
        Integration method for scipy.integrate.solve_ivp. Default is "BDF", since
        the charge balances are much faster than the gas transport (stiff).
    rtol : float, optional
        Relative tolerance. Default is 1e-6.
    atol : float or np.ndarray, optional
        Absolute tolerance; an array gives one value per unknown. Default is 1e-9.

    """

    def __init__(
        self,
        method: str = "BDF",
        rtol: float = 1e-6,
        atol: float | np.ndarray = 1e-9,
    ):
        self.method = method
        self.rtol = rtol
        self.atol = atol

    @abstractmethod
    def solve(self, cell: Cell, boundary: BoundaryData, time: np.ndarray) -> TimeResult:
        """
        Solve the given problem and return the results.

        Parameters
        ----------
        time : np.ndarray
            Output times [s], increasing.
        cell : Cell
            The cell model to be solved upon.
        boundary : BoundaryData
            The boundary to be solved.

        Returns
        -------
        TimeResult
            The results of the simulation.

        """

    @abstractmethod
    def rhs(self, t: float, y: np.ndarray, **kwargs) -> np.ndarray:
        r"""
        The right-hand side of the ODE system.

        Parameters
        ----------
        t : float
            Time [s].
        y : np.ndarray
            State vector, shaped (n_y,).
        **kwargs
            Extra arguments forwarded from _integrate (e.g. cell, boundary).

        Returns
        -------
        np.ndarray
            Time derivative of the state, shaped (n_y,).

        Notes
        -----
        .. math:: \frac{dy}{dt} = f(t, y)

        """

    def _integrate(
        self,
        time: np.ndarray,
        y0: np.ndarray,
        options: dict | None = None,
        **kwargs,
    ) -> np.ndarray:
        """
        Integrate rhs from time[0] to time[-1] and return the states at time.

        Parameters
        ----------
        time : np.ndarray
            Output times [s], increasing, shaped (n_t,).
        y0 : np.ndarray
            State at time[0], shaped (n_y,).
        options : dict, optional
            Extra keyword arguments for scipy.integrate.solve_ivp (e.g. jac,
            jac_sparsity, max_step, events); these override method, rtol and atol.
        **kwargs
            Passed to rhs on every call.

        Returns
        -------
        np.ndarray
            States at the output times, shaped (n_t, n_y).

        Raises
        ------
        RuntimeError
            If the integration fails.

        """
        time = np.asarray(time, dtype=float)
        settings = {"method": self.method, "rtol": self.rtol, "atol": self.atol}
        settings.update(options or {})

        def _local_rhs(t, y):
            return self.rhs(t, y, **kwargs)

        result = scipy.integrate.solve_ivp(
            _local_rhs,
            t_span=(time[0], time[-1]),
            y0=np.asarray(y0, dtype=float),
            t_eval=time,
            **settings,
        )
        if not result.success:
            raise RuntimeError(f"Time integration failed: {result.message}")
        return result.y.T


class TransientSolver(TimeSolver):
    r"""
    Transient solver for the resolved cell state at frozen degradation.

    The load changes much faster than the materials degrade, so the degradation
    material variables y are held constant and only the cell state (electrode
    potentials and pore, channel, and support gas) is integrated in time [s], under
    the voltage or current of the boundary (BoundaryData.V_at / j_at).

    Parameters
    ----------
    steady_solver : SteadyStateSolver, optional
        Solver for the default initial state and the scales; defaults to
        SteadyStateSolver().
    method : str, optional
        Integration method for scipy.integrate.solve_ivp. Default is "BDF" (stiff).
    rtol : float, optional
        Relative tolerance. Default is 1e-6.
    atol : float or np.ndarray, optional
        Absolute tolerance on the scaled state (0.1 V for potentials, inlet total
        concentration for gases). Default is 1e-9.

    Notes
    -----
    .. math:: \frac{dx}{dt} = f\left(x, V(t); y\right)

    With "BDF" or "Radau" the Jacobian is a grouped finite difference
    (nest.solvers.jacobian.FiniteDifferenceJacobian): the sparsity is learned once
    per cell and mode and kept between solves, and the last Jacobian of a segment
    starts the next one. A jac in options replaces it.

    """

    def __init__(
        self,
        steady_solver: SteadyStateSolver | None = None,
        method: str = "BDF",
        rtol: float = 1e-6,
        atol: float | np.ndarray = 1e-9,
    ):
        super().__init__(method=method, rtol=rtol, atol=atol)
        self.steady_solver = (
            SteadyStateSolver() if steady_solver is None else steady_solver
        )
        # Jacobian sparsity by (cell id, mode, number of unknowns), oldest first
        self._sparsity: dict[tuple, FiniteDifferenceJacobian] = {}

    def solve(
        self,
        cell: Cell,
        boundary: BoundaryData,
        time: np.ndarray,
        mode: str = "voltage",
        initial_state: CellState | None = None,
        degradation: np.ndarray | None = None,
        options: dict | None = None,
        circuit: ExternalCircuit | None = None,
    ) -> TimeResult:
        """
        Integrate the cell state in time under the boundary load.

        Parameters
        ----------
        cell : Cell
            Cell model; both electrodes need capacitance_volumetric.
        boundary : BoundaryData
            Operating point; V_at(t) is held in "voltage" mode and j_at(t) (mean
            current density [A/m^2]) in "current" mode.
        time : np.ndarray
            Output times [s], increasing.
        mode : str, optional
            "voltage" (default) or "current".
        initial_state : CellState, optional
            State at time[0]; defaults to the steady state at the load at time[0].
        degradation : np.ndarray, optional
            Frozen degradation material variables y (layout of
            Cell.degradation_by_layer); None (default) for no degradation.
        options : dict, optional
            Extra keyword arguments for scipy.integrate.solve_ivp (e.g. max_step).
        circuit : ExternalCircuit, optional
            External series circuit ("current" mode only): the cell current is then
            the circuit current, integrated in time from j_at(time[0]) * area with
            an uncharged capacitor; boundary.j sets only this initial current. A
            source_voltage of None balances the circuit at time[0]. An array atol
            then has two more values, for the current and the capacitor voltage.

        Returns
        -------
        TimeResult
            time [s]; solution: cell states at the output times, shaped (n_t, n_y),
            in CellState.to_vector layout; voltage [V], shaped (n_t,);
            current_density [A/m^2], shaped (n_t, n_x); cell_state: state at the
            last output time; with a circuit, also circuit (with its source voltage)
            and capacitor_voltage [V], shaped (n_t,).

        """
        if mode not in ("voltage", "current"):
            raise ValueError(f"mode must be 'voltage' or 'current', not {mode!r}")
        for electrode in (cell.electrode_fuel, cell.electrode_air):
            if electrode.capacitance_volumetric is None:
                raise ValueError(
                    "TransientSolver requires capacitance_volumetric on both electrodes"
                )
        if cell.energy_balance:
            raise ValueError(
                "TransientSolver does not support energy_balance: its temperature is "
                "quasi-steady (no thermal mass) and would follow the load instantly"
            )
        if circuit is not None and mode != "current":
            raise ValueError("an external circuit requires mode 'current'")
        time = np.asarray(time, dtype=float)
        t0, t1 = float(time[0]), float(time[-1])

        if initial_state is None:
            operating_point = copy.copy(boundary)
            operating_point.V = boundary.V_at(t0)
            operating_point.j = boundary.j_at(t0)
            initial_state = self.steady_solver.solve(
                cell, operating_point, mode, degradation=degradation
            ).cell_state
        y_scale, _ = self.steady_solver._scales(cell, boundary, initial_state)
        terms = cell.frozen_terms(float(boundary.T), degradation)
        y0 = initial_state.to_vector()
        n_cell = y0.size
        if circuit is not None:
            # Circuit current [A] and capacitor voltage [V] follow the cell state
            current0 = boundary.j_at(t0) * cell.area
            if circuit.source_voltage is None:
                V0 = self._voltage(
                    cell, initial_state, boundary, t0, mode, degradation, terms
                )
                circuit = dataclasses.replace(
                    circuit, source_voltage=V0 - circuit.resistance * current0
                )
            y0 = np.r_[y0, current0, 0.0]
            y_scale = np.r_[y_scale, max(abs(current0), cell.area), 0.1]

        # Restart at every boundary time point, where the load may jump or kink
        edges = np.concatenate(([t0], boundary.breakpoints(t0, t1), [t1]))
        z = y0 / y_scale
        states = []
        # The sparsity learned by earlier solves of this cell and mode is kept
        key = (id(cell), mode, z.size, circuit is not None)
        finite_difference = self._sparsity.pop(key, None) or FiniteDifferenceJacobian()
        if len(self._sparsity) >= 8:
            self._sparsity.pop(next(iter(self._sparsity)))
        self._sparsity[key] = finite_difference
        jacobian = _CarriedJacobian(self.rhs, finite_difference)
        for k, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
            inside = time[(time >= start) & (time <= end)]
            if k > 0:
                inside = inside[inside != start]  # already stored by the last segment
            segment = np.unique(np.concatenate(([start, end], inside)))
            rhs_kwargs = dict(
                cell=cell,
                boundary=boundary,
                mode=mode,
                template=initial_state,
                y_scale=y_scale,
                degradation=degradation,
                terms=terms,
                segment=(start, end),
                circuit=circuit,
            )
            segment_options = dict(options or {})
            if self.method in _SPARSE_JACOBIAN_METHODS:
                segment_options.setdefault("jac", jacobian.for_segment(rhs_kwargs))
            solution = self._integrate(segment, z, segment_options, **rhs_kwargs)
            z = solution[-1]
            states.append(solution[np.isin(segment, inside)])
        solution = np.concatenate(states) * y_scale
        solution, circuit_solution = solution[:, :n_cell], solution[:, n_cell:]

        T = float(boundary.T)
        voltage = np.empty(time.size)
        current_density = np.empty((time.size, cell.elements))
        state = initial_state
        for k, (t, y) in enumerate(zip(time, solution)):
            state = initial_state.from_vector(y)
            j = None if circuit is None else circuit_solution[k, 0] / cell.area
            voltage[k] = self._voltage(
                cell, state, boundary, t, mode, degradation, terms, j
            )
            current_density[k] = self.steady_solver._current_density(
                cell, state, voltage[k], T, degradation, terms
            )
        return TimeResult(
            voltage=voltage,
            current_density=current_density,
            cell_state=state,
            time=time,
            solution=solution,
            circuit=circuit,
            capacitor_voltage=None if circuit is None else circuit_solution[:, 1],
        )

    def rhs(self, t: float, y: np.ndarray, **kwargs) -> np.ndarray:
        r"""
        Scaled state derivative under the load at time t.

        Parameters
        ----------
        t : float
            Time [s].
        y : np.ndarray
            Scaled cell state (CellState.to_vector divided by the scales), followed
            by the circuit current and capacitor voltage with a circuit.
        **kwargs
            cell, boundary, mode, template (CellState with the field shapes),
            y_scale, degradation, segment (start, end) [s], and circuit (or None),
            forwarded from solve.

        Returns
        -------
        np.ndarray
            Scaled state derivative [1/s].

        Notes
        -----
        .. math:: \frac{dz}{dt} = f\left(z \, s, V(t); y\right) / s

        """
        cell: Cell = kwargs["cell"]
        boundary: BoundaryData = kwargs["boundary"]
        y_scale = kwargs["y_scale"]
        degradation = kwargs["degradation"]
        terms = kwargs.get("terms")
        start, end = kwargs["segment"]
        # The load inside [start, end): a jump at end belongs to the next segment
        t_load = min(t, np.nextafter(end, start))

        circuit: ExternalCircuit | None = kwargs.get("circuit")
        y = y * y_scale
        j = None
        if circuit is not None:
            y, (current, capacitor_voltage) = y[:-2], y[-2:]
            j = current / cell.area
        state = kwargs["template"].from_vector(y)
        operating_point = copy.copy(boundary)
        operating_point.V = self._voltage(
            cell, state, boundary, t_load, kwargs["mode"], degradation, terms, j
        )
        derivatives = cell._voltage_state_derivative(
            state, operating_point, degradation, terms
        ).to_vector()
        if circuit is not None:
            derivatives = np.r_[
                derivatives,
                circuit.derivatives(current, capacitor_voltage, operating_point.V),
            ]
        return derivatives / y_scale

    @staticmethod
    def _voltage(
        cell: Cell,
        state: CellState,
        boundary: BoundaryData,
        t: float,
        mode: str,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
        j: float | None = None,
    ) -> float:
        r"""
        Cell voltage at time t: the boundary voltage, or the one carrying j_at(t).

        terms (Cell.frozen_terms) gives the resistance, if known; j [A/m^2], if
        given, replaces j_at(t) (the current of an external circuit).

        Returns
        -------
        float
            Voltage [V].

        Notes
        -----
        .. math:: V = \left(\overline{\Delta\psi / R} - \bar{j}\right) / \overline{1/R}

        """
        if mode == "voltage":
            return boundary.V_at(t)
        psi_f, psi_a = state.fuel_electrode_potentials, state.air_electrode_potentials
        resistance = (
            cell.resistance(float(boundary.T), degradation)
            if terms is None
            else terms.resistance
        )
        conductance = 1 / np.asarray(resistance)
        conductance = np.broadcast_to(conductance, psi_f[-1].shape)
        j = boundary.j_at(t) if j is None else j
        return float(
            (np.mean((psi_a[0] - psi_f[-1]) * conductance) - j) / np.mean(conductance)
        )


class AsymptoticSolver(TimeSolver):
    r"""
    Quasi-steady (asymptotic) degradation solver, as the lumped Cell.solve_for_time.

    The cell relaxes much faster than its materials degrade, so at every time the
    cell state is the steady state for the current degradation material variables y,
    and only y is integrated in time:
    dy/dt = Cell.degradation_rate(steady state(y), y).

    Parameters
    ----------
    steady_solver : SteadyStateSolver, optional
        Solver for the steady state at each time; defaults to SteadyStateSolver().
    method : str, optional
        Integration method for scipy.integrate.solve_ivp. Default is "RK23", as in
        Cell.solve_for_time.
    rtol : float, optional
        Relative tolerance. Default is 1e-3 (solve_ivp default, as in Cell.solve_for_time).
    atol : float or np.ndarray, optional
        Absolute tolerance. Default is 1e-6 (solve_ivp default, as in Cell.solve_for_time).

    Notes
    -----
    .. math:: \frac{dy}{dt} = f\left(y, x_{ss}(y)\right)

    """

    def __init__(
        self,
        steady_solver: SteadyStateSolver | None = None,
        method: str = "RK23",
        rtol: float = 1e-3,
        atol: float | np.ndarray = 1e-6,
    ):
        super().__init__(method=method, rtol=rtol, atol=atol)
        self.steady_solver = (
            SteadyStateSolver() if steady_solver is None else steady_solver
        )
        self._state: CellState | None = (
            None  # last steady state, to warm-start the next
        )
        self._voltage: float | None = (
            None  # its voltage, the next guess in current mode
        )

    def solve(
        self,
        cell: Cell,
        boundary: BoundaryData,
        time: np.ndarray,
        mode: str = "current",
        initial_state: CellState | None = None,
        options: dict | None = None,
    ) -> TimeResult:
        """
        Integrate the degradation material variables in time.

        Parameters
        ----------
        time : np.ndarray
            Output times [h], increasing; the degradation models give rates per hour.
        cell : Cell
            Cell model with degradation models on its layers.
        boundary : BoundaryData
            Operating point; boundary.V is held in "voltage" mode and boundary.j
            (mean current density [A/m^2]) in "current" mode.
        mode : str, optional
            "current" (default) or "voltage".
        initial_state : CellState, optional
            Starting guess for the first steady state.
        options : dict, optional
            Extra keyword arguments for scipy.integrate.solve_ivp (e.g. events, max_step).
            An event function is called as event(t, y) with t [h] and y the material
            variables; a terminal event ends the result at the last output time reached.

        Returns
        -------
        TimeResult
            time [h]; solution: material variables y at the output times, shaped
            (n_t, n_y), in the layout of Cell.solve_for_time (pol_deg, ohm_deg, and the
            integrated power density [Wh/m^2]); voltage [V], shaped (n_t,);
            current_density [A/m^2], shaped (n_t, n_x); cell_state: steady state at the
            last output time.

        """
        if mode not in ("voltage", "current"):
            raise ValueError(f"mode must be 'voltage' or 'current', not {mode!r}")
        time = np.asarray(time, dtype=float)
        self._state = initial_state
        # A given initial state comes with boundary.V as its voltage guess
        self._voltage = None if initial_state is None else float(boundary.V)
        solution = self._integrate(
            time,
            cell.initial_degradation(),
            options,
            cell=cell,
            boundary=boundary,
            mode=mode,
        )
        # A terminal event (options["events"]) stops the integration early: keep the
        # output times reached, which are the first rows of time
        time = time[: solution.shape[0]]

        # Steady state at each output time, for the integrated material variables
        voltage = np.empty(time.size)
        current_density = np.empty((time.size, cell.elements))
        result = None
        for k, y in enumerate(solution):
            result, _ = self._steady_state(cell, boundary, mode, y)
            voltage[k] = result.voltage
            current_density[k] = result.current_density
        assert result is not None
        return TimeResult(
            voltage=voltage,
            current_density=current_density,
            cell_state=result.cell_state,
            time=time,
            solution=solution,
        )

    def rhs(self, t: float, y: np.ndarray, **kwargs) -> np.ndarray:
        r"""
        Degradation rates at the steady state for the material variables y.

        Parameters
        ----------
        t : float
            Time [h].
        y : np.ndarray
            Degradation material variables (layout of Cell.degradation_by_layer).
        **kwargs
            cell (Cell), boundary (BoundaryData), and mode ("current" or "voltage"),
            forwarded from solve.

        Returns
        -------
        np.ndarray
            dy/dt: rates of the material variables and the power density [W/m^2].

        Notes
        -----
        .. math:: \frac{dy}{dt} = f\left(y, x_{ss}(y)\right)

        """
        cell: Cell = kwargs["cell"]
        result, operating_point = self._steady_state(
            cell, kwargs["boundary"], kwargs["mode"], y
        )
        return cell.degradation_rate(result.cell_state, operating_point, y, t)

    def _steady_state(
        self, cell: Cell, boundary: BoundaryData, mode: str, y: np.ndarray
    ) -> tuple[SteadyStateResult, BoundaryData]:
        """
        Steady state for the material variables y, warm-started from the previous one.

        Returns
        -------
        SteadyStateResult
            Steady state.
        BoundaryData
            Copy of the boundary with the steady voltage and mean current density.

        """
        operating_point = copy.copy(boundary)
        warm = copy.copy(boundary)
        if mode == "current" and self._voltage is not None:
            warm.V = self._voltage  # boundary.V is only a guess in current mode
        try:
            result = self.steady_solver.solve(
                cell, warm, mode, initial_state=self._state, degradation=y
            )
        except RuntimeError:
            if self._state is None:
                raise
            # The previous state can be a poor guess after a large step: start over
            result = self.steady_solver.solve(
                cell, operating_point, mode, degradation=y
            )
        self._state, self._voltage = result.cell_state, float(result.voltage)
        operating_point.V = float(result.voltage)
        operating_point.j = float(np.mean(result.current_density))
        return result, operating_point

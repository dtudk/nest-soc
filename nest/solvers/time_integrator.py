"""
Time-integration solvers for the Cell model.
"""

import copy
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.integrate

from nest.solvers.abstract import NestResult, Solver
from nest.solvers.steadystate import SteadyStateResult, SteadyStateSolver

if TYPE_CHECKING:
    from nest.boundary import BoundaryData
    from nest.cell import Cell, CellState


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

    """

    voltage: np.ndarray
    current_density: np.ndarray
    time: np.ndarray
    solution: np.ndarray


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
    pass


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
        solution = self._integrate(
            time,
            cell.initial_degradation(),
            options,
            cell=cell,
            boundary=boundary,
            mode=mode,
        )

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
        try:
            result = self.steady_solver.solve(
                cell, operating_point, mode, initial_state=self._state, degradation=y
            )
        except RuntimeError:
            if self._state is None:
                raise
            # The previous state can be a poor guess after a large step: start over
            result = self.steady_solver.solve(
                cell, operating_point, mode, degradation=y
            )
        self._state = result.cell_state
        operating_point.V = float(result.voltage)
        operating_point.j = float(np.mean(result.current_density))
        return result, operating_point

import copy
from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from nest.boundary import BoundaryData
from nest.cell import Cell, CellState, FrozenTerms
from nest.solvers.abstract import NestResult, Solver
from nest.solvers.steadystate import SteadyStateSolver


@dataclass
class FrequencyResult(NestResult):
    """
    Result of a frequency-domain (impedance) simulation.
    """

    frequency: npt.NDArray[np.float64]
    impedance: npt.NDArray[np.complex128]

    @property
    def admittance(self) -> npt.NDArray[np.complex128]:
        return 1 / self.impedance

    @property
    def real(self) -> npt.NDArray[np.float64]:
        return self.impedance.real

    @property
    def imag(self) -> npt.NDArray[np.float64]:
        return self.impedance.imag

    @property
    def imaginary(self) -> npt.NDArray[np.float64]:
        return self.imag

    @property
    def magnitude(self) -> npt.NDArray[np.float64]:
        return np.abs(self.impedance)

    @property
    def phase(self) -> npt.NDArray[np.float64]:
        """Phase angle in degrees."""
        return np.angle(self.impedance, deg=True)

    @property
    def nyquist(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """(Re Z, -Im Z) for a Nyquist plot."""
        return self.real, -self.imag

    @property
    def bode(
        self,
    ) -> tuple[
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ]:
        """((f, abs(Z)), (f, phase)) for a Bode plot."""
        return (self.frequency, self.magnitude), (self.frequency, self.phase)


class FrequencySolver(Solver):
    @abstractmethod
    def solve(
        self,
        cell: Cell,
        boundary: BoundaryData,
        frequency: float | np.ndarray,
        cell_state: CellState | None = None,
        degradation: np.ndarray | None = None,
    ) -> FrequencyResult:
        """
        Frequency Solver method
        """


class ImpendanceSolver(FrequencySolver):
    """
    Impdance Solver
    """

    def __init__(self, steady_solver: SteadyStateSolver | None = None):
        self.steady_solver = (
            SteadyStateSolver() if steady_solver is None else steady_solver
        )

    @staticmethod
    def _step(x: np.ndarray | float) -> np.ndarray:
        """
        Forward-difference step for each scaled unknown.

        Returns
        -------
        np.ndarray
            Step size, same shape as x.

        """
        return np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x))

    @staticmethod
    def _derivative(
        cell: Cell,
        boundary: BoundaryData,
        state: CellState,
        z: np.ndarray,
        voltage: float,
        y_scale: np.ndarray,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> np.ndarray:
        """
        Scaled state derivative at scaled state z and voltage.

        Returns
        -------
        np.ndarray
            dz/dt [1/s], shaped (n,).

        """
        operating_point = copy.copy(boundary)
        operating_point.V = voltage
        derivatives = cell._voltage_state_derivative(
            state.from_vector(z * y_scale), operating_point, degradation, terms
        )
        return derivatives.to_vector() / y_scale

    def _mean_current(
        self,
        cell: Cell,
        boundary: BoundaryData,
        state: CellState,
        z: np.ndarray,
        voltage: float,
        y_scale: np.ndarray,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> float:
        """
        Mean current density at scaled state z and voltage.

        Returns
        -------
        float
            Mean current density [A/m^2]; positive in fuel-cell operation.

        """
        return float(
            np.mean(
                self.steady_solver._current_density(
                    cell,
                    state.from_vector(z * y_scale),
                    voltage,
                    float(boundary.T),
                    degradation,
                    terms,
                )
            )
        )

    def _get_jacobian(
        self,
        cell: Cell,
        boundary: BoundaryData,
        state: CellState,
        y_scale: np.ndarray,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> np.ndarray:
        r"""
        State Jacobian A of the scaled state derivative.

        Returns
        -------
        np.ndarray
            A [1/s], shaped (n, n).

        Notes
        -----
        .. math:: A_{ik} = \partial \dot z_i / \partial z_k
        """
        z, voltage = state.to_vector() / y_scale, float(boundary.V)
        f0 = self._derivative(
            cell, boundary, state, z, voltage, y_scale, degradation, terms
        )
        step = self._step(z)
        jacobian = np.empty((z.size, z.size))
        for k in range(z.size):
            z_step = z.copy()
            z_step[k] += step[k]
            f = self._derivative(
                cell, boundary, state, z_step, voltage, y_scale, degradation, terms
            )
            jacobian[:, k] = (f - f0) / step[k]
        return jacobian

    def _get_gradient(
        self,
        cell: Cell,
        boundary: BoundaryData,
        state: CellState,
        y_scale: np.ndarray,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> np.ndarray:
        r"""
        Voltage gradient B of the scaled state derivative.

        Returns
        -------
        np.ndarray
            B [1/(V s)], shaped (n,).

        Notes
        -----
        .. math:: B_i = \partial \dot z_i / \partial V
        """
        z, voltage = state.to_vector() / y_scale, float(boundary.V)
        step = float(self._step(voltage))
        f0 = self._derivative(
            cell, boundary, state, z, voltage, y_scale, degradation, terms
        )
        f = self._derivative(
            cell, boundary, state, z, voltage + step, y_scale, degradation, terms
        )
        return (f - f0) / step

    def _get_state_to_current(
        self,
        cell: Cell,
        boundary: BoundaryData,
        state: CellState,
        y_scale: np.ndarray,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> np.ndarray:
        r"""
        Sensitivity C of the mean current density to the scaled state.

        Returns
        -------
        np.ndarray
            C [A/m^2], shaped (n,).

        Notes
        -----
        .. math:: C_k = \partial \bar{j} / \partial z_k
        """
        z, voltage = state.to_vector() / y_scale, float(boundary.V)
        j0 = self._mean_current(
            cell, boundary, state, z, voltage, y_scale, degradation, terms
        )
        step = self._step(z)
        gradient = np.empty(z.size)
        for k in range(z.size):
            z_step = z.copy()
            z_step[k] += step[k]
            j = self._mean_current(
                cell, boundary, state, z_step, voltage, y_scale, degradation, terms
            )
            gradient[k] = (j - j0) / step[k]
        return gradient

    def _get_voltage_to_current(
        self,
        cell: Cell,
        boundary: BoundaryData,
        state: CellState,
        y_scale: np.ndarray,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> float:
        r"""
        Direct sensitivity D of the mean current density to the voltage.

        Returns
        -------
        float
            D [A/(m^2 V)].

        Notes
        -----
        .. math:: D = \partial \bar{j} / \partial V
        """
        z, voltage = state.to_vector() / y_scale, float(boundary.V)
        step = float(self._step(voltage))
        j0 = self._mean_current(
            cell, boundary, state, z, voltage, y_scale, degradation, terms
        )
        j = self._mean_current(
            cell, boundary, state, z, voltage + step, y_scale, degradation, terms
        )
        return (j - j0) / step

    @staticmethod
    def _transfer(
        A: np.ndarray, B: np.ndarray, C: np.ndarray, omega: np.ndarray
    ) -> np.ndarray:
        r"""
        State part of the transfer function at all angular frequencies.

        One batched linear solve over a stack of (n_omega, n, n) matrices.

        Returns
        -------
        np.ndarray
            Transfer function, complex, shaped (n_omega,).

        Notes
        -----
        .. math:: C (i\omega I - A)^{-1} B
        """
        identity = np.eye(A.shape[0])
        systems = 1j * omega[:, None, None] * identity - A  # (n_omega, n, n)
        rhs = np.broadcast_to(B[:, None], (omega.size, B.size, 1))  # (n_omega, n, 1)
        return np.linalg.solve(systems, rhs)[..., 0] @ C

    def _get_current(
        self,
        cell: Cell,
        boundary: BoundaryData,
        cell_state: CellState,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> np.ndarray:
        """
        Local current density along the channel at boundary.V.

        Returns
        -------
        np.ndarray
            Current density [A/m^2], shaped (n_x,); positive in fuel-cell operation.

        """
        return self.steady_solver._current_density(
            cell,
            cell_state,
            float(boundary.V),
            float(boundary.T),
            degradation,
            terms,
        )

    def solve(
        self,
        cell: Cell,
        boundary: BoundaryData,
        frequency: float | np.ndarray,
        cell_state: CellState | None = None,
        degradation: np.ndarray | None = None,
    ) -> FrequencyResult:
        r"""
        Small-signal impedance around the steady state at boundary.V.

        Parameters
        ----------
        cell : Cell
            Cell model.
        boundary : BoundaryData
            Operating point; boundary.V is the DC voltage [V].
        frequency : float or np.ndarray
            Frequencies [Hz].
        cell_state : CellState, optional
            Steady state at boundary.V; solved with steady_solver when None.
        degradation : np.ndarray, optional
            Frozen degradation material variables (layout of
            Cell.degradation_by_layer); None (default) for no degradation.

        Returns
        -------
        FrequencyResult
            Area-specific impedance [ohm m^2], positive real part at low frequency.

        Notes
        -----
        .. math:: Z(\omega) = -\left[C (i\omega I - A)^{-1} B + D\right]^{-1}
        """
        if cell.energy_balance:
            raise ValueError(
                "ImpendanceSolver does not support energy_balance: its temperature is "
                "quasi-steady (no thermal mass) and would follow the excitation "
                "instantly"
            )
        frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
        omega = 2 * np.pi * frequency
        voltage = float(boundary.V)
        terms = cell.frozen_terms(float(boundary.T), degradation)

        if cell_state is None:
            solution = self.steady_solver.solve(
                cell, boundary, "voltage", degradation=degradation
            )
            cell_state = solution.cell_state
            current = solution.current_density
        else:
            current = self._get_current(
                cell,
                boundary,
                cell_state,
                degradation,
                terms,
            )

        y_scale, _ = self.steady_solver._scales(cell, boundary, cell_state)
        args = (cell, boundary, cell_state, y_scale, degradation, terms)
        state_jacobian = self._get_jacobian(*args)
        voltage_gradient = self._get_gradient(*args)
        state_converter = self._get_state_to_current(*args)
        voltage_converter = self._get_voltage_to_current(*args)

        transfer = self._transfer(
            state_jacobian, voltage_gradient, state_converter, omega
        )
        # Fuel-cell current is positive, so the sign flips to the usual Z > 0 convention
        admittance = -(transfer + voltage_converter)

        return FrequencyResult(
            voltage=voltage,
            current_density=current,
            cell_state=cell_state,
            frequency=frequency,
            impedance=(1 / admittance).astype(np.complex128),
        )

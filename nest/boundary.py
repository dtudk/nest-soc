"""
Provide data object for solving problems and transfering information for degradation.
"""

import numpy as np
from enum import Enum


class Mode(Enum):
    """
    Operating mode of the cell: which electrical quantity is controlled.
    """

    CURRENT = "current"
    """Galvanostatic: the current density is imposed, the voltage is solved for."""
    VOLTAGE = "voltage"
    """Potentiostatic: the voltage is imposed, the current density is solved for."""

    def __str__(self) -> str:
        return self.value

    def is_current(self) -> bool:
        return self == Mode.CURRENT

    def is_voltage(self) -> bool:
        return self == Mode.VOLTAGE


# @dataclass
class BoundaryData:
    """
    Boundary data for solving initial value ODE.

    Parameters
    ----------
    V : float or numpy.ndarray
        voltage (fix or guess) [V]; an array is given at the time points
    j : float or numpy.ndarray
        current density (fix or guess) [A/m^2]; an array is given at the time points
    n_fuel : numpy.ndarray
        molar flow rate - fuel [mol/s]
    n_air : numpy.ndarray
        molar flow rate - air [mol/s]
    T : float
        temperature [K]
    P : float
        pressure [Pa]
    fuel_pressure : float, optional
        Fuel-side pressure [Pa]; defaults to P at initialization.
    air_pressure : float, optional
        Air-side pressure [Pa]; defaults to P at initialization.
    time : numpy.ndarray, optional
        Increasing times [s] at which an array V or j is given; None (default) for a
        constant load.
    interpolation : str, optional
        "linear" (default) or "previous" (piecewise constant) between the time points.

    Notes
    -----
    V and j may be floats (constant) or arrays shaped like time; V_at and j_at give
    their value at any time, holding the end values outside the time range.

    """

    # u: float | np.ndarray
    # mode: Mode
    # time: np.ndarray | None = None
    # n_fuel: np.ndarray | list = np.zeros(1)
    # n_air: np.ndarray | list = np.zeros(1)
    # T: float | np.ndarray  = 25 + 273.15
    # P: float | np.ndarray = 1e5
    # fuel_pressure: float | np.ndarray | None = None
    # air_pressure: float | np.ndarray | None = None

    def __init__(
        self,
        V: float | np.ndarray | list = 1,
        j: float | np.ndarray | list = 0,
        n_fuel: np.ndarray | list = np.zeros(1),
        n_air: np.ndarray | list = np.zeros(1),
        T: float = 25 + 273.15,
        P: float = 1e5,
        fuel_pressure: float | None = None,
        air_pressure: float | None = None,
        time: np.ndarray | list | None = None,
        interpolation: str = "linear",
    ):
        fuel_pressure = P if fuel_pressure is None else fuel_pressure
        air_pressure = P if air_pressure is None else air_pressure
        if interpolation not in ("linear", "previous"):
            raise ValueError(
                f"interpolation must be 'linear' or 'previous', not {interpolation!r}"
            )
        if time is not None:
            time = np.asarray(time, dtype=float)
            if time.ndim != 1 or np.any(np.diff(time) <= 0):
                raise ValueError("time must be one-dimensional and increasing")
        for name, value in (("V", V), ("j", j)):
            if np.ndim(value) == 0:
                continue
            if time is None:
                raise ValueError(f"an array {name} requires time")
            if np.shape(value) != time.shape:
                raise ValueError(f"{name} must have the same shape as time")
        self.V: float | np.ndarray = (
            float(np.asarray(V)) if np.ndim(V) == 0 else np.asarray(V, dtype=float)
        )
        self.j: float | np.ndarray = (
            float(np.asarray(j)) if np.ndim(j) == 0 else np.asarray(j, dtype=float)
        )
        self.time = time
        self.interpolation = interpolation
        self.n_fuel = np.array(n_fuel)
        self.n_air = np.array(n_air)
        self.T = T
        self.P = P
        self.fuel_pressure = fuel_pressure
        self.air_pressure = air_pressure

    def _value_at(self, value, t: float) -> float:
        """
        Value of a constant or time-dependent load at time t.

        Returns
        -------
        float
            The constant, or the value interpolated at t.

        """
        if np.ndim(value) == 0:
            return float(value)
        assert self.time is not None
        value = np.asarray(value, dtype=float)
        if self.interpolation == "linear":
            return float(np.interp(t, self.time, value))
        index = np.searchsorted(self.time, t, side="right") - 1
        return float(value[max(int(index), 0)])

    def V_at(self, t: float) -> float:
        """
        Voltage at time t [V].

        Parameters
        ----------
        t : float
            Time [s].

        Returns
        -------
        float
            Voltage [V].

        """
        return self._value_at(self.V, t)

    def j_at(self, t: float) -> float:
        """
        Mean current density at time t [A/m^2].

        Parameters
        ----------
        t : float
            Time [s].

        Returns
        -------
        float
            Mean current density [A/m^2].

        """
        return self._value_at(self.j, t)

    def breakpoints(self, t0: float, t1: float) -> np.ndarray:
        """
        Time points strictly between t0 and t1, where the load may jump or kink.

        Parameters
        ----------
        t0, t1 : float
            Start and end times [s].

        Returns
        -------
        np.ndarray
            Time points [s]; empty for a constant load.

        """
        if self.time is None:
            return np.empty(0)
        return self.time[(self.time > t0) & (self.time < t1)]

    def Ps_fuel(self) -> np.ndarray:
        """
        Partial pressure for fuel side [Pa].

        Returns
        -------
        numpy.ndarray
            Partial pressure of each fuel-side species [Pa]
        """
        return np.array([n / sum(self.n_fuel) * self.P for n in self.n_fuel])

    def Ps_air(self) -> np.ndarray:
        """
        Partial pressure for air side [Pa].

        Returns
        -------
        numpy.ndarray
            Partial pressure of each air-side species [Pa]
        """
        return np.array([n / sum(self.n_air) * self.P for n in self.n_air])


#     def _u_at(self, t: float | np.ndarray) -> float | np.ndarray:
#         """
#         Controlled input u at time t: called, constant, or interpolated.
#
#         Parameters
#         ----------
#         t : float | np.ndarray
#             Time [s]
#
#         Returns
#         -------
#         float | np.ndarray
#             Voltage [V] or mean current density [A/m^2], depending on the mode
#         """
#         if callable(self.u):
#             return self.u(t)
#         if np.ndim(self.u) == 0:  # constant
#             return self.u if np.ndim(t) == 0 else np.full(np.shape(t), self.u, dtype=float)
#         if self.time is None:
#             raise ValueError("u is an array; set time to interpolate it")
#         # Linear interpolation; holds the first/last value outside the time range
#         return np.interp(t, self.time, self.u)


#     @property
#     def voltage(self) -> float | np.ndarray:
#         return self.V
#     @property
#     def V(self) -> float | np.ndarray:
#         if not self.mode.is_voltage():
#             raise ValueError("Boundary data is not set up for voltage mode")
#         if callable(self.u):
#             raise ValueError("Voltage depends on time; use voltage_at(t) t instead")
#         return self.u
#
#     @voltage.setter
#     def voltage(self, value: float | np.ndarray | Callable | tuple[np.ndarray, np.ndarray]) -> None:
#         """
#         Set voltage.
#
#         Parameters
#         ----------
#         value : float | np.ndarray | Callable | tuple[np.ndarray, np.ndarray]
#             Voltage [V]; if callable, it is a function of time [s]
#             If tuple, the first element is the time [s] and the second the voltage [V].
#             In this case, the voltage is interpolated.
#         """
#         # float/array: constant; callable: u(t); (time, values): interpolated
#         self.time = None
#         if isinstance(value, tuple):
#             self.time, value = (np.asarray(v, dtype=float) for v in value)
#         self.mode, self.u = Mode.VOLTAGE, value
#
#     def voltage_at(self, t: float | np.ndarray) -> float | np.ndarray:
#         """
#         Voltage at time t [V].
#
#         Parameters
#         ----------
#         t : float | np.ndarray
#             Time [s]
#
#         Returns
#         -------
#         float | np.ndarray
#             Voltage [V]
#         """
#         if not self.mode.is_voltage():
#             raise ValueError("Boundary data is not set up for voltage mode")
#         return self._u_at(t)
#
#     @property
#     def current(self) -> float | np.ndarray:
#         return self.j
#     @property
#     def j(self) -> float | np.ndarray:
#         if not mode.is_current():
#             raise ValueError("Boundary data is not set up for current mode")
#         if callable(self.u):
#                 raise ValueError("Current depends on time; use current_at(t) t instead")
#         return self.u
#
#     def current_at(self, t: float | np.ndarray) -> float | np.ndarray:
#         """
#         Mean current density at time t [A/m^2].
#
#         Parameters
#         ----------
#         t : float | np.ndarray
#             Time [s]
#
#         Returns
#         -------
#         float | np.ndarray
#             Mean current density [A/m^2]
#         """
#         if not self.mode.is_current():
#             raise ValueError("Boundary data is not set up for current mode")
#         return self._u_at(t)
#
#         @current.setter
#         def current(self, value: float | np.ndarray | Callable | tuple[np.ndarray, np.ndarray]) -> None:
#             self.time = None
#             if isinstance(value, tuple):
#                 self.time, value = (np.asarray(v, dtype=float) for v in value)
#             self.mode, self.u = Mode.CURRENT, value

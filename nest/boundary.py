"""
Provide data object for solving problems and transfering information for degradation.
"""
import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Callable


class Mode(Enum):
    CURRENT = "current"
    VOLTAGE = "voltage"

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
    V : float
        voltage (fix or guess) [V]
    j : float
        current density (fix or guess) [A/m^2]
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
        V: float = 1,
        j: float = 0,
        n_fuel: np.ndarray | list = np.zeros(1),
        n_air: np.ndarray | list = np.zeros(1),
        T: float = 25 + 273.15,
        P: float = 1e5,
        fuel_pressure: float | None = None,
        air_pressure: float | None = None,
    ):
        fuel_pressure = P if fuel_pressure is None else fuel_pressure
        air_pressure = P if air_pressure is None else air_pressure
        self.V = V
        self.j = j
        self.n_fuel = np.array(n_fuel)
        self.n_air = np.array(n_air)
        self.T = T
        self.P = P
        self.fuel_pressure = fuel_pressure
        self.air_pressure = air_pressure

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

    def _u_at(self, t: float | np.ndarray) -> float | np.ndarray:
        """
        Controlled input u at time t: called, constant, or interpolated.

        Parameters
        ----------
        t : float | np.ndarray
            Time [s]

        Returns
        -------
        float | np.ndarray
            Voltage [V] or mean current density [A/m^2], depending on the mode
        """
        if callable(self.u):
            return self.u(t)
        if np.ndim(self.u) == 0:  # constant
            return self.u if np.ndim(t) == 0 else np.full(np.shape(t), self.u, dtype=float)
        if self.time is None:
            raise ValueError("u is an array; set time to interpolate it")
        # Linear interpolation; holds the first/last value outside the time range
        return np.interp(t, self.time, self.u)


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

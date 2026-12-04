"""Protocol definitions for fast transient simulations,
i.e., voltage ramps and current interruptions."""

from dataclasses import dataclass
from collections.abc import Callable
from math import expm1

from ._deprecation import deprecated

__all__ = ["voltage_ramp", "current_interrupt"]


@dataclass(frozen=True)
class _Protocol:
    """Voltage or current command with an optional transition time [s]."""

    value_at_time: Callable[[float], float]
    control_mode: str = "voltage"
    change_time: float | None = None
    current_before: float | None = None

    def __call__(self, t: float) -> float:
        return self.value_at_time(t)


@deprecated(
    "nest.eis.voltage_ramp is deprecated; use BoundaryData(V=..., time=...) with "
    "nest.solvers.time_integrator.TransientSolver instead."
)
def voltage_ramp(
    initial: float,
    final: float,
    tau: float,
    start: float = 0.0,
) -> _Protocol:
    r"""Create an exponential voltage ramp.

    .. math ::
        V_0 - (V_f - V_0)\exp\left\{\frac{t}{\tau}\right\}

    Parameters
    ----------
    initial, final : float
        Initial and target voltages [V].
    tau : float
        Exponential time constant [s].
    start : float, optional
        Time at which the ramp begins [s].

    Returns
    -------
    _Protocol
        Voltage command and transition time.

    """
    return _Protocol(
        lambda t: initial - (final - initial) * expm1(-max(t - start, 0.0) / tau),
        change_time=start if initial != final else None,
    )


@deprecated(
    "nest.eis.current_interrupt is deprecated; use BoundaryData(j=..., time=..., "
    'interpolation="previous") with nest.solvers.time_integrator.TransientSolver '
    "instead."
)
def current_interrupt(
    current_before: float,
    at: float = 0.0,
) -> _Protocol:
    r"""Interrupt the mean current density. (Heavy side function)

    .. math ::
        \overline{i}H_{t_at}(t)

    Parameters
    ----------
    current_before : float
        Current density before interruption [A/m²].
    at : float, optional
        Time at which the interruption occurs [s].

    Returns
    -------
    _Protocol
        Current command and interruption time.

    """
    return _Protocol(
        lambda t: current_before if t < at else 0.0,
        control_mode="current",
        change_time=at,
        current_before=current_before,
    )

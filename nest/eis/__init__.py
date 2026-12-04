"""
Distributed electrochemical and gas-transport model.

Deprecated: use Cell with nest.solvers (SteadyStateSolver, TransientSolver,
ImpendanceSolver) instead.
"""

import warnings

warnings.warn(
    "nest.eis is deprecated; use Cell with nest.solvers (SteadyStateSolver, "
    "TransientSolver, ImpendanceSolver) instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .model import Model  # noqa: E402  # ty: ignore[deprecated]
from .circuit import ExternalCircuit  # noqa: E402  # ty: ignore[deprecated]
from .solver import solve_steady, solve_transient  # noqa: E402  # ty: ignore[deprecated]
from .protocol import voltage_ramp, current_interrupt  # noqa: E402  # ty: ignore[deprecated]
from .impedance import impedance  # noqa: E402  # ty: ignore[deprecated]
from .postprocess import plot_impedance, plot_transient, save_results  # noqa: E402  # ty: ignore[deprecated]

__all__ = [
    "Model",
    "solve_steady",
    "solve_transient",
    "voltage_ramp",
    "current_interrupt",
    "ExternalCircuit",
    "impedance",
    "plot_impedance",
    "plot_transient",
    "save_results",
]

"""Distributed electrochemical and gas-transport model."""

from .model import Model
from .circuit import ExternalCircuit
from .solver import solve_steady, solve_transient
from .protocol import voltage_ramp, current_interrupt
from .impedance import impedance, impedance_function
from .postprocess import plot_impedance, plot_transient, save_results

__all__ = [
    "Model",
    "solve_steady",
    "solve_transient",
    "voltage_ramp",
    "current_interrupt",
    "ExternalCircuit",
    "impedance",
    "impedance_function",
    "plot_impedance",
    "plot_transient",
    "save_results",
]

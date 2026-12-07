# Annotations use names imported only for type checking: keep them unevaluated
# (Python < 3.14 evaluates them eagerly)
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from nest.boundary import BoundaryData
    from nest.cell import Cell, CellState


@dataclass
class NestResult:
    """
    Class to store the results of a NEST simulation.
    """

    voltage: float | np.ndarray
    current_density: float | np.ndarray
    cell_state: CellState


class Solver(ABC):
    """
    Abstract solver for the cell model.

    Notes
    -----
    Every solver takes the cell and its boundary first; each solver may add its own
    arguments after them (e.g. SteadyStateSolve.solve(cell, boundary, mode) and
    TimeSolver.solve(cell, boundary, time)).

    """

    @abstractmethod
    def solve(
        self, cell: Cell, boundary: BoundaryData, *args: Any, **kwargs: Any
    ) -> NestResult:
        """
        Solve the given problem and return the results.

        Parameters
        ----------
        cell : Cell
            The cell model to be solved upon.
        boundary : BoundaryData
            The boundary conditions to be solved.
        *args, **kwargs
            Solver-specific arguments.

        Returns
        -------
        NestResult
            The results of the simulation.
        """

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
    @abstractmethod
    def solve(self, cell: Cell, boundary: BoundaryData) -> NestResult:
        """
        Solve the given problem and return the results.

        Parameters
        ----------
        cell : Cell
            The cell model to be solved upon.
        boundary : Boundary
            The boundar to be solved.

        Returns
        -------
        NestResult
            The results of the simulation.
        """

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nest.boundary import BoundaryData
from nest.cell import Cell, CellState

if TYPE_CHECKING:
    import numpy as np

@dataclass
class NestResult:
    """
    Class to store the results of a NEST simulation.
    """
    time: float | np.ndarray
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

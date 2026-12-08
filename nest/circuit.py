"""
External electrical circuit in series with the cell.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExternalCircuit:
    r"""
    Series RLC circuit that carries the cell current, e.g. in a non-ideal interrupt.

    The open switch is the capacitance; the source voltage is constant.

    Parameters
    ----------
    inductance : float
        Inductance of the current path [H].
    wiring_resistance : float
        Resistance of the wiring [ohm].
    shunt_resistance : float
        Resistance of the current shunt [ohm].
    capacitance : float
        Capacitance of the open switch [F].
    source_voltage : float, optional
        Source voltage opposing the cell [V]; None (default) balances the circuit
        at the start of the transient (no current change while the capacitor is
        uncharged), see TransientSolver.solve.

    Notes
    -----
    .. math:: L \frac{dI}{dt} = V - V_s - (R_w + R_s) I - V_C, \quad C \frac{dV_C}{dt} = I

    """

    inductance: float
    wiring_resistance: float
    shunt_resistance: float
    capacitance: float
    source_voltage: float | None = None

    @property
    def resistance(self) -> float:
        """Total series resistance, wiring plus shunt [ohm]."""
        return self.wiring_resistance + self.shunt_resistance

    def derivatives(
        self, current: float, capacitor_voltage: float, cell_voltage: float
    ) -> tuple[float, float]:
        r"""
        Time derivatives of the circuit current and the capacitor voltage.

        Parameters
        ----------
        current : float or np.ndarray
            Current, positive in fuel-cell operation [A].
        capacitor_voltage : float or np.ndarray
            Capacitor voltage [V].
        cell_voltage : float or np.ndarray
            Cell voltage [V].

        Returns
        -------
        tuple
            dI/dt [A/s] and dV_C/dt [V/s].

        Notes
        -----
        .. math:: L \frac{dI}{dt} = V - V_s - (R_w + R_s) I - V_C

        """
        if self.source_voltage is None:
            raise ValueError("source_voltage is not set")
        dcurrent = (
            cell_voltage
            - self.source_voltage
            - self.resistance * current
            - capacitor_voltage
        ) / self.inductance
        return dcurrent, current / self.capacitance

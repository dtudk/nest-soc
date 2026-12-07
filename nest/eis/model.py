"""Gas transport and electrochemistry at constant temperature, with co-flow channels."""

from __future__ import annotations

import numpy as np

from nest.boundary import BoundaryData
from nest.cell import Cell
from nest.constants import R
from nest.layers import interface_flux

from ._deprecation import deprecated

__all__ = ["Model"]


class _Grid:
    """Uniform finite-volume grids for the channels, electrodes, and support."""

    def __init__(
        self,
        length,
        fuel_thickness,
        air_thickness,
        n_x,
        n_zf,
        n_za,
        support_thickness,
        n_zs,
        air_length,
    ):
        def _uniform_grid(length, n):
            """Return equally spaced faces, centers, and spacing [m].

            Returns
            -------
            faces : numpy.ndarray
                Face coordinates [m].
            centers : numpy.ndarray
                Cell-center coordinates [m].
            spacing : float
                Uniform cell width [m]; 0 when n is 0.

            """
            faces = np.linspace(0.0, length, n + 1)
            centers = (faces[:-1] + faces[1:]) / 2
            return faces, centers, length / n if n else 0.0

        self.x_faces, self.x, self.dx = _uniform_grid(length, n_x)
        self.x_air_faces, self.x_air, self.dx_air = _uniform_grid(air_length, n_x)
        self.z_fuel_faces, self.z_fuel, self.dz_fuel = _uniform_grid(
            fuel_thickness, n_zf
        )
        self.z_air_faces, self.z_air, self.dz_air = _uniform_grid(air_thickness, n_za)
        self.z_support_faces, self.z_support, self.dz_support = _uniform_grid(
            support_thickness, n_zs
        )


@deprecated(
    "nest.eis.Model is deprecated; use Cell with "
    "nest.solvers.steadystate.SteadyStateSolver instead."
)
class Model:
    """Cell equations for steady and transient solvers.

    Voltage is air minus fuel; current is positive in fuel-cell operation.

    Parameters
    ----------
    cell : Cell
        Geometry and materials; electrode conductivities must be effective ionic values.
    boundary : BoundaryData
        Temperature [K], pressure [Pa], and inlet flows [mol/s].
    n_x : int
        Number of cells along each channel.
    n_zf, n_za : int
        Number of cells across the fuel and air electrodes.
    n_zs : int, optional
        Number of support cells. Default is 6; ignored for zero support thickness.

    Notes
    -----
    Fuel runs from channel to electrolyte; air runs from electrolyte to channel.

    """

    def __init__(
        self,
        cell: Cell,
        boundary: BoundaryData,
        n_x: int,
        n_zf: int,
        n_za: int,
        n_zs: int = 6,
    ):
        self.cell, self.boundary = cell, boundary
        support = cell.fuel_support
        support_thickness = 0.0 if support is None else support.delta
        self.n_x, self.n_zf, self.n_za = n_x, n_zf, n_za
        self.n_zs = n_zs if support_thickness > 0 else 0
        self.T = float(boundary.T)

        if cell.fuel_channel is None or cell.air_channel is None:
            raise ValueError(
                "EIS model requires cell.fuel_channel and cell.air_channel"
            )
        self.fuel_channel, self.air_channel = cell.fuel_channel, cell.air_channel

        fuel, air = cell.electrode_fuel, cell.electrode_air
        self.grid = _Grid(
            self.fuel_channel.length,
            fuel.delta,
            air.delta,
            n_x,
            n_zf,
            n_za,
            support_thickness,
            self.n_zs,
            self.air_channel.length,
        )
        self.support_transport = (
            fuel.porous_transport() if support is None else support.porous_transport()
        )
        self.width_active = cell.area / self.fuel_channel.length
        self.fuel_pressure = boundary.fuel_pressure
        self.air_pressure = boundary.air_pressure

        for name, electrode in (("fuel", fuel), ("air", air)):
            if electrode.capacitance_volumetric is None:
                raise ValueError(
                    f"EIS model requires capacitance_volumetric on the {name} electrode"
                )
            if np.isinf(electrode.conductivity.sigma0):
                raise ValueError(
                    f"EIS model requires a finite ionic conductivity on the {name} electrode"
                )

        self.sigma_f = float(fuel.conductivity.sigma(self.T))
        self.sigma_a = float(air.conductivity.sigma(self.T))

        # Electrolyte layers only: the potential nodes next to the electrolyte sit on
        # its faces (vertex-centred, Layer.charge_balance)
        self.resistance = sum(
            layer.delta / layer.conductivity.sigma(self.T) for layer in cell.electrolyte
        )

        self.c_in_f, self.u_in_f = self._inlet_conditions(
            boundary.n_fuel, self.fuel_pressure, self.fuel_channel
        )
        self.c_in_a, self.u_in_a = self._inlet_conditions(
            boundary.n_air, self.air_pressure, self.air_channel
        )
        self._shapes = (
            (n_zf + 1, n_x),
            (n_za + 1, n_x),  # Electrode potentials, on the element faces
            (2, n_zf, n_x),
            (2, n_za, n_x),  # Electrode concentrations
            (2, n_x),
            (2, n_x),
            (2, self.n_zs, n_x),  # Channels and support
        )
        self._indices = np.cumsum([np.prod(shape) for shape in self._shapes])[:-1]

    def _inlet_conditions(self, molar_flows, pressure, geometry):
        """Convert species molar flows to inlet concentrations and velocity.

        Parameters
        ----------
        molar_flows : array_like
            Species molar flows [mol/s].
        pressure : float
            Channel pressure [Pa].
        geometry : ChannelGeometry
            Channel width and height [m].

        Returns
        -------
        concentration : ndarray
            Species concentrations [mol/m^3] from the ideal-gas law.
        velocity : float
            Gas velocity [m/s] through the channel cross-section.

        """
        molar_flows = np.asarray(molar_flows, dtype=float)
        total_flow = molar_flows.sum()
        total_concentration = pressure / (R * self.T)
        concentration = molar_flows / total_flow * total_concentration
        velocity = total_flow / (total_concentration * geometry.width * geometry.height)
        return concentration, velocity

    def pack_state(self, *fields: np.ndarray) -> np.ndarray:
        """Flatten the state fields into one vector.

        Parameters
        ----------
        *fields : ndarray
            psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps, in that order.

        Returns
        -------
        y : ndarray
            One-dimensional state vector.

        """
        return np.concatenate([np.asarray(v, dtype=float).ravel() for v in fields])

    def unpack_state(self, y: np.ndarray) -> tuple[np.ndarray, ...]:
        """View the state vector as separate fields.

        Parameters
        ----------
        y : ndarray
            State vector in pack_state order.

        Returns
        -------
        psi_f, psi_a : ndarray
            Electronic-minus-ionic potential [V] on the element faces, shaped
            (n_zf + 1, n_x) and (n_za + 1, n_x).
        c_pf, c_pa : ndarray
            Electrode gas [mol/m^3], shaped (2, n_zf, n_x) and (2, n_za, n_x).
        c_cf, c_ca : ndarray
            Channel gas [mol/m^3], each shaped (2, n_x).
        c_ps : ndarray
            Support gas [mol/m^3], shaped (2, n_zs, n_x).

        """
        return tuple(
            v.reshape(shape)
            for v, shape in zip(np.split(np.asarray(y), self._indices), self._shapes)
        )

    def initial_state(self) -> np.ndarray:
        """Initialize with inlet gas conditions and zero activation overpotentials.

        Returns
        -------
        y : ndarray
            State vector in pack_state order.

        """
        c_pf = np.broadcast_to(self.c_in_f[:, None, None], self._shapes[2])
        c_pa = np.broadcast_to(self.c_in_a[:, None, None], self._shapes[3])
        c_cf = np.broadcast_to(self.c_in_f[:, None], self._shapes[4])
        c_ca = np.broadcast_to(self.c_in_a[:, None], self._shapes[5])
        c_ps = np.broadcast_to(self.c_in_f[:, None, None], self._shapes[6])
        psi_f = self.cell.electrode_fuel.kinetic.V_nernst_half(
            self.T, R * self.T * self.c_in_f[:, None, None]
        ) * np.ones(self._shapes[0])
        psi_a = -self.cell.electrode_air.kinetic.V_nernst_half(
            self.T, R * self.T * self.c_in_a[:, None, None]
        ) * np.ones(self._shapes[1])
        return self.pack_state(psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps)

    def current_density(self, y: np.ndarray, voltage: float) -> np.ndarray:
        """Calculate local current density passing through the electrolyte.

        Parameters
        ----------
        y : ndarray
            State vector in pack_state order.
        voltage : float
            Voltage [V].

        Returns
        -------
        current : ndarray
            Current density [A/m^2], shaped (n_x,); positive in fuel-cell operation.

        """
        psi_f, psi_a = self.unpack_state(y)[:2]
        return (-voltage - psi_f[-1] + psi_a[0]) / self.resistance

    def overpotentials(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calculate activation overpotentials from local equilibrium potentials.

        Parameters
        ----------
        y : ndarray
            State vector in pack_state order.

        Returns
        -------
        eta_f, eta_a : ndarray
            Fuel and air overpotentials [V] at the gas nodes (cell centres), shaped
            (n_zf, n_x) and (n_za, n_x), with the potential interpolated from the
            element faces (Layer.potential_at_gas_nodes). Electrolyte-adjacent values
            are eta_f[-1] and eta_a[0].

        """
        psi_f, psi_a, c_pf, c_pa, *_ = self.potentials_at_gas_nodes(y)
        eta_f = psi_f - self.cell.electrode_fuel.kinetic.V_nernst_half(
            self.T, R * self.T * c_pf
        )
        eta_a = psi_a + self.cell.electrode_air.kinetic.V_nernst_half(
            self.T, R * self.T * c_pa
        )
        return eta_f, eta_a

    def potentials_at_gas_nodes(self, y: np.ndarray) -> tuple[np.ndarray, ...]:
        """View the state with the electrode potentials at the gas nodes.

        Parameters
        ----------
        y : ndarray
            State vector in pack_state order.

        Returns
        -------
        tuple of ndarray
            As unpack_state, with psi_f and psi_a interpolated from the element faces
            to the gas nodes, shaped (n_zf, n_x) and (n_za, n_x).

        """
        psi_f, psi_a, *rest = self.unpack_state(y)
        return (
            self.cell.electrode_fuel.potential_at_gas_nodes(psi_f, self.n_zf),
            self.cell.electrode_air.potential_at_gas_nodes(psi_a, self.n_za),
            *rest,
        )

    def voltage_for_current(self, y: np.ndarray, current_density: float = 0.0) -> float:
        """Calculate voltage for a given state and mean current.

        Parameters
        ----------
        y : ndarray
            State vector in pack_state order.
        current_density : float, optional
            Mean current density [A/m^2]. Default is 0 (open circuit).

        Returns
        -------
        voltage : float
            Voltage [V].

        """
        psi_f, psi_a = self.unpack_state(y)[:2]
        return float(np.mean(psi_a[0] - psi_f[-1]) - current_density * self.resistance)

    def time_derivatives(self, t: float, y: np.ndarray, voltage: float) -> np.ndarray:
        r"""Evaluate the coupled electrochemical and gas conservation equations.

        Parameters
        ----------
        t : float
            Time [s]; required by the solver interface.
        y : ndarray
            State vector in pack_state order.
        voltage : float
            Applied cell voltage [V].

        Returns
        -------
        dy : ndarray
            State derivatives [V/s and mol/(m^3 s)].

        Notes
        -----
        Electrode charge: :math:`C_{vol} \frac{d\psi}{dt} = \frac{dj_{ion}}{dz} - i_F`.

        Porous gas: :math:`\epsilon \frac{dc}{dt} = -\frac{dN}{dz} + S`.

        Channel gas: :math:`\frac{dc}{dt} = -\frac{d(u c)}{dx} - (w_{active}/A_{channel}) N`.

        """
        psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps = self.unpack_state(y)
        fuel, air, T = self.cell.electrode_fuel, self.cell.electrode_air, self.T

        # Channel gas seen by the electrodes: mean of each element's inlet and outlet face
        c_cf_electrode = self.cell.channel_electrode_concentrations(
            c_cf, self.boundary.n_fuel, self.fuel_pressure, T
        )
        c_ca_electrode = self.cell.channel_electrode_concentrations(
            c_ca, self.boundary.n_air, self.air_pressure, T
        )

        # Electrolyte current density [A/m²].
        current = self.current_density(y, voltage)

        # Electrode charge balances and Faradaic species sources.
        dpsi_f_dt, fuel_source = fuel.charge_balance(
            psi_f, c_pf, T, 1, end_current=current
        )
        dpsi_a_dt, air_source = air.charge_balance(
            psi_a, c_pa, T, -1, start_current=current
        )

        # Fuel-side gas transport, with or without a support layer.
        support = self.cell.fuel_support
        if self.n_zs and support is not None:
            support_to_fuel_flux = interface_flux(
                support, fuel, c_ps, c_pf, T, fuel.kinetic.gas
            )
            dc_ps_dt, flux_s = support.gas_balance(
                c_ps,
                T,
                fuel.kinetic.gas,
                channel_concentrations=c_cf_electrode,
                end_flux=support_to_fuel_flux,
            )
            dc_pf_dt, _ = fuel.gas_balance(
                c_pf,
                T,
                fuel.kinetic.gas,
                fuel_source,
                start_flux=support_to_fuel_flux,
            )
            fuel_channel_flux = flux_s[:, 0]
        else:
            dc_ps_dt = np.empty_like(c_ps)
            dc_pf_dt, flux_f_gas = fuel.gas_balance(
                c_pf,
                T,
                fuel.kinetic.gas,
                fuel_source,
                channel_concentrations=c_cf_electrode,
            )
            fuel_channel_flux = flux_f_gas[:, 0]

        # Air-side porous gas transport; the air source sign is reversed.
        dc_pa_dt, flux_a_gas = air.gas_balance(
            c_pa,
            T,
            air.kinetic.gas,
            -air_source,
            channel_concentrations=c_ca_electrode,
            channel_at_start=False,
        )
        air_channel_flux = -flux_a_gas[:, -1]

        # Channel gas conservation.
        dc_cf_dt = self.cell.channel_gas_balance(
            self.fuel_channel,
            c_cf,
            fuel_channel_flux,
            self.boundary.n_fuel,
            self.fuel_pressure,
            T,
        )
        dc_ca_dt = self.cell.channel_gas_balance(
            self.air_channel,
            c_ca,
            air_channel_flux,
            self.boundary.n_air,
            self.air_pressure,
            T,
        )

        return self.pack_state(
            dpsi_f_dt,
            dpsi_a_dt,
            dc_pf_dt,
            dc_pa_dt,
            dc_cf_dt,
            dc_ca_dt,
            dc_ps_dt,
        )

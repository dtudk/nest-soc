"""
Module providing classes and functions for creating the differential equation problem.
"""

from dataclasses import dataclass
import numpy as np
from abc import ABC, abstractmethod

from nest.constants import R
from nest.layers import Layer, interface_flux
from nest.boundary import BoundaryData
from nest.properties import Mixture

# Temperature range [K] of Cell.temperature_profile, inside the NASA polynomial data
_TEMPERATURE_LIMITS = (300.0, 3000.0)


@dataclass(frozen=True)
class ChannelGeometry:
    """
    Channel dimensions, independent of the cell active area.

    Parameters
    ----------
    length : float
        Channel length [m].
    width : float
        Channel width [m].
    height : float
        Channel height [m].

    """

    length: float
    width: float
    height: float


# Gas-phase reactions: not in the resolved model yet (Cell.reactions is not used).
class Reaction(ABC):
    """
    Reaction model for advection flow.

    Parameters
    ----------
    k : float
        kinetic rate constant [mol/m2]
    E : float
        activation energy for temperature dependency [J/mol.K]
    nu : np.ndarray
        stoichiometric factors for reaction and expected gas mixture [-]
    index : np.ndarray
        array indexes for species to match internal reaction rate equations [-]

    """

    def __init__(self, k: float, E: float, nu: np.ndarray, index: np.ndarray):
        self.k = k
        self.E = E
        self.nu = nu
        self.index = index

    def rate_T(self, T: float):
        """
        Reaction rate constant for specific temperature [mol/m2].

        Parameters
        ----------
        T : float
            temperature [K]

        Returns
        -------
        float
            Reaction rate constant at temperature T [mol/m2]

        """
        return self.k * np.exp(-self.E / (R * T))

    @abstractmethod
    def rate(self, T: float, Ps: np.ndarray, gases: Mixture | None = None):
        """
        Kinetic reaction rate [mol/m2].

        Parameters
        ----------
        T: float
            temperature [K]
        Ps: np.ndarray
            partial pressures for each specie [Pa]
        gases: Mixture
            information on gas mixture components

        Returns
        -------
        float
            Kinetic reaction rate [mol/m2]

        """
        return 0

    def dn(self, T: float, Ps: np.ndarray):
        """
        Mole flow variation from reaction [mol/s].

        Parameters
        ----------
        T: float
            temperature [K]
        Ps: np.ndarray
            partial pressure for each specie [Pa]

        Returns
        -------
        numpy.ndarray
            Mole flow variation for each specie [mol/s]

        """
        return self.nu * self.rate(T, Ps)

    def source(self, T, Ps):
        nu = self.nu.reshape(-1, *[1] * (Ps.ndim - 1))
        return nu * self.rate(T, Ps)



class NoReaction(Reaction):
    """
    Default class without reaction.
    """

    def __init__(self):
        self.k = 0
        self.E = 0
        self.nu = np.array([0])
        self.index = np.array([0])

    def rate(self, T, Ps):
        return np.zeros(Ps.shape[1:])


class WaterGasShift(Reaction):
    """
    Water gas shift reaction.

    Notes
    -----
    * The original reaction assumes homogenous reaction along porous media [mol/m3].
    * Here the reaction is assumed to be heterogenous [mol/m2] by multiplying a thickness length [m] to the kinetic rate.
    * The user defines the thickness based on the size of the support layer.

    References
    ----------
    1. https://doi.org/10.1016/j.ijheatmasstransfer.2004.04.010

    """

    def rate(self, T, Ps):
        H2, H2O, CO2, CO = self.index
        P = Ps.sum(axis=0)
        x = Ps / P
        Z = 1000 / T - 1
        K_eq = np.exp(-0.2935*Z**3 + 0.6351*Z**2 + 4.1788*Z + 0.3169)
        return self.rate_T(T) * (x[CO]*x[H2O] - x[H2]*x[CO2] / K_eq) * P**2


@dataclass
class CellState:
    """
    Cell state fields; shapes use n_s species, n_z cells across a layer, n_x along the channel.

    Parameters
    ----------
    fuel_channel_concentrations, air_channel_concentrations : np.ndarray
        Channel gas [mol/m^3], shaped (n_s, n_x).
    fuel_pore_concentrations, air_pore_concentrations : np.ndarray
        Electrode gas [mol/m^3], shaped (n_s, n_z, n_x).
    fuel_electrode_potentials, air_electrode_potentials : np.ndarray
        Electronic-minus-ionic potential [V], shaped (n_p, n_x), on the element
        faces across the electrode (Layer.potential_nodes): row 0 and row -1 are the
        electrode faces, psi_f[-1] and psi_a[0] those at the electrolyte.
    support_pore_concentrations : np.ndarray
        Support gas [mol/m^3], shaped (n_s, n_zs, n_x).

    """

    fuel_channel_concentrations: np.ndarray
    fuel_pore_concentrations: np.ndarray
    fuel_electrode_potentials: np.ndarray
    air_electrode_potentials: np.ndarray
    air_pore_concentrations: np.ndarray
    air_channel_concentrations: np.ndarray
    support_pore_concentrations: np.ndarray

    def unpack_states(self) -> tuple[np.ndarray, ...]:
        """
        State fields in solver order.

        Returns
        -------
        tuple[np.ndarray, ...]
            psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps

        """
        return (
            self.fuel_electrode_potentials,
            self.air_electrode_potentials,
            self.fuel_pore_concentrations,
            self.air_pore_concentrations,
            self.fuel_channel_concentrations,
            self.air_channel_concentrations,
            self.support_pore_concentrations,
        )

    def to_vector(self) -> np.ndarray:
        """
        Flatten the state into one vector, in unpack_states order.

        Returns
        -------
        np.ndarray
            One-dimensional state vector.

        """
        return np.concatenate(
            [np.asarray(field, dtype=float).ravel() for field in self.unpack_states()]
        )

    def from_vector(self, y: np.ndarray) -> "CellState":
        """
        Build a state with the same field shapes as this one from a flat vector.

        Parameters
        ----------
        y : np.ndarray
            One-dimensional state vector, in unpack_states order.

        Returns
        -------
        CellState
            State with the values of y.

        """
        y = np.asarray(y)
        parts = []
        start = 0
        for field in self.unpack_states():
            shape = np.shape(field)
            end = start + int(np.prod(shape))
            parts.append(y[start:end].reshape(shape))
            start = end
        psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps = parts
        return CellState(
            fuel_channel_concentrations=c_cf,
            fuel_pore_concentrations=c_pf,
            fuel_electrode_potentials=psi_f,
            air_electrode_potentials=psi_a,
            air_pore_concentrations=c_pa,
            air_channel_concentrations=c_ca,
            support_pore_concentrations=c_ps,
        )


@dataclass(frozen=True)
class FrozenTerms:
    """
    Model terms fixed by the temperature and the degradation material variables.

    A solver that evaluates the cell many times at one temperature and frozen
    degradation computes them once (Cell.frozen_terms) and passes them on.

    Parameters
    ----------
    T : float
        Temperature [K] the terms were computed at.
    resistance : float or np.ndarray
        Cell.resistance(T, degradation) [ohm m^2].
    pol_factor_fuel, pol_factor_air : np.ndarray or None
        Exchange-current factors of the electrodes (Layer.pol_factor); None
        without polarization degradation.

    """

    T: float
    resistance: float | np.ndarray
    pol_factor_fuel: np.ndarray | None
    pol_factor_air: np.ndarray | None


@dataclass
class Grid:
    """
    Grid sizes of the resolved cell model.

    Parameters
    ----------
    n_zf, n_za : int
        Gas nodes across the fuel and air electrodes.
    n_x : int
        Elements along the channels.
    n_zs : int
        Gas nodes across the fuel support (0 without support).
    n_pf, n_pa : int, optional
        Potential nodes across the fuel and air electrodes, on the element faces;
        default n_zf + 1 and n_za + 1 (1 for an infinite ionic conductivity, see
        Layer.potential_nodes).

    """

    n_zf: int
    n_za: int
    n_x: int
    n_zs: int
    n_pf: int | None = None
    n_pa: int | None = None

    def __post_init__(self):
        self.n_pf = self.n_zf + 1 if self.n_pf is None else self.n_pf
        self.n_pa = self.n_za + 1 if self.n_pa is None else self.n_pa

    def unpack(self) -> tuple[int, ...]:
        return (self.n_zf, self.n_za, self.n_x)

    def state_shapes(self, fuel_species: int, air_species: int) -> tuple[int, ...]:
        assert self.n_pf is not None and self.n_pa is not None
        psi_f_n = self.n_x * self.n_pf
        psi_a_n = self.n_x * self.n_pa
        c_pf_n = self.n_x * self.n_zf * fuel_species
        c_pa_n = self.n_x * self.n_za * air_species
        c_cf_n = self.n_x * fuel_species
        c_ca_n = self.n_x * air_species
        c_ps_n = self.n_x * self.n_zs * fuel_species
        return (psi_f_n, psi_a_n, c_pf_n, c_pa_n, c_cf_n, c_ca_n, c_ps_n)

    def state_len(self, fuel_species: int, air_species: int) -> int:
        return sum(self.state_shapes(fuel_species, air_species))


class Cell:
    """
    Electrochemical cell model.

    Parameters
    ----------
    area : float
        cell active area [m^2]
    electrode_fuel : Layer
        fuel-side electrode layer
    electrolyte : tuple[Layer, ...]
        tuple of electrolyte-like layers
    electrode_air : Layer
        air-side electrode layer
    elements : int, optional
        number of elements used in finite-element method
    fuel_channel : ChannelGeometry, optional
        Fuel-channel length, width, and height [m].
    air_channel : ChannelGeometry, optional
        Air-channel length, width, and height [m].
    fuel_support : Layer, optional
        Fuel support; None means no support.
        delta is the support thickness [m].
        transport defines porosity, tortuosity, and pore diameter [m].
        The support is used for gas transport only.
    energy_balance : bool, optional
        If True, the temperature along the cell follows an adiabatic energy
        balance: the heat released in each element, j*A*(V_thermoneutral - V),
        heats the fuel and air flows. If False (default), the cell is isothermal.
        The temperature is quasi-steady (no thermal mass; Cell.temperature_profile),
        so SteadyStateSolver and AsymptoticSolver support it, while TransientSolver
        and ImpendanceSolver do not.

    Notes
    -----
    The resolved model handles the special case of an infinite ionic conductivity in
    an electrode (Conductivity(sigma0=np.inf), the default, as in the lumped model):
    the electrode potential is then uniform across the thickness, with one node per
    element (Layer.potential_nodes), while the gas in the pores stays resolved.
    With a finite conductivity the potential nodes sit on the element faces across
    the electrode (vertex-centred), the outer ones on the electrode faces, while the
    gas nodes sit at the element centres; Cell.resistance is then the electrolyte
    alone.
    Area-based kinetics (gamma) without tpb_density are spread evenly over the
    thickness, so electrodes defined as for the lumped model can be used directly.

    """

    def __init__(
        self,
        area: float,
        electrode_fuel: Layer,
        electrolyte: tuple[Layer, ...],
        electrode_air: Layer,
        elements: int = 10,
        reactions: tuple[Reaction] = (NoReaction(),),
        delta_channel=0.001,
        fuel_channel: ChannelGeometry | None = None,
        air_channel: ChannelGeometry | None = None,
        fuel_support: Layer | None = None,
        energy_balance: bool = False,
    ):
        self.area = area
        self.electrode_fuel = electrode_fuel
        self.electrolyte = electrolyte
        self.electrode_air = electrode_air
        self.elements = elements
        self.reactions = reactions
        self.delta_channel = delta_channel
        self.fuel_channel = fuel_channel
        self.air_channel = air_channel
        self.fuel_support = fuel_support
        self.energy_balance = energy_balance
        # Fraction of the heat in Cell.temperature_profile; below 1 only while
        # SteadyStateSolver switches the energy balance on in steps (continuation)
        self._heat_scale = 1.0

    @property
    def grid(self) -> Grid:
        """
        Grid sizes of the resolved model, from the current layers.

        Returns
        -------
        Grid
            Gas and potential nodes across the layers and elements along the channels.

        """
        return Grid(
            self.electrode_fuel.elements,
            self.electrode_air.elements,
            self.elements,
            0 if self.fuel_support is None else self.fuel_support.elements,
            n_pf=self.electrode_fuel.potential_nodes,
            n_pa=self.electrode_air.potential_nodes,
        )

    def V_nernst(self, T: float, Ps_fuel: np.ndarray, Ps_air: np.ndarray) -> float:
        """
        Thermodynamic voltage (reversible limit) [V].

        Parameters
        ----------
        T : float
            Temperature [K]
        Ps_fuel : np.ndarray
            Partial pressure for fuel side [Pa]
        Ps_air : np.ndarray
            Partial pressure for air side [Pa]

        Returns
        -------
        float
            Thermodynamic (Nernst) voltage [V]

        """
        return -(
            self.electrode_fuel.kinetic.V_nernst_half(T, Ps_fuel)
            + self.electrode_air.kinetic.V_nernst_half(T, Ps_air)
        )

    def build_extraction(self, temperature: float) -> tuple[np.ndarray, float]:
        r"""
        Linear map from the flat state and voltage to the local current density.

        Parameters
        ----------
        temperature : float
            Temperature [K]

        Returns
        -------
        c : np.ndarray
            Extraction matrix [S/m^2], shaped (n_x, state length), for the
            CellState.to_vector layout.
        d : float
            Voltage coefficient [S/m^2].

        Notes
        -----
        .. math:: j = c\,y + d\,V = \frac{\psi_a^{(0)} - \psi_f^{(-1)} - V}{R}

        """
        fuel_species = len(self.electrode_fuel.kinetic.gas)
        air_species = len(self.electrode_air.kinetic.gas)
        grid = self.grid
        psi_f_n = grid.state_shapes(fuel_species, air_species)[0]
        state_len = grid.state_len(fuel_species, air_species)
        n_x, n_pf = grid.n_x, grid.n_pf
        assert n_pf is not None
        conductance = 1 / float(self.resistance(temperature))

        x = np.arange(n_x)
        c = np.zeros((n_x, state_len))
        c[x, (n_pf - 1) * n_x + x] = -conductance  # psi_f[-1]: last fuel row
        c[x, psi_f_n + x] = conductance  # psi_a[0]: first air row
        return c, -conductance

    def resistance(
        self, temperature: float | np.ndarray, degradation: np.ndarray | None = None
    ) -> float | np.ndarray:
        r"""
        Ohmic area-specific resistance of the electrolyte layers [ohm m^2].

        The electrode potential nodes next to the electrolyte sit on its faces
        (Layer.potential_nodes), so the ionic resistance of the electrodes stays in
        their charge balances.

        Parameters
        ----------
        temperature : float or numpy.ndarray
            Temperature [K]; an array gives one resistance per element.
        degradation : numpy.ndarray, optional
            Degradation material variables y (layout of Cell.degradation_by_layer);
            the ohm_deg values thicken the electrolyte layers, giving one resistance
            per element. None (default) uses the beginning-of-life values.

        Returns
        -------
        float or numpy.ndarray
            Area-specific resistance [ohm m^2]

        Notes
        -----
        .. math:: R = \sum_k \frac{\delta_k}{\sigma_k}
        """
        ohm_deg = self.degradation_by_layer(degradation)["electrolyte"]
        return sum(
            layer.asr(temperature) if m is None else layer.asr(temperature, ohm_deg=m)
            for layer, m in zip(self.electrolyte, ohm_deg)
        )

    def current_density(
        self, state: CellState | np.ndarray, voltage: float, temperature: float
    ) -> np.ndarray:
        """
        Local current density through the electrolyte [A/m^2].

        Parameters
        ----------
        state : CellState or np.ndarray
            Cell state, or its flat vector from CellState.to_vector.
        voltage : float
            Cell voltage, air minus fuel [V]
        temperature : float
            Temperature [K]

        Returns
        -------
        np.ndarray
            Current density along the channel [A/m^2], shaped (n_x,);
            positive in fuel-cell operation.

        """
        y = state.to_vector() if isinstance(state, CellState) else np.asarray(state)
        c, d = self.build_extraction(temperature)
        return c @ y + d * voltage

    def frozen_terms(
        self, T: float, degradation: np.ndarray | None = None
    ) -> FrozenTerms:
        """
        Terms of the cell model fixed by the temperature and degradation.

        Parameters
        ----------
        T : float
            Temperature [K].
        degradation : numpy.ndarray, optional
            Degradation material variables y (layout of Cell.degradation_by_layer).

        Returns
        -------
        FrozenTerms
            Resistance and electrode exchange-current factors.

        """
        by_layer = self.degradation_by_layer(degradation)
        return FrozenTerms(
            T=float(T),
            resistance=self.resistance(float(T), degradation),
            pol_factor_fuel=self.electrode_fuel.pol_factor(by_layer["fuel"]),
            pol_factor_air=self.electrode_air.pol_factor(by_layer["air"]),
        )

    def temperature_profile(
        self,
        state: CellState,
        boundary: BoundaryData,
        degradation: np.ndarray | None = None,
    ) -> np.ndarray:
        r"""
        Temperature at the element faces along the channel [K].

        With energy_balance, the heat released in each element heats the fuel and
        air flows leaving it (adiabatic, quasi-steady: no thermal mass), as in the
        lumped model; each element is at the temperature of its inlet face. The
        flows follow from the local currents of the state (Faraday's law).
        Without energy_balance, the inlet temperature everywhere.

        Parameters
        ----------
        state : CellState
            Cell state; its electrode potentials give the local currents.
        boundary : BoundaryData
            Voltage [V], inlet temperature [K], and inlet molar flows [mol/s].
        degradation : numpy.ndarray, optional
            Degradation material variables y (layout of Cell.degradation_by_layer).

        Returns
        -------
        np.ndarray
            Face temperatures [K], shaped (n_x + 1,): the inlet, then the outlet of
            each element. Element k is at the temperature of face k.

        Notes
        -----
        .. math:: T_{k+1} = T_k + \frac{j_k A_k \left(V_{tn}(T_k) - V\right)}{\sum_i \dot{n}_i c_{p,i}(T_k)}

        """
        n_x = self.elements
        faces = np.full(n_x + 1, float(boundary.T))
        if not self.energy_balance:
            return faces
        fuel, air = self.electrode_fuel, self.electrode_air
        voltage = float(boundary.V)
        driving = (
            -voltage
            - state.fuel_electrode_potentials[-1]
            + state.air_electrode_potentials[0]
        )
        element_area = self.area / n_x
        fuel_flows = np.asarray(boundary.n_fuel, dtype=float)
        air_flows = np.asarray(boundary.n_air, dtype=float)
        for k in range(n_x):
            T = faces[k]
            resistance = np.broadcast_to(self.resistance(T, degradation), (n_x,))[k]
            current = driving[k] / resistance
            # Flows leaving the element (Faraday's law), as Cell.dn_fuel / Cell.dn_air
            fuel_flows = fuel_flows + fuel.kinetic.mol_flux(current) * element_area
            air_flows = air_flows + air.kinetic.mol_flux(current) * element_area
            heat_capacity = self.heat_capacity_flow(
                fuel.kinetic.gas, fuel_flows, T
            ) + self.heat_capacity_flow(air.kinetic.gas, air_flows, T)
            heat = (
                self._heat_scale
                * current
                * element_area
                * (self.V_thermoneutral(T) - voltage)
            )
            # Guard for unconverged states (e.g. Newton trial steps), whose currents
            # can be far off: keep the temperature where the gas properties are defined
            faces[k + 1] = np.clip(T + heat / heat_capacity, *_TEMPERATURE_LIMITS)
        return faces

    def local_current(
        self,
        state: CellState,
        boundary: BoundaryData,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> np.ndarray:
        r"""
        Electrolyte current density of each element at boundary.V [A/m^2].

        Parameters
        ----------
        state : CellState
            Cell state.
        boundary : BoundaryData
            Voltage [V], inlet temperature [K], and inlet molar flows [mol/s].
        degradation : numpy.ndarray, optional
            Degradation material variables y (layout of Cell.degradation_by_layer).
        terms : FrozenTerms, optional
            Cell.frozen_terms at the inlet temperature; gives the resistance without
            energy_balance.

        Returns
        -------
        np.ndarray
            Current density [A/m^2], shaped (n_x,); positive in fuel-cell operation.

        Notes
        -----
        .. math:: j_k = \frac{\psi_{a,k}^{(0)} - \psi_{f,k}^{(-1)} - V}{R(T_k)}

        """
        driving = (
            -float(boundary.V)
            - state.fuel_electrode_potentials[-1]
            + state.air_electrode_potentials[0]
        )
        if self.energy_balance:
            T = self.temperature_profile(state, boundary, degradation)[:-1]
            return driving / self.resistance(T, degradation)
        T = float(boundary.T)
        if terms is None or terms.T != T:
            terms = self.frozen_terms(T, degradation)
        return driving / terms.resistance

    def reaction_source(self, c, T):
        Ps = c * R * T
        return sum(r.source(T, Ps) for r in self.reactions)

    def _voltage_state_derivative(
        self,
        state: CellState,
        boundary: BoundaryData,
        degradation: np.ndarray | None = None,
        terms: FrozenTerms | None = None,
    ) -> CellState:
        r"""
        Time derivatives of the cell state at the boundary voltage.

        Parameters
        ----------
        state : CellState
            Current cell state.
        boundary : BoundaryData
            Voltage (air minus fuel) [V], temperature [K], channel pressures [Pa],
            and inlet molar flows [mol/s].
        degradation : numpy.ndarray, optional
            Degradation material variables y (layout of Cell.degradation_by_layer):
            pol_deg scales the electrode exchange currents and ohm_deg thickens the
            electrolyte layers. None (default): no degradation.
        terms : FrozenTerms, optional
            Cell.frozen_terms(T, degradation), computed once by a solver that calls
            this repeatedly; recomputed when missing or at another temperature.

        Returns
        -------
        CellState
            State derivatives [V/s and mol/(m^3 s)].

        Notes
        -----
        .. math:: \frac{dy}{dt} = f(y, V)

        """
        if self.fuel_channel is None or self.air_channel is None:
            raise ValueError("Transient model requires fuel_channel and air_channel")
        T_inlet = float(boundary.T)
        fuel, air, support = self.electrode_fuel, self.electrode_air, self.fuel_support
        psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps = state.unpack_states()

        if terms is None or terms.T != T_inlet:
            terms = self.frozen_terms(T_inlet, degradation)

        # Temperature of the elements (T) and of the channel faces (T_faces): the inlet
        # temperature, or the energy-balance profile (Cell.temperature_profile)
        if self.energy_balance:
            T_faces = self.temperature_profile(state, boundary, degradation)
            T = T_faces[:-1]
            resistance = self.resistance(T, degradation)
        else:
            T = T_faces = T_inlet
            resistance = terms.resistance

        # Channel gas seen by the electrodes: mean of each element's inlet and outlet face
        c_cf_electrode = self.channel_electrode_concentrations(
            c_cf, boundary.n_fuel, boundary.fuel_pressure, T_inlet
        )
        c_ca_electrode = self.channel_electrode_concentrations(
            c_ca, boundary.n_air, boundary.air_pressure, T_inlet
        )

        # Electrolyte current density [A/m^2]; positive in fuel-cell operation.
        current = (-boundary.V - psi_f[-1] + psi_a[0]) / resistance

        # Electrode charge balances and Faradaic species sources.
        dpsi_f_dt, fuel_source = fuel.charge_balance(
            psi_f, c_pf, T, 1, end_current=current, pol_factor=terms.pol_factor_fuel
        )
        dpsi_a_dt, air_source = air.charge_balance(
            psi_a, c_pa, T, -1, start_current=current, pol_factor=terms.pol_factor_air
        )
        # Gas-phase reactions in the fuel-electrode pores.
        fuel_source = fuel_source + self.reaction_source(c_pf, T)

        # Fuel-side gas transport, through the support when there is one.
        if support is not None and self.grid.n_zs:
            support_to_fuel_flux = interface_flux(
                support, fuel, c_ps, c_pf, T, fuel.kinetic.gas
            )
            dc_ps_dt, flux_s = support.gas_balance(
                c_ps, T, fuel.kinetic.gas,
                self.reaction_source(c_ps, T),
                channel_concentrations=c_cf_electrode,
                end_flux=support_to_fuel_flux,
            )
            dc_pf_dt, _ = fuel.gas_balance(
                c_pf, T, fuel.kinetic.gas, fuel_source, start_flux=support_to_fuel_flux
            )
            fuel_channel_flux = flux_s[:, 0]
        else:
            dc_ps_dt = np.zeros_like(c_ps)
            dc_pf_dt, flux_f = fuel.gas_balance(
                c_pf,
                T,
                fuel.kinetic.gas,
                fuel_source,
                channel_concentrations=c_cf_electrode,
            )
            fuel_channel_flux = flux_f[:, 0]

        # Air-side gas transport; the air source sign is reversed.
        dc_pa_dt, flux_a = air.gas_balance(
            c_pa,
            T,
            air.kinetic.gas,
            -air_source,
            channel_concentrations=c_ca_electrode,
            channel_at_start=False,
        )
        air_channel_flux = -flux_a[:, -1]

        # Channel gas conservation.
        dc_cf_dt = self.channel_gas_balance(
            self.fuel_channel,
            c_cf,
            fuel_channel_flux,
            boundary.n_fuel,
            boundary.fuel_pressure,
            T_faces,
        )
        dc_ca_dt = self.channel_gas_balance(
            self.air_channel,
            c_ca,
            air_channel_flux,
            boundary.n_air,
            boundary.air_pressure,
            T_faces,
        )

        return CellState(
            fuel_channel_concentrations=dc_cf_dt,
            fuel_pore_concentrations=dc_pf_dt,
            fuel_electrode_potentials=dpsi_f_dt,
            air_electrode_potentials=dpsi_a_dt,
            air_pore_concentrations=dc_pa_dt,
            air_channel_concentrations=dc_ca_dt,
            support_pore_concentrations=dc_ps_dt,
        )

    @staticmethod
    def channel_electrode_concentrations(
        concentrations: np.ndarray,
        inlet_flows: np.ndarray,
        pressure: float,
        T: float,
    ) -> np.ndarray:
        r"""
        Channel gas seen by the electrode in each element [mol/m^3].

        The channel state holds the outlet-face concentration of each element
        (upwind convection, Cell.channel_gas_balance); the electrode sees the mean of
        the inlet and outlet faces, which makes the coupling second-order accurate.

        Parameters
        ----------
        concentrations : np.ndarray
            Channel concentrations [mol/m^3], shaped (n_s, n_x).
        inlet_flows : np.ndarray
            Inlet species molar flows [mol/s].
        pressure : float
            Channel pressure [Pa].
        T : float
            Temperature [K].

        Returns
        -------
        np.ndarray
            Element-mean concentrations [mol/m^3], shaped (n_s, n_x).

        Notes
        -----
        .. math:: \bar{c}_i = \tfrac{1}{2}\left(c_{i-1} + c_i\right), \quad c_{-1} = c_{in}

        """
        inlet_flows = np.asarray(inlet_flows, dtype=float)
        inlet = inlet_flows / inlet_flows.sum() * pressure / (R * T)
        upstream = np.concatenate((inlet[:, None], concentrations[:, :-1]), axis=1)
        return 0.5 * (upstream + concentrations)

    def channel_gas_balance(
        self,
        geometry: ChannelGeometry,
        concentrations: np.ndarray,
        electrode_flux: np.ndarray,
        inlet_flows: np.ndarray,
        pressure: float,
        T: float | np.ndarray,
    ) -> np.ndarray:
        r"""
        Transient gas balance along a channel, with upwind convection.

        Parameters
        ----------
        geometry : ChannelGeometry
            Channel length, width, and height [m].
        concentrations : np.ndarray
            Channel concentrations [mol/m^3], shaped (n_s, n_x).
        electrode_flux : np.ndarray
            Species flux out of the channel into the cell [mol/(m^2 s)], shaped (n_s, n_x).
        inlet_flows : np.ndarray
            Inlet species molar flows [mol/s].
        pressure : float
            Channel pressure [Pa].
        T : float or np.ndarray
            Temperature [K]; an array gives the temperature of each face, shaped
            (n_x + 1,): the inlet, then each element outlet (Cell.temperature_profile).

        Returns
        -------
        np.ndarray
            Concentration derivatives [mol/(m^3 s)], shaped (n_s, n_x).

        Notes
        -----
        .. math:: \frac{dc}{dt} = -\frac{d(u c)}{dx} - \frac{w_{active}}{A_{channel}} N

        """
        n_x = concentrations.shape[1]
        spacing = geometry.length / n_x
        width_active = self.area / geometry.length
        channel_area = geometry.width * geometry.height
        # Total gas concentration [mol/m^3]: scalar, or at each face (inlet first)
        total_concentration = pressure / (R * np.asarray(T, dtype=float))
        inlet_total = (
            total_concentration
            if total_concentration.ndim == 0
            else total_concentration[0]
        )

        inlet_flows = np.asarray(inlet_flows, dtype=float)
        inlet_flow = inlet_flows.sum()
        inlet_concentrations = inlet_flows / inlet_flow * inlet_total

        # Total molar flow [mol/s] at each face, reduced by exchange with the cell.
        molar_flow = np.concatenate(
            (
                [inlet_flow],
                inlet_flow
                - np.cumsum(width_active * spacing * electrode_flux.sum(axis=0)),
            )
        )
        velocity = molar_flow / (total_concentration * channel_area)

        molar_flux = np.empty((concentrations.shape[0], n_x + 1))
        molar_flux[:, 0] = velocity[0] * inlet_concentrations
        molar_flux[:, 1:] = velocity[1:] * concentrations

        return (
            -np.diff(molar_flux, axis=1) / spacing
            - width_active / channel_area * electrode_flux
        )

    def V_thermoneutral(self, T: float) -> float:
        """
        Thermodynamic voltage (reversible limit) [V].

        Parameters
        ----------
        T : float
            Temperature [K]

        Returns
        -------
        float
            Thermoneutral voltage [V]

        """
        return -(
            self.electrode_fuel.kinetic.V_thermoneutral_half(T)
            + self.electrode_air.kinetic.V_thermoneutral_half(T)
        )

    def count_pol_deg(self) -> int:
        """
        Returns number of degration models for polarization resistance.

        Returns
        -------
        int
            Number of electrodes with active polarization degradation

        """
        counter = 0
        if self.electrode_fuel.degradation.pol_active:
            counter += 1
        if self.electrode_air.degradation.pol_active:
            counter += 1
        return counter

    def count_ohm_deg(self) -> int:
        """
        Returns number of degradation models for ohmic resistance.

        Returns
        -------
        int
            Number of electrolyte layers with active ohmic degradation

        """
        counter = 0
        for layer in self.electrolyte:
            if layer.degradation.ohm_active:
                counter += 1
        return counter

    def initial_degradation(self) -> np.ndarray:
        """
        Beginning-of-life degradation material variables y (AsymptoticSolver).

        Returns
        -------
        np.ndarray
            m0 of each active model for each element (pol_deg, then ohm_deg), then 0
            for the integrated power density; layout of Cell.degradation_by_layer.

        """
        pol = [
            electrode.degradation.m0
            for electrode in (self.electrode_fuel, self.electrode_air)
            if electrode.degradation.pol_active
        ]
        ohm = [
            layer.degradation.m0
            for layer in self.electrolyte
            if layer.degradation.ohm_active
        ]
        return np.concatenate(
            (np.tile(pol, self.elements), np.tile(ohm, self.elements), [0.0])
        )

    def degradation_by_layer(self, y: np.ndarray | None) -> dict:
        """
        Split the degradation material variables y into per-layer arrays.

        Parameters
        ----------
        y : np.ndarray or None
            Material variables: pol_deg for each element (fuel then air electrode,
            where active), then ohm_deg for each element (each active electrolyte
            layer), optionally followed by the integrated power.

        Returns
        -------
        dict
            "fuel" and "air": pol_deg per element, shaped (n_x,), or None if not
            active; "electrolyte": list with ohm_deg per element (or None) for each
            electrolyte layer. All None when y is None.

        """
        layers = {
            "fuel": None,
            "air": None,
            "electrolyte": [None] * len(self.electrolyte),
        }
        if y is None:
            return layers
        n_x, n_pol, n_ohm = self.elements, self.count_pol_deg(), self.count_ohm_deg()
        y = np.asarray(y, dtype=float)
        pol = y[: n_pol * n_x].reshape(n_x, n_pol)
        ohm = y[n_pol * n_x : (n_pol + n_ohm) * n_x].reshape(n_x, n_ohm)
        i = 0
        for key, electrode in (
            ("fuel", self.electrode_fuel),
            ("air", self.electrode_air),
        ):
            if electrode.degradation.pol_active:
                layers[key] = pol[:, i]
                i += 1
        i = 0
        for k, layer in enumerate(self.electrolyte):
            if layer.degradation.ohm_active:
                layers["electrolyte"][k] = ohm[:, i]
                i += 1
        return layers

    def degradation_rate(
        self,
        state: CellState,
        boundary: BoundaryData,
        y: np.ndarray,
        t: float = 0.0,
    ) -> np.ndarray:
        r"""
        Rates of change of the degradation material variables for a resolved cell state.

        Integrated in time by AsymptoticSolver. In each element, the electrode
        overpotential is that of the potential node on the electrolyte face, with the
        gas of the pore node next to it, and the electrolyte voltage is its ohmic drop.

        Parameters
        ----------
        state : CellState
            Cell state, e.g. the cell_state of a SteadyStateSolve result.
        boundary : BoundaryData
            Voltage, air minus fuel [V] (boundary.V), temperature [K], and pressures [Pa].
        y : np.ndarray
            Material variables (layout of Cell.degradation_by_layer), then the
            integrated power density.
        t : float, optional
            Time [h], passed on to the degradation models. Default is 0.

        Returns
        -------
        np.ndarray
            Rates of change of y: pol_deg and ohm_deg rates (units of each degradation
            model) and power density [W/m^2].

        Notes
        -----
        .. math:: \frac{dy}{dt} = f(y, j, \eta, p^*, T)

        """
        P, voltage = boundary.P, boundary.V
        fuel, air = self.electrode_fuel, self.electrode_air
        n_x = self.elements
        n_pol, n_ohm = self.count_pol_deg(), self.count_ohm_deg()
        # Element temperatures: the inlet temperature, or the energy-balance profile
        T = (
            self.temperature_profile(state, boundary, y)[:-1]
            if self.energy_balance
            else float(boundary.T)
        )
        T_element = np.broadcast_to(T, (n_x,))
        # Local current with the degraded resistance (ohm_deg of the electrolyte layers)
        current = (
            -voltage
            - state.fuel_electrode_potentials[-1]
            + state.air_electrode_potentials[0]
        ) / self.resistance(T, y)

        # Reaction-site gas: pores of the node next to the electrolyte, shaped (n_s, n_x)
        Ps_fuel_site = R * T * state.fuel_pore_concentrations[:, -1]
        Ps_air_site = R * T * state.air_pore_concentrations[:, 0]
        # Activation overpotentials on the electrolyte faces, with the sign of Layer.V
        # (positive in fuel-cell operation)
        eta_fuel = state.fuel_electrode_potentials[-1] - fuel.kinetic.V_nernst_half(
            T, Ps_fuel_site
        )
        eta_air = -(
            state.air_electrode_potentials[0]
            + air.kinetic.V_nernst_half(T, Ps_air_site)
        )

        pol_deg_dt = np.zeros(n_x * n_pol)
        ohm_deg_dt = np.zeros(n_x * n_ohm)
        for e in range(n_x):
            # Layer conditions passed to the degradation models (V is set per layer)
            layer_state = BoundaryData(
                V=0.0,
                j=current[e],
                n_fuel=Ps_fuel_site[:, e],
                n_air=Ps_air_site[:, e],
                T=float(T_element[e]),
                P=P,
                fuel_pressure=boundary.fuel_pressure,
                air_pressure=boundary.air_pressure,
            )
            i = 0
            for electrode, eta in ((fuel, eta_fuel[e]), (air, eta_air[e])):
                if electrode.degradation.pol_active:
                    layer_state.V = eta
                    pol_deg_dt[i + e * n_pol] = electrode.degradation.material_dt(
                        y[i + e * n_pol], layer_state, t
                    )
                    i += 1
            i = 0
            for layer in self.electrolyte:
                if layer.degradation.ohm_active:
                    m = y[n_pol * n_x + i + e * n_ohm]
                    layer_state.V = layer.V_ohm(
                        current[e], float(T_element[e]), ohm_deg=m
                    )
                    ohm_deg_dt[i + e * n_ohm] = layer.degradation.material_dt(
                        m, layer_state, t, eta_fuel=eta_fuel[e]
                    )
                    i += 1

        power_dt = [np.mean(current) * voltage]
        return np.concatenate((pol_deg_dt, ohm_deg_dt, power_dt))

    @staticmethod
    def heat_capacity_flow(gas, n: np.ndarray, T: float) -> float:
        """
        Heat capacity flow of a gas stream [W/K]

        Parameters
        ----------
        gas : Mixture
            gas species
        n : numpy.ndarray
            molar flow rates [mol/s]
        T : float
            temperature [K]

        Returns
        -------
        float
            Heat capacity flow [W/K]
        """
        species = (
            gas.species if isinstance(gas.species, (tuple, list)) else (gas.species,)
        )
        return sum(n_i * specie.cp(T) for n_i, specie in zip(n, species))

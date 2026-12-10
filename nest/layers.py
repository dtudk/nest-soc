"""
Module providing the classes and functions for the material layers in the single repeating unit.
"""

from typing import overload

import numpy as np

from nest.constants import R
from nest.properties import Mixture
from nest.degradation import NoDegradation
from nest.kinetics import Kinetic as Kinetic, ButlerVolmer as ButlerVolmer
from nest.transports import (
    PorousTransport as PorousTransport,
    DustyGas as DustyGas,
    NoTransportLoss as NoTransportLoss,
    BinaryFick as BinaryFick,
    StefanMaxwell as StefanMaxwell,
)


def _elementwise(function, m):
    """
    Evaluate a scalar degradation function for a scalar or an array of material values.

    The degradation models are written for one material value (some use if/max), while
    the resolved cell model holds one value per element along the channel.

    Parameters
    ----------
    function : Callable
        Degradation function of one material value (e.g. Degradation.pol_deg).
    m : float or numpy.ndarray
        Material value(s), e.g. one per element along the channel.

    Returns
    -------
    float or numpy.ndarray
        function(m), with the shape of m.

    """
    if np.ndim(m) == 0:
        return function(m)
    m = np.asarray(m, dtype=float)
    return np.array([function(value) for value in m.ravel()], dtype=float).reshape(
        m.shape
    )


def _vertex_weights(n_nodes: int, n_z: int) -> np.ndarray:
    r"""
    Linear interpolation from the potential nodes to the gas nodes of a layer.

    Parameters
    ----------
    n_nodes : int
        Potential nodes: 1 (uniform potential), or the faces of n_nodes - 1 equal
        elements across the layer.
    n_z : int
        Gas nodes, at the centres of n_z equal cells; a multiple of n_nodes - 1.

    Returns
    -------
    numpy.ndarray
        Weights, shaped (n_z, n_nodes); each row sums to 1.

    Notes
    -----
    .. math:: \psi(z_j) = (1 - t_j)\,\psi_k + t_j\,\psi_{k+1}

    """
    if n_nodes == 1:
        return np.ones((n_z, 1))
    elements = n_nodes - 1
    if n_z % elements:
        raise ValueError(
            f"{n_z} gas nodes cannot be split over {elements} potential elements"
        )
    per_element = n_z // elements
    gas = np.arange(n_z)
    element = gas // per_element
    t = (gas % per_element + 0.5) / per_element
    weights = np.zeros((n_z, n_nodes))
    weights[gas, element] = 1 - t
    weights[gas, element + 1] = t
    return weights


class Conductivity:
    """
    Generic conductivity model.

    Parameters
    ----------
    sigma0 : float
        Conductivity at reference state [S/m]
    E_act : float
        Activation energy [J/mol.K]
    theta : float
        Temperature exponential coefficient

    Notes
    -----
    * Default : no resistance

    """

    def __init__(self, sigma0=np.inf, E_act=0.0, theta=-1):
        self.sigma0 = sigma0
        self.E_act = E_act
        self.theta = theta

    def sigma(self, T: float | np.ndarray) -> float | np.ndarray:
        """
        Material conductivity at given temperature (T) [S/m].

        Parameters
        ----------
        T : float or numpy.ndarray
            Temperature [K]

        Returns
        -------
        float or numpy.ndarray
            Material conductivity [S/m]

        """
        return self.sigma0 * T**self.theta * np.exp(-self.E_act / (R * T))


class Layer:
    """
    Cell layer (i.e., support, electrode, electrolyte).

    Parameters
    ----------
    delta : float
        (initial) layer thickness [m]
    kinetic : Kinetic, optional
        kinetic model
    conductivity : Conductivity, optional
        conductivity model
    transport : PorousTransport, optional
        gas transport model (e.g. DustyGas, BinaryFick); None (default) for dense
        layers. The lumped model treats None as NoTransportLoss; the resolved model
        requires a transport model for porous layers.
    pol_deg : bool, optional
        flags if degradation for polarization resistance is active
    ohm_deg : bool, optional
        flags if degradation for ohmic resistance is active
    elements : int, optional
        number of elements for spatial discretization of layer
    tpb_density : float, optional
        Triple-phase-boundary length per electrode volume [m^-2].
        for volumetric Faradaic current with TPB-based kinetics. Without it, area-based
        kinetics (gamma) are spread evenly over the layer thickness.
    capacitance_volumetric : float, optional
        Volumetric double-layer capacitance [F/m^3]. Without it, the charge balance
        uses 1 F/m^3, which cancels in the steady state; transient models need a value.

    Notes
    -----
    The default conductivity is infinite (no ionic loss, as in the lumped model); the
    resolved model then uses one potential node across the layer (potential_elements).

    """

    def __init__(
        self,
        delta=0.0,
        kinetic=Kinetic(),
        conductivity=Conductivity(),
        transport: "PorousTransport | None" = None,
        degradation=NoDegradation(),
        elements=2,
        tpb_density: float | None = None,
        capacitance_volumetric: float | None = None,
    ):
        self.delta = delta
        self.kinetic = kinetic
        self.conductivity = conductivity
        self.transport = transport
        self.degradation = degradation
        self.elements = elements
        self.tpb_density = tpb_density
        self.capacitance_volumetric = capacitance_volumetric

    @property
    def potential_elements(self) -> int:
        """
        Number of potential elements across the layer in the resolved cell model.

        Returns
        -------
        int
            1 for an infinite ionic conductivity (uniform potential across the layer),
            otherwise elements; the potential nodes sit on their faces
            (potential_nodes).

        Notes
        -----
        Special case: an infinite ionic conductivity (Conductivity(sigma0=np.inf), the
        default) means no ionic potential gradient across the layer, as in the lumped
        model. The potential is then one node per element along the channel, while the
        gas stays resolved over elements nodes; this removes the stiff ionic coupling
        between nodes and most potential unknowns, so the steady solver converges faster.

        """
        return 1 if np.isinf(self.conductivity.sigma0) else self.elements

    @property
    def potential_nodes(self) -> int:
        """
        Number of potential nodes across the layer in the resolved cell model.

        Returns
        -------
        int
            1 for an infinite ionic conductivity (uniform potential across the layer),
            otherwise potential_elements + 1: the nodes sit on the element faces, the
            first and last on the layer faces.

        """
        return 1 if np.isinf(self.conductivity.sigma0) else self.potential_elements + 1

    def potential_at_gas_nodes(self, potential: np.ndarray, n_z: int) -> np.ndarray:
        r"""
        Potential at the gas nodes (cell centres), from the potential nodes.

        Parameters
        ----------
        potential : numpy.ndarray
            Electronic-minus-ionic potential [V], shaped (n_nodes, ...); see
            charge_balance.
        n_z : int
            Number of gas nodes across the layer.

        Returns
        -------
        numpy.ndarray
            Potential [V], shaped (n_z, ...).

        Notes
        -----
        .. math:: \psi(z_j) = (1 - t_j)\,\psi_k + t_j\,\psi_{k+1}

        """
        return np.tensordot(_vertex_weights(potential.shape[0], n_z), potential, 1)

    def porous_transport(self) -> PorousTransport:
        """
        Transport model of a porous layer, for the resolved cell model.

        Returns
        -------
        PorousTransport
            The layer's transport model.

        Raises
        ------
        ValueError
            If the layer has no transport model.

        """
        if self.transport is None:
            raise ValueError(
                "This layer has no transport model; give it one (e.g. DustyGas or "
                "BinaryFick) to use it as a porous layer in the resolved cell model."
            )
        return self.transport

    def i_F_vol(self, V, T, Ps, pol_deg=None, pol_factor=None):
        r"""
        Volumetric Faradaic current [A/m^3] for Butler-Volmer kinetics.

        TPB-based kinetics (exchange_current_prefactor) use tpb_density; area-based
        kinetics (gamma) spread the area current evenly over the layer thickness, which
        keeps the total exchange current of the lumped model.

        Parameters
        ----------
        V : float or numpy.ndarray
            Activation overpotential [V].
        T : float
            Temperature [K].
        Ps : numpy.ndarray
            Partial pressures [Pa], with species on the first axis.
        pol_deg : float or numpy.ndarray, optional
            Material variable for polarization degradation (one per element along the
            channel); scales the exchange current by degradation.pol_deg, as in V_act.
            None (default) leaves the exchange current unchanged.
        pol_factor : float or numpy.ndarray, optional
            degradation.pol_deg(pol_deg), if already evaluated; replaces pol_deg.

        Returns
        -------
        float or numpy.ndarray
            Volumetric Faradaic current [A/m^3]

        Notes
        -----
        .. math:: i_F = L_{TPB}\, j_{TPB}(\eta) \quad \text{or} \quad i_F = j(\eta)/\delta

        """
        if not isinstance(self.kinetic, ButlerVolmer):
            raise TypeError("i_F_vol requires a ButlerVolmer kinetic model")
        tpb_based = (
            getattr(self.kinetic, "exchange_current_prefactor", None) is not None
        )
        if tpb_based and self.tpb_density is None:
            raise ValueError(
                "TPB-based kinetics (exchange_current_prefactor) need tpb_density"
            )
        j_0 = self.kinetic.j_0(T, Ps)
        if pol_factor is None:
            pol_factor = self.pol_factor(pol_deg)
        if pol_factor is not None:
            j_0 = j_0 * pol_factor
        if self.tpb_density is not None and tpb_based:
            return self.tpb_density * self.kinetic.j(V, T, j_0)
        # Area-based kinetics (gamma): the area current, spread evenly over the thickness
        return self.kinetic.j(V, T, j_0) / self.delta

    def pol_factor(self, pol_deg=None):
        """
        Exchange-current factor for polarization degradation, degradation.pol_deg.

        Parameters
        ----------
        pol_deg : float or numpy.ndarray, optional
            Material variable for polarization degradation (one per element along the
            channel).

        Returns
        -------
        float, numpy.ndarray or None
            The factor with the shape of pol_deg; None without degradation.

        """
        if pol_deg is None or not self.degradation.pol_active:
            return None
        return _elementwise(self.degradation.pol_deg, pol_deg)

    def V_ohm(self, j: float, T: float, **kwargs) -> float:
        """
        Ohmic voltage [V].

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        delta_extra : float, optional
            increase of layer thickness for ohmic resistance [m]
        kwargs:
            ohm_deg : float
                material variable for ohmic degradation ratio
                see :class: `~nest.degradation.Degradation` `ohm_deg()`

        Returns
        -------
        float
            Ohmic voltage [V]

        """
        return j * self.asr(T, **kwargs)

    @overload
    def asr(self, T: float, **kwargs) -> float: ...
    @overload
    def asr(self, T: np.ndarray, **kwargs) -> np.ndarray: ...
    def asr(self, T: float | np.ndarray, **kwargs) -> float | np.ndarray:
        r"""
        Ohmic area-specific resistance across the layer [ohm m^2].

        Parameters
        ----------
        T : float or numpy.ndarray
            Temperature [K]
        kwargs:
            ohm_deg : float or numpy.ndarray
                material variable for ohmic degradation ratio (if degradation is active),
                e.g. one per element along the channel; defaults to the
                beginning-of-life value degradation.m0

        Returns
        -------
        float or numpy.ndarray
            Area-specific resistance [ohm m^2]

        Notes
        -----
        .. math:: R = \frac{\delta}{\sigma(T)}

        """
        delta = self.delta
        if self.degradation.ohm_active:
            delta = delta + _elementwise(
                self.degradation.ohm_deg, kwargs.get("ohm_deg", self.degradation.m0)
            )
        return delta / self.conductivity.sigma(T)

    def charge_balance(
        self,
        potential: np.ndarray,
        concentrations: np.ndarray,
        T: float | np.ndarray,
        sign: int,
        *,
        start_current: float | np.ndarray = 0.0,
        end_current: float | np.ndarray = 0.0,
        pol_deg: float | np.ndarray | None = None,
        pol_factor: float | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Transient charge balance in a discretized electrode.

        Parameters
        ----------
        potential : numpy.ndarray
            Electronic-minus-ionic potential [V], shaped (n_nodes, n_x). With
            n_nodes > 1 the nodes sit on the faces of n_nodes - 1 equal elements
            (vertex-centred), the first and last on the layer faces, each element
            covering n_z / (n_nodes - 1) gas nodes; the end nodes hold half an element.
            One node (infinite ionic conductivity) is uniform across the layer.
        concentrations : numpy.ndarray
            Species concentrations [mol/m^3], shaped (n_s, n_z, n_x), at the gas
            nodes (cell centres).
        T : float or numpy.ndarray
            Temperature [K]; an array gives one per element, shaped (n_x,).
        sign : int
            Sign of the equilibrium potential: +1 for the fuel electrode, -1 for the air electrode.
        start_current, end_current : float or numpy.ndarray, optional
            Ionic current densities entering at the first face and leaving at the
            last face [A/m^2]; they act on the end nodes, which sit on those faces.
        pol_deg : float or numpy.ndarray, optional
            Material variable for polarization degradation, shaped (n_x,); see i_F_vol.
        pol_factor : float or numpy.ndarray, optional
            Layer.pol_factor(pol_deg), if already evaluated; replaces pol_deg.

        Returns
        -------
        potential_rate : numpy.ndarray
            Potential derivatives [V/s], shaped (n_nodes, n_x).
        species_source : numpy.ndarray
            Faradaic species source [mol/(m^3 s)], shaped (n_s, n_z, n_x).

        Notes
        -----
        .. math:: C_{vol} \frac{d\psi}{dt} = \frac{dj_{ion}}{dz} - i_F

        """
        capacitance = (
            1.0 if self.capacitance_volumetric is None else self.capacitance_volumetric
        )
        n_nodes, n_z = potential.shape[0], concentrations.shape[1]
        weights = _vertex_weights(n_nodes, n_z)
        pressures = R * T * concentrations

        # Reaction at the gas nodes, at the potential interpolated between the nodes;
        # each node takes the reaction of its gas nodes with the same weights
        overpotential = np.tensordot(weights, potential, 1) - sign * (
            self.kinetic.V_nernst_half(T, pressures)
        )
        reaction_current = self.i_F_vol(
            overpotential, T, pressures, pol_deg=pol_deg, pol_factor=pol_factor
        )
        reaction_per_node = np.tensordot(weights.T, reaction_current, 1) * (
            self.delta / n_z
        )

        # Control volume of each node: one element, half of one at the layer faces
        spacing = self.delta / max(n_nodes - 1, 1)
        volume = np.full(n_nodes, spacing)
        if n_nodes > 1:
            volume[[0, -1]] = spacing / 2
        volume = volume.reshape((n_nodes,) + (1,) * (potential.ndim - 1))

        ionic_current = np.empty((n_nodes + 1,) + potential.shape[1:])
        ionic_current[0], ionic_current[-1] = start_current, end_current
        if n_nodes > 1:
            ionic_current[1:-1] = (
                self.conductivity.sigma(T) * np.diff(potential, axis=0) / spacing
            )
        potential_rate = (
            (np.diff(ionic_current, axis=0) - reaction_per_node) / volume
        ) / capacitance
        species_source = np.moveaxis(
            self.kinetic.mol_flux(reaction_current[..., None]), -1, 0
        )
        return potential_rate, species_source

    def gas_balance(
        self,
        concentrations: np.ndarray,
        T: float | np.ndarray,
        gas: Mixture,
        source: float | np.ndarray = 0.0,
        *,
        channel_concentrations: np.ndarray | None = None,
        channel_at_start: bool = True,
        start_flux: float | np.ndarray = 0.0,
        end_flux: float | np.ndarray = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Transient gas balance in a discretized porous layer (electrode or support).

        Parameters
        ----------
        concentrations : numpy.ndarray
            Species concentrations [mol/m^3], shaped (n_s, n_z, n_x).
        T : float or numpy.ndarray
            Temperature [K]; an array gives one per element, shaped (n_x,).
        gas : Mixture
            Gas in the pores; passed in because a support layer has no reaction gas.
        source : float or numpy.ndarray, optional
            Species source per layer volume [mol/(m^3 s)]; zero for a support.
        channel_concentrations : numpy.ndarray, optional
            Adjacent channel concentrations [mol/m^3], shaped (n_s, n_x).
        channel_at_start : bool, optional
            True places the channel at the first face; False at the last.
        start_flux, end_flux : float or numpy.ndarray, optional
            Boundary species fluxes [mol/(m^2 s)]; overridden on the channel face.

        Returns
        -------
        dc_dt : numpy.ndarray
            Concentration derivatives [mol/(m^3 s)], shaped (n_s, n_z, n_x).
        molar_flux : numpy.ndarray
            Species fluxes at all faces [mol/(m^2 s)], shaped (n_s, n_z + 1, n_x).

        Notes
        -----
        .. math:: \epsilon \frac{dc}{dt} = -\frac{dN}{dz} + S

        """
        n_species, n_z = concentrations.shape[:2]
        spacing = self.delta / n_z
        transport = self.porous_transport()

        molar_flux = np.zeros((n_species, n_z + 1) + concentrations.shape[2:])
        molar_flux[:, 0], molar_flux[:, -1] = start_flux, end_flux
        if n_z > 1:
            molar_flux[:, 1:-1] = transport.flux(
                T,
                gas,
                (concentrations[:, :-1] + concentrations[:, 1:]) / 2,
                (concentrations[:, 1:] - concentrations[:, :-1]) / spacing,
            )
        if channel_concentrations is not None:
            edge, direction = (0, 1) if channel_at_start else (-1, -1)
            molar_flux[:, edge] = transport.flux(
                T,
                gas,
                (concentrations[:, edge] + channel_concentrations) / 2,
                direction
                * (concentrations[:, edge] - channel_concentrations)
                / (spacing / 2),
            )
        dc_dt = (-np.diff(molar_flux, axis=1) / spacing + source) / transport.epsilon
        return dc_dt, molar_flux

    def V_act(self, j: float, T: float, Ps=np.array([0]), **kwargs) -> float:
        """
        Activation voltage [V].

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        Ps : numpy.ndarray
            partial pressures [Pa]
        pol_ratio : float, optional
            ratio of active reaction area compared to begining of life [m]
        kwargs:
            pol_deg : float
                material variable for polarization degradation ratio
                see :class: `~nest.degradation.Degradation` `pol_deg()`

        Returns
        -------
        float
            Activation voltage [V]

        """
        if getattr(self.kinetic, "exchange_current_prefactor", None) is not None:
            raise ValueError("V_act requires area-based kinetics")
        j_0 = self.kinetic.j_0(T, Ps)
        if self.degradation.pol_active:
            j_0 *= self.degradation.pol_deg(kwargs["pol_deg"])
        return self.kinetic.V(j, T, j_0)

    def Ps_star(self, j, T, Ps):
        """
        Partial pressures at the reaction site [Pa].

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        Ps : numpy.ndarray
            partial pressure [Pa]

        Returns
        -------
        numpy.ndarray
            Partial pressures at the reaction site [Pa]

        """
        transport = NoTransportLoss() if self.transport is None else self.transport
        return transport.dP_dl(
            self.kinetic.mol_flux(j), T, Ps, self.kinetic.gas, self.delta
        )

    def V(self, j: float, T: float, Ps=np.array([0]), **kwargs) -> float:
        """
        Total layer voltage [V].

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            Temperature [K]
        Ps : numpy.ndarray
            partial pressures [Pa]
        kwargs:
            additional arguments see `V_ohm`and `V_act` for more

        Returns
        -------
        float
            Total layer voltage (ohmic + activation) [V]

        """
        return self.V_ohm(j, T, **kwargs) + self.V_act(j, T, Ps, **kwargs)


def _same_transport(first: PorousTransport, second: PorousTransport) -> bool:
    """
    Whether two transport models are the same object, or of one type with equal
    parameters (e.g. a support and an electrode defined with the same values).

    Returns
    -------
    bool
        True if both give the same flux for the same gas.

    """
    if first is second:
        return True
    if type(first) is not type(second):
        return False
    try:
        return bool(vars(first) == vars(second))
    except ValueError:  # array parameters: no single truth value
        return False


def interface_flux(
    first: Layer,
    second: Layer,
    c_first: np.ndarray,
    c_second: np.ndarray,
    T: float | np.ndarray,
    gas: Mixture,
) -> np.ndarray:
    r"""
    Gas flux across the interface between two porous layers [mol/(m^2 s)].

    Parameters
    ----------
    first, second : Layer
        Layers on each side; the last cell of first touches the first cell of second.
    c_first, c_second : numpy.ndarray
        Concentrations [mol/m^3], shaped (n_s, n_z, n_x) for each layer.
    T : float or numpy.ndarray
        Temperature [K]; an array gives one per element, shaped (n_x,).
    gas : Mixture
        Gas in the pores.

    Returns
    -------
    numpy.ndarray
        Species flux [mol/(m^2 s)], shaped (n_s, n_x); positive from first into second.

    Notes
    -----
    .. math:: \Delta c = \left(\frac{\Delta z_1}{2} D_1^{-1} + \frac{\Delta z_2}{2} D_2^{-1}\right) N

    """
    d1 = first.delta / c_first.shape[1] / 2
    d2 = second.delta / c_second.shape[1] / 2
    c1, c2 = c_first[:, -1], c_second[:, 0]
    face = (d2 * c1 + d1 * c2) / (d1 + d2)
    transport_1, transport_2 = first.porous_transport(), second.porous_transport()
    if _same_transport(transport_1, transport_2):
        # One material: the two half cells are one gradient over d1 + d2
        return transport_1.flux(T, gas, face, (c2 - c1) / (d1 + d2))

    # Different materials: add the two half-cell transport resistances in series.
    n_species, n_x = c1.shape
    basis = np.broadcast_to(np.eye(n_species)[:, None, :], (n_species, n_x, n_species))
    # The basis puts a unit-gradient axis after the elements: T per element as (n_x, 1)
    T_basis = T if np.ndim(T) == 0 else np.asarray(T, dtype=float)[:, None]
    matrices = [
        -np.moveaxis(
            transport.flux(
                T_basis, gas, np.broadcast_to(face[..., None], basis.shape), basis
            ),
            0,
            1,
        )
        for transport in (transport_1, transport_2)
    ]
    resistance = d1 * np.linalg.inv(matrices[0]) + d2 * np.linalg.inv(matrices[1])
    return -np.linalg.solve(resistance, (c2 - c1).T[..., None])[..., 0].T

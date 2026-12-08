"""
Gas transport models for porous layers.
"""

from abc import ABC, abstractmethod

import numpy as np
from scipy.constants import pi
from scipy.integrate import solve_ivp

from nest.constants import R
from nest.properties import Specie, Mixture


class PorousTransport(ABC):
    """
    Gas transport through a porous layer (abstract).

    Subclasses define the transport law in flux(), used by the resolved cell model.
    dP_dl() gives the partial pressures across a whole layer at a given flux (used by
    Layer.Ps_star); by default it integrates flux(), and subclasses may override it
    with a closed form.

    Parameters
    ----------
    dp : float
        average porous diameter [m]
    epsilon : float
        porosity
    tau : float
        tortuosity

    """

    def __init__(self, dp=0.0, epsilon=0.0, tau=0.0):
        self.dp = dp
        self.epsilon = epsilon
        self.tau = tau

    def D_knudsen(self, T: float | np.ndarray, specie: Specie) -> float | np.ndarray:
        """
        Knudsen diffusion coefficient [m^2/s].

        Parameters
        ----------
        T : float
            Temperature [K]
        specie : Specie
            Thermodynamic specie model

        Returns
        -------
        float
            Knudsen diffusion coefficient [m^2/s]

        References
        ----------
        1. https://doi.org/10.1016/j.pecs.2020.100902

        """
        return self.dp / 3 * (8 * R * T / (pi * specie.M / 1000)) ** (0.5)

    @abstractmethod
    def flux(
        self,
        temperature: float | np.ndarray,
        gas: Mixture,
        concentrations: np.ndarray,
        concentration_gradient: np.ndarray,
    ) -> np.ndarray:
        """
        Species molar fluxes from the local concentrations and their gradients.

        Used by the resolved cell model (Layer.gas_balance, interface_flux).

        Parameters
        ----------
        temperature : float
            Temperature [K].
        gas : Mixture
            Gas mixture.
        concentrations : array_like
            Species concentrations [mol/m^3], shaped (n_s, ...).
        concentration_gradient : array_like
            Concentration gradients [mol/m^4], same shape as concentrations.

        Returns
        -------
        numpy.ndarray
            Species molar fluxes [mol/(m^2 s)], shaped (n_s, ...).

        """

    def dP_dl(
        self, mol_flux: np.ndarray, T: float, P: np.ndarray, gas: Mixture, delta: float
    ) -> np.ndarray:
        r"""
        Partial pressures at the reaction site [Pa], for a steady flux across the layer.

        The gas enters at partial pressures P and reaches the reaction site after a
        thickness delta, where the reaction produces mol_flux; the transport flux
        towards the site is therefore -mol_flux. Since flux() is linear in the
        gradient, the gradient follows from the flux and is integrated across the layer.

        Parameters
        ----------
        mol_flux : numpy.ndarray
            Species production at the reaction site [mol/(m^2 s)]
        T : float
            Temperature [K]
        P : numpy.ndarray
            Partial pressures where the gas enters the layer [Pa]
        gas : Mixture
            Mixture of species
        delta : float
            Thickness of the porous layer [m]

        Returns
        -------
        numpy.ndarray
            Partial pressures at the reaction site [Pa]

        Notes
        -----
        .. math:: N\left(c, \frac{\mathrm{d} c}{\mathrm{d} x}\right) = -N_{\mathrm{produced}}

        """
        T = float(T)
        target = -np.asarray(mol_flux, dtype=float)
        n_species = target.size
        unit_gradients = np.eye(n_species)

        def dc_dx(_, c):
            # Column k: flux for a unit gradient of species k (flux is linear in the gradient)
            response = self.flux(
                T,
                gas,
                np.broadcast_to(c[:, None], (n_species, n_species)),
                unit_gradients,
            )
            return np.linalg.solve(response, target)

        c_in = np.asarray(P, dtype=float) / (R * T)
        solution = solve_ivp(dc_dx, (0.0, delta), c_in, rtol=1e-8, atol=1e-12)
        return R * T * solution.y[:, -1]


def _diffusion_flux(
    transport: PorousTransport,
    temperature: float | np.ndarray,
    gas: Mixture,
    concentrations: np.ndarray,
    concentration_gradient: np.ndarray,
    viscous: bool,
) -> np.ndarray:
    r"""
    Species fluxes from molecular (Stefan-Maxwell) and Knudsen diffusion in series.

    Solves the dusty-gas equations for any number of species at every position;
    viscous adds the pressure-driven (Darcy) term. The Knudsen term makes the
    equations invertible: Stefan-Maxwell alone fixes the fluxes only relative to
    each other.

    Parameters
    ----------
    transport : PorousTransport
        Porous layer (dp, epsilon, tau).
    temperature : float or numpy.ndarray
        Temperature [K]; an array gives one per position (broadcast over c.shape[1:]).
    gas : Mixture
        Gas mixture.
    concentrations : numpy.ndarray
        Species concentrations [mol/m^3], shaped (n_s, ...).
    concentration_gradient : numpy.ndarray
        Concentration gradients [mol/m^4], same shape as concentrations.
    viscous : bool
        Include the pressure-driven flux (needs the species viscosities).

    Returns
    -------
    numpy.ndarray
        Species molar fluxes [mol/(m^2 s)], shaped (n_s, ...).

    Notes
    -----
    .. math:: \frac{N_i}{D_{K,i}} + \sum_{j \neq i} \frac{x_j N_i - x_i N_j}{D_{ij}} = -\frac{d c_i}{dx} - \frac{B_0 c_i}{\mu D_{K,i}} \frac{d p}{dx}

    """
    T = np.asarray(temperature, dtype=float)
    c = np.asarray(concentrations, dtype=float)
    grad_c = np.asarray(concentration_gradient, dtype=float)
    species = gas.species
    n = len(species)
    if c.shape[0] != n:
        raise ValueError(f"{n} species in the mixture, {c.shape[0]} concentrations")

    # Local gas pressure and mole fractions
    total = c.sum(axis=0)
    pressure = R * T * total
    x = c / total

    # Effective Knudsen [m^2/s] (shaped like c) and molecular diffusivities
    porosity_factor = transport.epsilon / transport.tau
    DK = porosity_factor * np.stack(
        [
            np.broadcast_to(transport.D_knudsen(T, specie), c.shape[1:])
            for specie in species
        ]
    )
    inverse_D = np.zeros((n, n) + c.shape[1:])
    for i in range(n):
        for j in range(i + 1, n):
            inverse_D[i, j] = inverse_D[j, i] = 1 / (
                porosity_factor * gas.D_ij(i, j, T, pressure)
            )

    driving = -grad_c
    if viscous:
        permeability = porosity_factor * transport.dp**2 / 32
        viscosity = gas.viscosity(T, x)
        driving = driving - permeability / viscosity * c / DK * (
            R * T * grad_c.sum(axis=0)
        )

    # A N = driving: A_ii = 1/D_K,i + sum_j x_j/D_ij, A_ij = -x_i/D_ij
    A = -x[:, None] * inverse_D
    diagonal = 1 / DK + np.einsum("ij...,j...->i...", inverse_D, x)
    A[np.arange(n), np.arange(n)] = diagonal
    if n == 1:
        return driving / A[0]
    if n == 2:
        # Closed form (Cramer's rule), the common case
        a, b, c_, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
        determinant = a * d - b * c_
        return np.stack(
            (
                (d * driving[0] - b * driving[1]) / determinant,
                (a * driving[1] - c_ * driving[0]) / determinant,
            )
        )
    # One n x n solve per position
    A = np.moveaxis(A, (0, 1), (-2, -1))
    flux = np.linalg.solve(A, np.moveaxis(driving, 0, -1)[..., None])[..., 0]
    return np.moveaxis(flux, -1, 0)


class DustyGas(PorousTransport):
    r"""
    Dusty-Gas Model in a porous layer, for any number of species.

    .. math::
        \frac{J_{s_i}}{D_{K,i}^{\mathrm{eff}}} + \sum_{j \neq i} \frac{x_j J_{s_i} - x_i J_{s_j}}{D_{ij}^{\mathrm{eff}}} = -\frac{1}{R T} \left( \frac{\mathrm{d} p_i}{\mathrm{d} x} + \frac{B_0 p_i}{\mu D_{K,i}^{\mathrm{eff}}} \frac{\mathrm{d} p}{\mathrm{d} x} \right)

    Parameters
    ----------
    dp : float
        average porous diameter [m]
    epsilon : float
        porosity
    tau : float
        tortuosity

    """

    def flux(
        self,
        temperature: float | np.ndarray,
        gas: Mixture,
        concentrations: np.ndarray,
        concentration_gradient: np.ndarray,
    ) -> np.ndarray:
        """
        Molar fluxes from the Dusty-Gas Model.

        Parameters
        ----------
        temperature : float
            Temperature [K].
        gas : Mixture
            Gas mixture; every species needs a viscosity (Specie.viscosity).
        concentrations : array_like
            Species concentrations [mol/m^3], shaped (n_s, ...).
        concentration_gradient : array_like
            Concentration gradients [mol/m^4], same shape as concentrations.

        Returns
        -------
        numpy.ndarray
            Species molar fluxes [mol/(m^2 s)], shaped (n_s, ...).

        Notes
        -----
        Accounts for molecular diffusion, Knudsen diffusion, and pressure-driven transport.

        """
        return _diffusion_flux(
            self, temperature, gas, concentrations, concentration_gradient, True
        )


class NoTransportLoss(PorousTransport):
    """
    No gas-transport loss: the reaction site sees the gas where it enters the layer.

    Only meaningful for Layer.Ps_star (dP_dl returns the inlet partial
    pressures); it is what a layer without a transport model uses there.

    Parameters
    ----------
    dp : float
        average porous diameter [m] (not used)
    epsilon : float
        porosity (not used)
    tau : float
        tortuosity (not used)

    """

    def flux(
        self,
        temperature: float | np.ndarray,
        gas: Mixture,
        concentrations: np.ndarray,
        concentration_gradient: np.ndarray,
    ) -> np.ndarray:
        """
        Not available: a loss-free layer has no flux law.

        Raises
        ------
        NotImplementedError
            Always; the resolved cell model needs a transport law (DustyGas or BinaryFick).

        """
        raise NotImplementedError(
            "NoTransportLoss has no flux law; the resolved cell model needs a "
            "transport model such as DustyGas or BinaryFick."
        )

    def dP_dl(
        self, mol_flux: np.ndarray, T: float, P: np.ndarray, gas: Mixture, delta: float
    ) -> np.ndarray:
        """
        Partial pressures at the reaction site [Pa]: unchanged.

        Parameters
        ----------
        mol_flux : numpy.ndarray
            Species production at the reaction site [mol/(m^2 s)] (not used)
        T : float
            Temperature [K] (not used)
        P : numpy.ndarray
            Partial pressures where the gas enters the layer [Pa]
        gas : Mixture
            Mixture of species (not used)
        delta : float
            Thickness of the porous layer [m] (not used)

        Returns
        -------
        numpy.ndarray
            Input partial pressures P, unchanged [Pa]

        """
        return P


class BinaryFick(PorousTransport):
    r"""
    Fick diffusion model for binary mixture.

    .. math::
        J_{s_i} = -\frac{D_i^{\mathrm{eff}}}{R T} \frac{\mathrm{d} p_i}{\mathrm{d} x}

    Parameters
    ----------
    dp : float
        average porous diameter [m]
    epsilon : float
        porosity
    tau : float
        tortuosity

    """

    def D_eff(
        self, T: float | np.ndarray, P: float | np.ndarray, gas: Mixture
    ) -> np.ndarray:
        """
        Effective binary diffusivity [m^2/s].

        Parameters
        ----------
        T : float
            Temperature [K]
        P : float or numpy.ndarray
            Pressure [Pa]; an array gives one diffusivity per position
        gas : Mixture
            Misture of species

        Returns
        -------
        numpy.ndarray
            Effective diffusivity of each species [m^2/s]

        Notes
        -----
        * Bosanquet formula assumes: (i) binary system, (ii) equimolar counter transport,
          (iii) constant pressure [1]

        References
        ----------
        1. https://doi.org/10.1016/j.jpowsour.2016.01.099

        """
        if isinstance(gas.species, Specie):
            return np.array([self.epsilon / self.tau * self.D_knudsen(T, gas.species)])
        elif len(gas.species) == 1:
            return np.array(
                [self.epsilon / self.tau * self.D_knudsen(T, gas.species[0])]
            )
        elif len(gas.species) == 2:
            porosity_factor = self.epsilon / self.tau
            D_ij = porosity_factor * np.asarray(gas.D_ij(0, 1, T, P))
            # T may be an array (one per position): D_K shaped (2,) + D_ij.shape
            D_K = porosity_factor * np.stack(
                [
                    np.broadcast_to(self.D_knudsen(T, specie), D_ij.shape)
                    for specie in gas.species
                ]
            )
            # Bosanquet: Knudsen and molecular resistances in series
            return 1 / (1 / D_K + 1 / D_ij)
        else:
            raise ValueError(
                "Binary Fick is only valid for pure substance or binary mixture"
            )

    def dP_dl(
        self, mol_flux: np.ndarray, T: float, P: np.ndarray, gas: Mixture, delta: float
    ) -> np.ndarray:
        """
        Partial pressures at the reaction site [Pa].

        Parameters
        ----------
        mol_flux : float :
            molar flux [mol/m^2]
        T : float
            Temperature [K]
        P : float
            Pressure [Pa]
        gas : Mixture
            Mixture of species
        delta: float
            ???

        Returns
        -------
        numpy.ndarray
            Partial pressures at the reaction site [Pa]

        Notes
        -----
        * This function assumes: (i) no transiency (ii) binary mixture (iii) ideal gas law
        * Function also assumes -mol_flus as boundary condition for molar flux at x = x_max

        """
        return P + mol_flux / self.D_eff(T, sum(P), gas) * R * T * delta

    def flux(
        self,
        temperature: float | np.ndarray,
        gas: Mixture,
        concentrations: np.ndarray,
        concentration_gradient: np.ndarray,
    ) -> np.ndarray:
        r"""
        Species molar fluxes from Fick's law with the effective (Bosanquet) diffusivity.

        Parameters
        ----------
        temperature : float
            Temperature [K].
        gas : Mixture
            Pure gas or binary mixture.
        concentrations : array_like
            Species concentrations [mol/m^3], shaped (n_s, ...).
        concentration_gradient : array_like
            Concentration gradients [mol/m^4], same shape as concentrations.

        Returns
        -------
        numpy.ndarray
            Species molar fluxes [mol/(m^2 s)], shaped (n_s, ...).

        Notes
        -----
        .. math:: N_i = -D_i^{\mathrm{eff}} \frac{\mathrm{d} c_i}{\mathrm{d} x}

        """
        # Scalar, or one temperature per position (broadcast over c.shape[1:])
        T = np.asarray(temperature, dtype=float)
        c = np.asarray(concentrations, dtype=float)
        grad_c = np.asarray(concentration_gradient, dtype=float)
        D = np.asarray(self.D_eff(T, R * T * c.sum(axis=0), gas), dtype=float)
        if (
            D.ndim == 1
        ):  # one value per species (e.g. pure gas): broadcast over positions
            D = D.reshape((-1,) + (1,) * (c.ndim - 1))
        return -D * grad_c


class StefanMaxwell(PorousTransport):
    r"""
    Stefan-Maxwell gas model for multi-component mixture.

    .. math::
        -\frac{1}{R T} \frac{\mathrm{d} p_i}{\mathrm{d} x} = \sum_{j \neq i} \frac{x_j J_{s_i} - x_i J_{s_j}}{D_{ij}^{\mathrm{eff}}}

    Parameters
    ----------
    dp : float
        average porous diameter [m]
    epsilon : float
        porosity
    tau : float
        tortuosity

    """

    def D_eff(self, T: float, P: float, gas: Mixture) -> np.ndarray:
        """
        Effective binary diffusivity [m^2/s^2].

        Parameters
        ----------
        T : float
            Temperature [K]
        P : float
            Pressure [Pa]
        gas : Mixture
            Misture of species

        Returns
        -------
        numpy.ndarray
            Effective diffusivities [m^2/s], shape (1,) for a pure gas or (n, n) pairwise matrix

        Notes
        -----
        * Equilvalent binary diffusivities are calculated based on the extended Stefan Maxwell model proposed by [1]

        References
        ----------
        1. https://doi.org/10.1016/j.jpowsour.2016.01.099

        """
        if isinstance(gas.species, Specie):
            return np.array([self.epsilon / self.tau * self.D_knudsen(T, gas.species)])
        elif len(gas.species) == 1:
            return np.array(
                [self.epsilon / self.tau * self.D_knudsen(T, gas.species[0])]
            )
        else:
            n_species = len(gas.species)
            return (
                self.epsilon
                / self.tau
                / 2
                * np.array(
                    [
                        [
                            1
                            / (
                                1 / gas.D_ij(i, j, T, P)
                                + 1 / self.D_knudsen(T, gas.species[i])
                            )
                            + 1
                            / (
                                1 / gas.D_ij(i, j, T, P)
                                + 1 / self.D_knudsen(T, gas.species[j])
                            )
                            for j in range(n_species)
                        ]
                        for i in range(n_species)
                    ]
                )
            )

    def dc_dl(
        self, x: np.ndarray, mol_flux: np.ndarray, D: np.ndarray, T: float, gas: Mixture
    ) -> np.ndarray:
        """
        Molar concentration gradient along layer thickness [mol/m^4].

        Parameters
        ----------
        x : numpy.ndarray
            Molar concentrations along layer thickness [Pa]
        mol_flux : float
            molar flux [mol/m^2.s]
        D : numpy.ndarray
            ???
        T : float
            Temperature [K]
        gas : Mixture
            Mixture of species

        Returns
        -------
        numpy.ndarray
            Molar concentration gradient of each species [mol/m^4]

        Notes
        -----
        * This function assumes: (i) no transiency (ii) multi-component mixture (iii) ideal gas law
        * Note that the molar flux in the diffusion equations is equal to -mol_flux

        """
        P_gas = np.sum(x) * R * T

        if isinstance(gas.species, Specie) or len(gas.species) == 1:
            return mol_flux / D / P_gas * R * T
        else:
            invD = np.zeros_like(D, dtype=float)
            offdiag = ~np.eye(D.shape[0], dtype=bool)
            np.divide(1.0, D, out=invD, where=offdiag)

            sum_1 = invD @ x
            sum_2 = invD @ mol_flux

            dc_dy = (mol_flux * sum_1 - x * sum_2) / P_gas * R * T
            return dc_dy

    def dP_dl(
        self, mol_flux: np.ndarray, T: float, P: np.ndarray, gas: Mixture, delta: float
    ) -> np.ndarray:
        """
        Partial pressures at the reaction site [Pa].

        Parameters
        ----------
        mol_flux : float
            molar flux [mol/m^2.s]
        T : float
            Temperature [K]
        P : np.ndarray
            Partial pressures [Pa]
        gas : Mixture
            Mixture of species
        delta : float
            ???

        Returns
        -------
        numpy.ndarray
            Partial pressures at the reaction site [Pa]

        Notes
        -----
        * This function assumes: (i) no transiency (ii) binary mixture (iii) ideal gas law
        * Stefan-Maxwell model for diffusion

        """
        D = self.D_eff(T, sum(P), gas)

        def molar_fractions(y, P):
            return self.dc_dl(P / (R * T), mol_flux, D, T, gas) * R * T

        solution = solve_ivp(molar_fractions, (0, delta), P)
        return solution.y[:, -1]

    def flux(
        self,
        temperature: float | np.ndarray,
        gas: Mixture,
        concentrations: np.ndarray,
        concentration_gradient: np.ndarray,
    ) -> np.ndarray:
        r"""
        Molar fluxes from Stefan-Maxwell and Knudsen diffusion, for the resolved model.

        The pairwise molecular diffusion (Stefan-Maxwell) acts in series with the
        Knudsen diffusion of each species, as the Dusty-Gas Model without its
        pressure-driven term; this needs no species viscosities (e.g. CO, CO2). The
        Knudsen term makes the equations solvable for the fluxes, which
        Stefan-Maxwell alone gives only relative to each other. D_eff and dc_dl
        (the lumped form, with Knudsen folded into each pair) are not used.

        Parameters
        ----------
        temperature : float
            Temperature [K].
        gas : Mixture
            Gas mixture, any number of species.
        concentrations : array_like
            Species concentrations [mol/m^3], shaped (n_s, ...).
        concentration_gradient : array_like
            Concentration gradients [mol/m^4], same shape as concentrations.

        Returns
        -------
        numpy.ndarray
            Species molar fluxes [mol/(m^2 s)], shaped (n_s, ...).

        Notes
        -----
        .. math:: \frac{N_i}{D_{K,i}} + \sum_{j \neq i} \frac{x_j N_i - x_i N_j}{D_{ij}} = -\frac{d c_i}{dx}

        """
        return _diffusion_flux(
            self, temperature, gas, concentrations, concentration_gradient, False
        )

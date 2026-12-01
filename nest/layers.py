"""
Module providing the classes and functions for the material layers in the single repeating unit.
"""

from typing import overload

import numpy as np
from scipy.optimize import newton
from scipy.integrate import solve_ivp
from scipy.constants import pi

from nest.constants import R, F, P_atm, P_0
from nest.properties import Specie, Mixture, BasicSpecies
from nest.degradation import NoDegradation


class Kinetic:
    """
    Kinetic model for eletrochemical reaction.

    Parameters
    ----------
    gas : Mixture or Specie
        gas produced/consumed in reaction
    nu : numpy.ndarray
        reaction stoichoimetric coefficients
    n_e : float
        electron moles transfered in half-reaction
    alpha : float
        charge transfer coefficient - forward reaction
    beta : float
        charge transfer coefficient - reverse reaction
    gamma : float
        pre-exponential kinetic factor [A/(m^2 K^theta)]
    p : numpy.ndarray
        exponential factors for partial pressure dependency
    theta : float
        exponential factor for temperature dependency
    E_act : float
        activation energy for temperature dependency [J/mol.K]
    exchange_current_prefactor : float, optional
        TPB-based pre-exponential kinetic factor [A/(m K^theta)].
        Cannot be supplied together with gamma.

    Notes
    -----
    * General exchange current density equation from Ref. [1]
    * The half-reaction assumed as an heteregenous reaction (see Ref. [1])
    * No current losses

    References
    ----------
    1. https://doi.org/10.1016/j.pecs.2020.100902

    """

    def __init__(
        self,
        gas: Mixture | Specie = Mixture((BasicSpecies.H2,)),
        nu: np.ndarray = np.array([0]),
        n_e: float = 2.0,
        alpha: float = 0.0,
        beta: float = 0,
        gamma: float | None = None,
        p: np.ndarray = np.array([0]),
        theta: float = 1.0,
        E_act: float = 0.0,
        C: float = 1e-5,
        exchange_current_prefactor=None,
    ):
        if gamma is not None and exchange_current_prefactor is not None:
            raise ValueError(
                "Supply either gamma or exchange_current_prefactor, not both"
            )
        # Related to reaction balance
        self.gas = gas if isinstance(gas, Mixture) else Mixture(gas)
        self.nu = np.array(nu)
        self.n_e = n_e
        # Related to exchange current density
        self.alpha = alpha
        self.beta = beta
        self.gamma = 0.0 if gamma is None else gamma
        self.exchange_current_prefactor = exchange_current_prefactor
        self.p = np.array(p)
        self.theta = theta
        self.E_act = E_act
        self.C = C

    def j_0(self, T: float, Ps: np.ndarray) -> float:
        r"""
        Exchange current density [A/m^2] or current per TPB length [A/m].

        .. math::
            j_0 = \gamma \, T^{\theta} \exp\left(-\frac{E_{\mathrm{act}}}{R T}\right) \prod_i \left(\frac{P_i}{P_{\mathrm{atm}}}\right)^{p_i}

        Parameters
        ----------
        T : float
            Temperature [K]
        Ps : numpy.ndarray
            Partial pressures [Pa]

        Returns
        -------
        float or numpy.ndarray
            Exchange current density [A/m^2] or current per TPB length [A/m]

        """
        Ps = np.atleast_1d(np.asarray(Ps, dtype=float))
        p = self.p.reshape((-1,) + (1,) * (Ps.ndim - 1))
        prefactor = (
            self.gamma
            if self.exchange_current_prefactor is None
            else self.exchange_current_prefactor
        )
        return (
            prefactor
            * T**self.theta
            * np.exp(-self.E_act / (R * T))
            * np.prod((Ps / P_atm) ** p, axis=0)
        )

    def mol_flux(self, j: float) -> np.ndarray:
        r"""
        Molar flux [mol/(m^2 s)].

        .. math::
            J_{s_i} = \frac{\nu_i \, j}{n_e F}

        Parameters
        ----------
        j : float
            Current density [A/m^2], current per TPB length [A/m], or
            volumetric current [A/m^3].

        Returns
        -------
        numpy.ndarray
            Molar flux of each species [mol/(m^2 s)] (per TPB length or volume when j is)

        """
        return self.nu * j / (self.n_e * F)

    def V_nernst_half(self, T, Ps):
        r"""
        Voltage for electrode side reaction [V].

        .. math::
            V = \frac{1}{n_e F} \sum_i \nu_i \, g_i(T, P_i), \qquad \text{or} \qquad V = \frac{RT}{n_e F} \sum_i \nu_i \log\left(\frac{P_i}{P_0}\right)

        Parameters
        ----------
        T : float
            Temperature [K]
        Ps : numpy.ndarray
            Partial pressures

        Returns
        -------
        float or numpy.ndarray
            Half-reaction Nernst voltage [V]

        Notes
        -----
        For multidimensional Ps, species occupy the first axis and the
        remaining axes represent spatial locations.

        """
        if np.ndim(Ps) > 1:
            potential = self.Vt_nernst_half(T)
            for nu, partial_pressure in zip(self.nu, Ps):
                if nu != 0:
                    potential += (
                        R * T / (self.n_e * F) * nu * np.log(partial_pressure / P_0)
                    )
            return potential
        # if isinstance(self.gas.species, Specie):
        #     return self.nu[0] * self.gas.species.g(T, Ps[0]) / (self.n_e * F)
        else:
            return sum(
                nu_i * gas_i.g(T, Ps_i)
                for nu_i, gas_i, Ps_i in zip(self.nu, self.gas.species, Ps)
            ) / (self.n_e * F)

    def V_thermoneutral_half(self, T):
        r"""
        Voltage for electrode side reaction [V].

        .. math::
            V_{\mathrm{tn}} = \frac{1}{n_e F} \sum_i \nu_i \, h_i(T)

        Parameters
        ----------
        T : float
            Temperature [K]

        Returns
        -------
        float
            Half-reaction thermoneutral voltage [V]

        """
        # if isinstance(self.gas.species, Specie):
        #     return self.nu[0] * self.gas.species.h(T) / (self.n_e * F)
        # else:
        return sum(
            nu_i * gas_i.h(T) for nu_i, gas_i in zip(self.nu, self.gas.species)
        ) / (self.n_e * F)

    def Vt_nernst_half(self, T):
        r"""
        Voltage for electrode side reaction at reference pressure [V].

        .. math::
            V^0 = \frac{1}{n_e F} \sum_i \nu_i \, g_i^0(T)

        Parameters
        ----------
        T : float
            Temperature [K]

        Returns
        -------
        float
            Half-reaction voltage at reference pressure [V]

        """
        # if isinstance(self.gas.species, Specie):
        #     return self.nu[0] * self.gas.species.gT(T) / (self.n_e * F)
        # else:
        return sum(
            nu_i * gas_i.gT(T) for nu_i, gas_i in zip(self.nu, self.gas.species)
        ) / (self.n_e * F)

    def V(self, j: float, T: float, j0: float) -> float:
        """
        Voltage [V].

        Parameters
        ----------
        j : float
            Activation overpotential [V]
        T : float
            Temperature [K]
        j0 : float
            Exchange current density [A/m^2] or current per TPB length [A/m]

        Returns
        -------
        float
            Activation overpotential [V] (always 0 for the base model)

        Notes
        -----
        * It works as a pseudo-abstract method

        """
        return 0


class ButlerVolmer(Kinetic):
    r"""
    Butler-Volmer half-reaction kinetics.

    .. math::
        j = j_0^{a/c} \left[ \exp\left( -\alpha_{a/c} \frac{n_e F \eta_{\mathrm{act}}^{a/c}}{R T} \right) - \exp\left( -(1 - \alpha_{a/c}) \frac{n_e F \eta_{\mathrm{act}}^{a/c}}{R T} \right) \right]

    Parameters
    ----------
    gas : Mixture
        species that are produced/consumed in reaction (no ions)
    nu : numpy.ndarray
        stoichoimetric coefficients of reaction
    n_e : float
        number of electron moles transfered in half-reaction
    alpha : float
        charge transfer coefficient - forward reaction
    beta : float
        charge transfer coefficient - reverse reaction
    gamma : float
        pre-exponential kinetic factor [A/(m^2 K^theta)]
    p : numpy.ndarray
        exponential factors for partial pressure dependency
    theta : float
        exponential factor for Arrhenius equation
    E_act : float
        activation energy for Arrhenius equation [J/mol.K]
    exchange_current_prefactor : float, optional
        TPB-based pre-exponential kinetic factor [A/(m K^theta)].

    """

    def j(
        self, V: float | np.ndarray, T: float | np.ndarray, j0: float | np.ndarray
    ) -> float | np.ndarray:
        """
        Current density [A/m^2] or current per TPB length [A/m].

        Parameters
        ----------
        V : float
            Activation overpotential [V]
        T : float
            Temperature [K]
        j0 : float
            Exchange current density [A/m^2] or current per TPB length [A/m]

        Returns
        -------
        float or numpy.ndarray
            Current density [A/m^2] or current per TPB length [A/m]

        """
        V, T, j0 = np.asarray(V), np.asarray(T), np.asarray(j0)
        return j0 * (
            np.expm1(self.alpha * self.n_e * F * V / (R * T))
            - np.expm1(-self.beta * self.n_e * F * V / (R * T))
        )

    def dj_dV(
        self, V: float | np.ndarray, T: float | np.ndarray, j0: float | np.ndarray
    ) -> float | np.ndarray:
        """
        First derivative of current density by voltage [A/m^2.V] or [A/m.V].

        Parameters
        ----------
        V : float
            Activation overpotential [V]
        T : float
            Temperature [K]
        j0 : float
            Exchange current density [A/m^2] or current per TPB length [A/m]

        Returns
        -------
        float or numpy.ndarray
            First derivative of current density by voltage [A/m^2.V] or [A/m.V]

        """
        V, T, j0 = np.asarray(V), np.asarray(T), np.asarray(j0)
        return j0 * (
            self.alpha
            * self.n_e
            * F
            / (R * T)
            * np.exp(self.alpha * self.n_e * F * V / (R * T))
            + self.beta
            * self.n_e
            * F
            / (R * T)
            * np.exp(-self.beta * self.n_e * F * V / (R * T))
        )

    def dj_dV2(
        self, V: float | np.ndarray, T: float | np.ndarray, j0: float | np.ndarray
    ) -> float | np.ndarray:
        """
        Second derivative of current density by voltage [A/m^2.V^2] or [A/m.V^2].

        Parameters
        ----------
        V : float
            Activation overpotential [V]
        T : float
            Temperature [K]
        j0 : float
            Exchange current density [A/m^2] or current per TPB length [A/m]

        Returns
        -------
        float or numpy.ndarray
            Second derivative of current density by voltage [A/m^2.V^2] or [A/m.V^2]

        """
        V, T, j0 = np.asarray(V), np.asarray(T), np.asarray(j0)
        return j0 * (
            (self.alpha * self.n_e * F / (R * T)) ** 2
            * np.exp(self.alpha * self.n_e * F * V / (R * T))
            - (self.beta * self.n_e * F / (R * T)) ** 2
            * np.exp(-self.beta * self.n_e * F * V / (R * T))
        )

    def V(self, j: float, T: float, j0: float) -> float:
        """
        Activation overpotential [V].

        Parameters
        ----------
        j : float
            Current density [A/m^2] or current per TPB length [A/m]
        T : float
            Temperature [K]
        j0 : float
            Exchange current density [A/m^2] or current per TPB length [A/m]

        Returns
        -------
        float or numpy.ndarray
            Activation overpotential [V]

        Notes
        -----
        * Linear, Sinh and Tafel approximations come from the mathematical approximations of
          BV under restriced conditions [1].
        * This function is not compatible with JAX package, because of the use of
          scipy.optimize.newton function
        * Note that j0 is passed as an argument to reduce the computational work

        References
        ----------
        1. https://doi.org/10.1016/j.pecs.2020.100902

        """
        if any(np.ndim(value) > 0 for value in (j, T, j0)):
            return np.vectorize(self.V, otypes=[float])(j, T, j0)
        # Finding V guess
        if abs(j) <= j0:
            # Linear approximation
            guess = R * T / (self.n_e * F) * (j / j0)
        elif (0.5 <= self.alpha / self.beta <= 1.5) and abs(j / j0) < 3:
            # Sinh approximation: sinh(x) = (exp(x)-exp(-x))/2
            # Comment: only better at limited conditions where alpha/beta approx. 1
            coef = self.alpha if j > 0 else -self.beta
            guess = R * T / (coef * self.n_e * F) * np.arcsinh(abs(j) / j0 / 2)
        else:
            # Taffel approximation
            coef = self.alpha if j > 0 else -self.beta
            guess = R * T / (coef * self.n_e * F) * np.log(abs(j) / j0)
        # Root finding
        return newton(
            lambda x: self.j(x, T, j0) - j,
            guess,
            fprime=lambda x: self.dj_dV(x, T, j0),
            fprime2=lambda x: self.dj_dV2(x, T, j0),
        )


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


class PorousTransport:
    r"""
    Generic diffusion over porous media.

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

    def __init__(self, dp=0.0, epsilon=0.0, tau=0.0):
        self.dp = dp
        self.epsilon = epsilon
        self.tau = tau

    def D_knudsen(self, T: float, specie: Specie) -> float:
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

    def dusty_gas_flux(
        self,
        temperature: float,
        gas: Mixture,
        concentrations: np.ndarray,
        concentration_gradient: np.ndarray,
    ) -> np.ndarray:
        """Calculate binary molar fluxes using the Dusty-Gas Model.

        Parameters
        ----------
        temperature : float
            Temperature [K].
        gas : Mixture
            Two-species gas mixture.
        concentrations : array_like
            Species concentrations [mol/m^3], shaped (2, ...).
        concentration_gradient : array_like
            Concentration gradients [mol/m^4], same shape as concentrations.

        Returns
        -------
        flux : ndarray
            Species molar fluxes [mol/(m^2 s)], shaped (2, ...).

        Notes
        -----
        Accounts for molecular diffusion, Knudsen diffusion, and pressure-driven transport.

        """
        if len(gas.species) != 2:
            raise ValueError("Dusty-Gas Model requires a binary mixture")
        T = float(temperature)
        c = np.asarray(concentrations, dtype=float)
        grad_c = np.asarray(concentration_gradient, dtype=float)

        # Local gas pressure and mole fractions.
        pressure = R * T * c.sum(axis=0)
        x = c / c.sum(axis=0)

        # Effective molecular and Knudsen diffusivities [m²/s].
        porosity_factor = self.epsilon / self.tau
        D12 = porosity_factor * gas.D_ij(0, 1, T, pressure)
        DK = porosity_factor * np.array(
            [self.D_knudsen(T, specie) for specie in gas.species]
        )

        # Gas viscosity [Pa s] and porous permeability [m²].
        viscosity = gas.viscosity(T, x)
        permeability = porosity_factor * self.dp**2 / 32

        # Coefficient matrix of the binary dusty-gas equations.
        matrix = np.empty(pressure.shape + (2, 2))
        matrix[..., 0, 0] = 1 / DK[0] + x[1] / D12
        matrix[..., 0, 1] = -x[0] / D12
        matrix[..., 1, 0] = -x[1] / D12
        matrix[..., 1, 1] = 1 / DK[1] + x[0] / D12

        driving = -grad_c - permeability / viscosity * c / DK.reshape(
            (2,) + (1,) * (c.ndim - 1)
        ) * (R * T * grad_c.sum(axis=0))

        rhs = np.moveaxis(driving, 0, -1)[..., None]
        flux = np.linalg.solve(matrix, rhs)[..., 0]

        return np.moveaxis(flux, -1, 0)

    def dP_dl(
        self, mol_flux: np.ndarray, T: float, P: np.ndarray, gas: Mixture, delta: float
    ) -> np.ndarray:
        """
        Pressure drop along layer thickness [Pa/m].

        Parameters
        ----------
        mol_flux : float
            molar flux [mol/m^2]
        T : float
            Temperature [K]
        P : float
            Pressure [Pa]
        gas : Mixture
            Mixture of species
        delta : float
            Thickness of the porous layer [m]

        Returns
        -------
        numpy.ndarray
            Input pressure P, unchanged [Pa] (no transport losses in the base model)

        Notes
        -----
        * Works as a pseudo-abstract method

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

    def D_eff(self, T: float, P: float, gas: Mixture) -> np.ndarray:
        """
        Effective binary diffusivity [m^2/s].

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
            D_ij = gas.D_ij(0, 1, T, P)
            return np.array(
                [
                    1
                    / (
                        (self.epsilon / self.tau * self.D_knudsen(T, gas.species[i]))
                        ** (-1)
                        + (self.epsilon / self.tau * D_ij) ** (-1)
                    )
                    for i in range(2)
                ]
            )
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
        diffusion mass transfer model
    pol_deg : bool, optional
        flags if degradation for polarization resistance is active
    ohm_deg : bool, optional
        flags if degradation for ohmic resistance is active
    elements : int, optional
        number of elements for spatial discretization of layer
    tpb_density : float, optional
        Triple-phase-boundary length per electrode volume [m^-2].
        for volumetric Faradaic current with TPB-based kinetics.
    capacitance_volumetric : float, optional
        Volumetric double-layer capacitance [F/m^3].

    """

    def __init__(
        self,
        delta=0.0,
        kinetic=Kinetic(),
        conductivity=Conductivity(),
        transport=PorousTransport(),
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

    def i_F_vol(self, V, T, Ps):
        """
        Volumetric Faradaic current [A/m^3] for TPB-based Butler-Volmer kinetics.

        Parameters
        ----------
        V : float or numpy.ndarray
            Activation overpotential [V].
        T : float
            Temperature [K].
        Ps : numpy.ndarray
            Partial pressures [Pa], with species on the first axis.

        Returns
        -------
        float or numpy.ndarray
            Volumetric Faradaic current [A/m^3]

        """
        if getattr(self.kinetic, "exchange_current_prefactor", None) is None:
            raise ValueError("i_F_vol requires TPB-based kinetics")
        if not isinstance(self.kinetic, ButlerVolmer):
            raise TypeError("i_F_vol requires a ButlerVolmer kinetic model")
        if self.tpb_density is None:
            raise ValueError("i_F_vol requires tpb_density")
        return self.tpb_density * self.kinetic.j(V, T, self.kinetic.j_0(T, Ps))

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
            ohm_deg : float
                material variable for ohmic degradation ratio (if degradation is active)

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
            delta += self.degradation.ohm_deg(kwargs["ohm_deg"])
        return delta / self.conductivity.sigma(T)

    def charge_balance(
        self,
        potential: np.ndarray,
        concentrations: np.ndarray,
        T: float,
        sign: int,
        *,
        start_current: float | np.ndarray = 0.0,
        end_current: float | np.ndarray = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Transient charge balance in a discretized electrode.

        Parameters
        ----------
        potential : numpy.ndarray
            Electronic-minus-ionic potential [V], shaped (n_z, n_x).
        concentrations : numpy.ndarray
            Species concentrations [mol/m^3], shaped (n_s, n_z, n_x).
        T : float
            Temperature [K]
        sign : int
            Sign of the equilibrium potential: +1 for the fuel electrode, -1 for the air electrode.
        start_current, end_current : float or numpy.ndarray, optional
            Ionic current densities at the first and last faces [A/m^2].

        Returns
        -------
        potential_rate : numpy.ndarray
            Potential derivatives [V/s], shaped (n_z, n_x).
        species_source : numpy.ndarray
            Faradaic species source [mol/(m^3 s)], shaped (n_s, n_z, n_x).

        Notes
        -----
        .. math:: C_{vol} \frac{d\psi}{dt} = \frac{dj_{ion}}{dz} - i_F

        """
        if self.capacitance_volumetric is None:
            raise ValueError("charge_balance requires capacitance_volumetric")
        spacing = self.delta / potential.shape[0]
        pressures = R * T * concentrations

        overpotential = potential - sign * self.kinetic.V_nernst_half(T, pressures)
        reaction_current = self.i_F_vol(overpotential, T, pressures)

        ionic_current = np.empty((potential.shape[0] + 1,) + potential.shape[1:])
        ionic_current[0], ionic_current[-1] = start_current, end_current
        ionic_current[1:-1] = (
            self.conductivity.sigma(T) * np.diff(potential, axis=0) / spacing
        )
        potential_rate = (
            np.diff(ionic_current, axis=0) / spacing - reaction_current
        ) / self.capacitance_volumetric
        species_source = np.moveaxis(
            self.kinetic.mol_flux(reaction_current[..., None]), -1, 0
        )
        return potential_rate, species_source

    def gas_balance(
        self,
        concentrations: np.ndarray,
        T: float,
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
        T : float
            Temperature [K]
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
        transport = self.transport

        molar_flux = np.zeros((n_species, n_z + 1) + concentrations.shape[2:])
        molar_flux[:, 0], molar_flux[:, -1] = start_flux, end_flux
        if n_z > 1:
            molar_flux[:, 1:-1] = transport.dusty_gas_flux(
                T,
                gas,
                (concentrations[:, :-1] + concentrations[:, 1:]) / 2,
                (concentrations[:, 1:] - concentrations[:, :-1]) / spacing,
            )
        if channel_concentrations is not None:
            edge, direction = (0, 1) if channel_at_start else (-1, -1)
            molar_flux[:, edge] = transport.dusty_gas_flux(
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
        return self.transport.dP_dl(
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


def interface_flux(
    first: Layer,
    second: Layer,
    c_first: np.ndarray,
    c_second: np.ndarray,
    T: float,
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
    T : float
        Temperature [K]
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
    if first.transport is second.transport:
        return first.transport.dusty_gas_flux(T, gas, face, (c2 - c1) / (d1 + d2))

    # Different materials: add the two half-cell transport resistances in series.
    n_species, n_x = c1.shape
    basis = np.broadcast_to(np.eye(n_species)[:, None, :], (n_species, n_x, n_species))
    matrices = [
        -np.moveaxis(
            layer.transport.dusty_gas_flux(
                T, gas, np.broadcast_to(face[..., None], basis.shape), basis
            ),
            0,
            1,
        )
        for layer in (first, second)
    ]
    resistance = d1 * np.linalg.inv(matrices[0]) + d2 * np.linalg.inv(matrices[1])
    return -np.linalg.solve(resistance, (c2 - c1).T[..., None])[..., 0].T

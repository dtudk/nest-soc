"""
Electrochemical kinetic models for the electrode layers.
"""

import numpy as np
from scipy.optimize import newton

from nest.constants import R, F, P_atm, P_0
from nest.properties import Specie, Mixture, BasicSpecies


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
                    # Not in place: with T per element, potential grows to Ps[0].shape
                    potential = potential + (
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

"""
Cell layers with analytical gradients.
"""

import numpy as np

from nest import layers
from nest.constants import F, R
from nest.grad._utils import as_output
from nest.grad.degradation import DegradationGradients, NoDegradation
from nest.grad.differentiable import differentiable
from nest.grad.kinetics import ButlerVolmer, Kinetic
from nest.grad.transports import FluxGradients, NoTransportLoss, PorousTransport


class Conductivity(layers.Conductivity):
    """
    Conductivity model with analytical gradients.

    Same parameters as :class:`nest.layers.Conductivity`. Gradients are
    element-wise in ``T``. Use :meth:`resistivity` for derivatives that stay
    finite for the default ``sigma0 = inf`` (no resistance).
    """

    @differentiable
    def sigma(self, T):
        """
        Material conductivity [S/m], see :meth:`nest.layers.Conductivity.sigma`.

        Parameters
        ----------
        T : float or numpy.ndarray
            Temperature [K].

        Returns
        -------
        float or numpy.ndarray
            Conductivity [S/m].
        """
        return as_output(super().sigma(T))

    @sigma.grad("T")
    def _sigma_grad_T(self, T):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.layers.Conductivity.sigma`

        Returns
        -------
        float or numpy.ndarray
            Conductivity derivative [S/m.K]; 0 for ``sigma0 = inf`` (constant).
        """
        T = np.asarray(T, dtype=float)
        if np.isinf(self.sigma0):
            return as_output(np.zeros(T.shape))
        return as_output(super().sigma(T) * (self.theta / T + self.E_act / (R * T**2)))

    @differentiable
    def resistivity(self, T):
        """
        Material resistivity [Ohm m], the inverse of :meth:`sigma`.

        Parameters
        ----------
        T : float or numpy.ndarray
            Temperature [K].

        Returns
        -------
        float or numpy.ndarray
            Resistivity [Ohm m]; 0 for ``sigma0 = inf``.
        """
        return as_output(1 / np.asarray(super().sigma(T), dtype=float))

    @resistivity.grad("T")
    def _resistivity_grad_T(self, T):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.layers.Conductivity.resistivity`

        Returns
        -------
        float or numpy.ndarray
            Resistivity derivative [Ohm m/K].
        """
        T = np.asarray(T, dtype=float)
        rho = np.asarray(self.resistivity(T))
        return as_output(-rho * (self.theta / T + self.E_act / (R * T**2)))


def _require(value, cls, name: str):
    """
    Check that a layer component is a gradient-aware model.

    Parameters
    ----------
    value : object
        component to check
    cls : type
        required ``nest.grad`` class
    name : str
        component name, for the error message

    Raises
    ------
    TypeError
        if ``value`` is not an instance of ``cls``
    """
    if not isinstance(value, cls):
        raise TypeError(
            f"{name} must be a {cls.__module__}.{cls.__qualname__}, got "
            f"{type(value).__module__}.{type(value).__qualname__}; build it from nest.grad"
        )


class Layer(layers.Layer):
    """
    Cell layer with analytical gradients.

    Same parameters as :class:`nest.layers.Layer`. The components must be
    ``nest.grad`` models (:class:`Kinetic`, :class:`Conductivity`,
    :class:`PorousTransport`, a :mod:`nest.grad.degradation` model); base
    ``nest`` components raise a :class:`TypeError`, since their gradients are
    missing. ``None`` gives a fresh default component (the base class shares
    one default instance between layers).

    Methods take one location: scalar ``j`` and ``T``, 1-D ``Ps``. A
    ``pol_deg`` or ``ohm_deg`` of ``None`` means the initial material value
    ``degradation.m0``.
    """

    # The nest.grad components (checked in __init__), for the type checker
    kinetic: Kinetic
    conductivity: Conductivity
    transport: PorousTransport | None
    degradation: DegradationGradients

    def __init__(
        self,
        delta=0.0,
        kinetic=None,
        conductivity=None,
        transport=None,
        degradation=None,
        elements=2,
        tpb_density=None,
        capacitance_volumetric=None,
    ):
        kinetic = Kinetic() if kinetic is None else kinetic
        conductivity = Conductivity() if conductivity is None else conductivity
        degradation = NoDegradation() if degradation is None else degradation
        _require(kinetic, Kinetic, "kinetic")
        _require(conductivity, Conductivity, "conductivity")
        if transport is not None:  # None, as in the base class: no transport model
            _require(transport, PorousTransport, "transport")
        _require(degradation, DegradationGradients, "degradation")
        super().__init__(
            delta,
            kinetic,
            conductivity,
            transport,
            degradation,
            elements,
            tpb_density,
            capacitance_volumetric,
        )

    def _material(self, m):
        """
        Material variable, with ``None`` meaning the initial value.

        Parameters
        ----------
        m : float or None
            material variable

        Returns
        -------
        float
            ``m``, or ``degradation.m0`` if ``m`` is None
        """
        return self.degradation.m0 if m is None else m

    def _ohm_terms(self, T, ohm_deg):
        """
        Effective thickness and resistivity of the ohmic voltage.

        Parameters
        ----------
        T : float
            temperature [K]
        ohm_deg : float or None
            material variable for ohmic degradation

        Returns
        -------
        tuple of float
            ``(delta, rho, drho_dT)``: thickness including the ohmic degradation [m],
            resistivity [Ohm m] and its temperature derivative [Ohm m/K]
        """
        delta = self.delta
        if self.degradation.ohm_active:
            delta += self.degradation.ohm_deg(self._material(ohm_deg))
        resistivity = self.conductivity.resistivity
        return delta, resistivity(T), resistivity.grad_T(T)

    @differentiable
    def V_ohm(self, j, T, ohm_deg=None, **kwargs):
        """
        Ohmic voltage [V], see :meth:`nest.layers.Layer.V_ohm`.

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        ohm_deg : float, optional
            material variable for ohmic degradation; None means ``degradation.m0``
        **kwargs
            not used (compatibility with the base call sites)

        Returns
        -------
        float
            Ohmic voltage [V]
        """
        return as_output(super().V_ohm(j, T, ohm_deg=self._material(ohm_deg)))

    @V_ohm.grad("j")
    def _V_ohm_grad_j(self, j, T, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_j` :meth:`~nest.grad.layers.Layer.V_ohm`

        Returns
        -------
        float
            area-specific resistance [Ohm m^2]
        """
        delta, rho, _ = self._ohm_terms(T, ohm_deg)
        return as_output(np.zeros(np.shape(j)) + delta * rho)

    @V_ohm.grad("T")
    def _V_ohm_grad_T(self, j, T, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.layers.Layer.V_ohm`

        Returns
        -------
        float
            voltage derivative [V/K]
        """
        delta, _, drho_dT = self._ohm_terms(T, ohm_deg)
        return as_output(np.asarray(j, dtype=float) * delta * drho_dT)

    @V_ohm.grad("ohm_deg")
    def _V_ohm_grad_ohm_deg(self, j, T, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_{\omega}` :meth:`~nest.grad.layers.Layer.V_ohm`

        Returns
        -------
        float
            voltage derivative per unit material variable; 0 without active ohmic degradation
        """
        if not self.degradation.ohm_active:
            return as_output(np.zeros(np.shape(j)))
        dh = self.degradation.ohm_deg.grad_m(self._material(ohm_deg))
        return as_output(
            np.asarray(j, dtype=float) * dh * self.conductivity.resistivity(T)
        )

    def _ohm_deg_terms(self, ohm_deg):
        """
        Thickness increase from ohmic degradation and its derivative, element-wise.

        Parameters
        ----------
        ohm_deg : float, numpy.ndarray or None
            material variable for ohmic degradation; None means ``degradation.m0``

        Returns
        -------
        tuple
            ``(delta_extra, d delta_extra / d ohm_deg)`` [m] and [m per material
            unit], shaped like ``ohm_deg``; zeros without active ohmic degradation
        """
        m = np.asarray(self._material(ohm_deg), dtype=float)
        if not self.degradation.ohm_active:
            return np.zeros(m.shape), np.zeros(m.shape)
        values = [
            (
                self.degradation.ohm_deg(float(v)),
                self.degradation.ohm_deg.grad_m(float(v)),
            )
            for v in m.ravel()
        ]
        extra, slope = (np.reshape([v[k] for v in values], m.shape) for k in (0, 1))
        return extra, slope

    @differentiable
    def asr(self, T, ohm_deg=None, **kwargs):
        """
        Area-specific resistance [Ohm m^2], see :meth:`nest.layers.Layer.asr`.

        Parameters
        ----------
        T : float or numpy.ndarray
            temperature [K]; an array gives one value per element
        ohm_deg : float, numpy.ndarray or None
            material variable for ohmic degradation, e.g. one per element; None
            means ``degradation.m0``
        **kwargs
            not used (compatibility with the base call sites)

        Returns
        -------
        float or numpy.ndarray
            area-specific resistance [Ohm m^2]
        """
        return as_output(super().asr(T, ohm_deg=self._material(ohm_deg)))

    @asr.grad("T")
    def _asr_grad_T(self, T, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.layers.Layer.asr`

        Returns
        -------
        float or numpy.ndarray
            derivative [Ohm m^2/K], element-wise
        """
        extra, _ = self._ohm_deg_terms(ohm_deg)
        return as_output((self.delta + extra) * self.conductivity.resistivity.grad_T(T))

    @asr.grad("ohm_deg")
    def _asr_grad_ohm_deg(self, T, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_{\omega}` :meth:`~nest.grad.layers.Layer.asr`

        Returns
        -------
        float or numpy.ndarray
            derivative per material unit, element-wise; 0 without active ohmic degradation
        """
        _, slope = self._ohm_deg_terms(ohm_deg)
        return as_output(slope * self.conductivity.resistivity(T))

    def _act_partials(self, j, T, Ps, pol_deg):
        """
        Partial derivatives of the activation voltage.

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        Ps : numpy.ndarray
            partial pressures [Pa], 1-D
        pol_deg : float or None
            material variable for polarization degradation

        Returns
        -------
        dict
            ``{"j", "T", "Ps", "pol_deg"}`` derivatives; ``"Ps"`` of shape ``Ps.shape``.
            All zero unless the kinetic model is a :class:`ButlerVolmer`.
        """
        if getattr(self.kinetic, "exchange_current_prefactor", None) is not None:
            raise ValueError("V_act requires area-based kinetics")
        Ps = np.atleast_1d(np.asarray(Ps, dtype=float))
        if not isinstance(self.kinetic, ButlerVolmer):  # the base kinetic gives V = 0
            return {"j": 0.0, "T": 0.0, "Ps": np.zeros(Ps.shape), "pol_deg": 0.0}
        m = self._material(pol_deg)
        j_0 = self.kinetic.j_0(T, Ps)
        ratio = self.degradation.pol_deg(m) if self.degradation.pol_active else 1.0
        eta = self.kinetic.V(j, T, j_0 * ratio)
        slope = self.kinetic.dj_dV(eta, T, j_0 * ratio)
        deta_dj0 = -(j / (j_0 * ratio)) / slope  # w.r.t. the degraded exchange current
        partials = {
            "j": 1 / slope,
            "T": eta / T + deta_dj0 * ratio * self.kinetic.j_0.grad_T(T, Ps),
            "Ps": deta_dj0 * ratio * np.asarray(self.kinetic.j_0.grad_Ps(T, Ps)),
            "pol_deg": 0.0,
        }
        if self.degradation.pol_active:
            partials["pol_deg"] = deta_dj0 * j_0 * self.degradation.pol_deg.grad_m(m)
        return partials

    @differentiable
    def V_act(self, j, T, Ps=np.array([0]), pol_deg=None, **kwargs):
        """
        Activation voltage [V], see :meth:`nest.layers.Layer.V_act`.

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        Ps : numpy.ndarray
            partial pressures [Pa]
        pol_deg : float, optional
            material variable for polarization degradation; None means ``degradation.m0``
        **kwargs
            not used (compatibility with the base call sites)

        Returns
        -------
        float
            Activation voltage [V]
        """
        return as_output(super().V_act(j, T, Ps, pol_deg=self._material(pol_deg)))

    @V_act.grad("j")
    def _V_act_grad_j(self, j, T, Ps=np.array([0]), pol_deg=None, **kwargs):
        r"""
        :math:`\nabla_j` :meth:`~nest.grad.layers.Layer.V_act`

        Returns
        -------
        float
            voltage derivative [V m^2/A]
        """
        return as_output(self._act_partials(j, T, Ps, pol_deg)["j"])

    @V_act.grad("T")
    def _V_act_grad_T(self, j, T, Ps=np.array([0]), pol_deg=None, **kwargs):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.layers.Layer.V_act`

        Returns
        -------
        float
            voltage derivative [V/K]
        """
        return as_output(self._act_partials(j, T, Ps, pol_deg)["T"])

    @V_act.grad("Ps")
    def _V_act_grad_Ps(self, j, T, Ps=np.array([0]), pol_deg=None, **kwargs):
        r"""
        :math:`\nabla_{P_s}` :meth:`~nest.grad.layers.Layer.V_act`

        Returns
        -------
        numpy.ndarray
            voltage derivative [V/Pa], shape ``Ps.shape``
        """
        return as_output(self._act_partials(j, T, Ps, pol_deg)["Ps"])

    @V_act.grad("pol_deg")
    def _V_act_grad_pol_deg(self, j, T, Ps=np.array([0]), pol_deg=None, **kwargs):
        r"""
        :math:`\nabla_{\pi}` :meth:`~nest.grad.layers.Layer.V_act`

        Returns
        -------
        float
            voltage derivative per unit material variable; 0 without active
            polarization degradation
        """
        return as_output(self._act_partials(j, T, Ps, pol_deg)["pol_deg"])

    @differentiable
    def Ps_star(self, j, T, Ps):
        """
        Partial pressures at the reaction site [Pa], see :meth:`nest.layers.Layer.Ps_star`.

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        Ps : numpy.ndarray
            partial pressures [Pa], 1-D

        Returns
        -------
        numpy.ndarray
            Partial pressures at the reaction site [Pa]
        """
        return as_output(super().Ps_star(j, T, Ps))

    def _ps_transport(self):
        """
        Transport model of :meth:`Ps_star`.

        Returns
        -------
        PorousTransport
            ``transport``, or :class:`NoTransportLoss` without one (as the base class)
        """
        return NoTransportLoss() if self.transport is None else self.transport

    def _transport_args(self, j, T, Ps):
        """
        Arguments of ``transport.dP_dl`` used by :meth:`Ps_star`.

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        Ps : numpy.ndarray
            partial pressures [Pa]

        Returns
        -------
        tuple
            ``(mol_flux, T, Ps, gas, delta)``
        """
        return self.kinetic.mol_flux(j), T, Ps, self.kinetic.gas, self.delta

    @Ps_star.grad("j")
    def _Ps_star_grad_j(self, j, T, Ps):
        r"""
        :math:`\nabla_j` :meth:`~nest.grad.layers.Layer.Ps_star`

        Returns
        -------
        numpy.ndarray
            pressure derivative [Pa m^2/A], shape ``Ps.shape``
        """
        dP_dJ = np.asarray(
            self._ps_transport().dP_dl.grad_mol_flux(*self._transport_args(j, T, Ps))
        )
        dJ_dj = np.atleast_1d(self.kinetic.mol_flux.grad_j(j))
        return as_output(dP_dJ.reshape(np.shape(Ps) + dJ_dj.shape) @ dJ_dj)

    @Ps_star.grad("T")
    def _Ps_star_grad_T(self, j, T, Ps):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.layers.Layer.Ps_star`

        Returns
        -------
        numpy.ndarray
            pressure derivative [Pa/K], shape ``Ps.shape``
        """
        return as_output(
            self._ps_transport().dP_dl.grad_T(*self._transport_args(j, T, Ps))
        )

    @Ps_star.grad("Ps")
    def _Ps_star_grad_Ps(self, j, T, Ps):
        r"""
        :math:`\nabla_{P_s}` :meth:`~nest.grad.layers.Layer.Ps_star`

        Returns
        -------
        numpy.ndarray
            Jacobian [-] of shape ``Ps.shape + Ps.shape``
        """
        return as_output(
            self._ps_transport().dP_dl.grad_P(*self._transport_args(j, T, Ps))
        )

    def _V_partials(self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None):
        """
        Partial derivatives of the total layer voltage.

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        Ps : numpy.ndarray
            partial pressures [Pa], 1-D
        pol_deg : float or None
            material variable for polarization degradation
        ohm_deg : float or None
            material variable for ohmic degradation

        Returns
        -------
        dict
            ``{"j", "T", "Ps", "pol_deg", "ohm_deg"}`` derivatives
        """
        partials = self._act_partials(j, T, Ps, pol_deg)
        delta, rho, drho_dT = self._ohm_terms(T, ohm_deg)
        partials["j"] = partials["j"] + delta * rho
        partials["T"] = partials["T"] + j * delta * drho_dT
        partials["ohm_deg"] = self.V_ohm.grad_ohm_deg(j, T, ohm_deg)
        return partials

    @differentiable
    def V(self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None, **kwargs):
        """
        Total layer voltage [V], see :meth:`nest.layers.Layer.V`.

        Parameters
        ----------
        j : float
            current density [A/m^2]
        T : float
            temperature [K]
        Ps : numpy.ndarray
            partial pressures [Pa]
        pol_deg : float, optional
            material variable for polarization degradation; None means ``degradation.m0``
        ohm_deg : float, optional
            material variable for ohmic degradation; None means ``degradation.m0``
        **kwargs
            not used (compatibility with the base call sites)

        Returns
        -------
        float
            Total layer voltage (ohmic + activation) [V]
        """
        return as_output(
            self.V_ohm(j, T, ohm_deg=ohm_deg) + self.V_act(j, T, Ps, pol_deg=pol_deg)
        )

    @V.grad("j")
    def _V_grad_j(self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_j` :meth:`~nest.grad.layers.Layer.V`

        Returns
        -------
        float
            voltage derivative [V m^2/A]
        """
        return as_output(self._V_partials(j, T, Ps, pol_deg, ohm_deg)["j"])

    @V.grad("T")
    def _V_grad_T(self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.layers.Layer.V`

        Returns
        -------
        float
            voltage derivative [V/K]
        """
        return as_output(self._V_partials(j, T, Ps, pol_deg, ohm_deg)["T"])

    @V.grad("Ps")
    def _V_grad_Ps(self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_{P_s}` :meth:`~nest.grad.layers.Layer.V`

        Returns
        -------
        numpy.ndarray
            voltage derivative [V/Pa], shape ``Ps.shape``
        """
        return as_output(self._act_partials(j, T, Ps, pol_deg)["Ps"])

    @V.grad("pol_deg")
    def _V_grad_pol_deg(
        self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None, **kwargs
    ):
        r"""
        :math:`\nabla_{\pi}` :meth:`~nest.grad.layers.Layer.V`

        Returns
        -------
        float
            voltage derivative per unit polarization material variable
        """
        return as_output(self._act_partials(j, T, Ps, pol_deg)["pol_deg"])

    @V.grad("ohm_deg")
    def _V_grad_ohm_deg(
        self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None, **kwargs
    ):
        r"""
        :math:`\nabla_{\omega}` :meth:`~nest.grad.layers.Layer.V`

        Returns
        -------
        float
            voltage derivative per unit ohmic material variable
        """
        return self.V_ohm.grad_ohm_deg(j, T, ohm_deg)

    def _reaction_terms(
        self, potential, concentrations, T, sign, pol_deg=None, pol_factor=None
    ):
        """
        Reaction current at the gas nodes and its derivatives, as in :meth:`charge_balance`.

        Parameters
        ----------
        potential : numpy.ndarray
            potential nodes [V], shape ``(P, n_x)``
        concentrations : numpy.ndarray
            gas concentrations [mol/m^3], shape ``(S, Z, n_x)``
        T : float or numpy.ndarray
            temperature [K], scalar or one per element
        sign : int
            +1 fuel electrode, -1 air electrode
        pol_deg, pol_factor : optional
            polarization degradation, see :meth:`nest.layers.Layer.i_F_vol`

        Returns
        -------
        dict
            ``weights`` (Z, P); for the volumetric current at the gas nodes:
            ``di_deta`` (Z, n_x) [A/(m^3 V)], ``di_dc`` (S, Z, n_x) [A/mol],
            ``di_dT`` (Z, n_x) [A/(m^3 K)] and ``di_dpf`` (Z, n_x) [A/m^3], the last
            per unit exchange-current factor (pol_factor)
        """
        if not isinstance(self.kinetic, ButlerVolmer):
            raise TypeError("the resolved model requires a ButlerVolmer kinetic model")
        n_nodes, n_z = potential.shape[0], concentrations.shape[1]
        weights = layers._vertex_weights(n_nodes, n_z)
        pressures = R * T * concentrations
        kinetic = self.kinetic
        overpotential = np.tensordot(
            weights, potential, 1
        ) - sign * kinetic.V_nernst_half(T, pressures)
        if pol_factor is None:
            pol_factor = self.pol_factor(pol_deg)
        factor = 1.0 if pol_factor is None else np.asarray(pol_factor, dtype=float)
        j0_bol = np.asarray(kinetic.j_0(T, pressures))
        j0 = j0_bol * factor
        tpb_based = getattr(kinetic, "exchange_current_prefactor", None) is not None
        scale = (
            self.tpb_density
            if (tpb_based and self.tpb_density is not None)
            else 1 / self.delta
        )
        di_deta = scale * np.asarray(kinetic.j.grad_V(overpotential, T, j0))
        di_dj0 = scale * np.asarray(kinetic.j.grad_j0(overpotential, T, j0))
        dVn_dP = np.asarray(kinetic.V_nernst_half.grad_Ps(T, pressures))
        dj0_dP = np.asarray(kinetic.j_0.grad_Ps(T, pressures)) * factor
        di_dc = (di_deta * (-sign) * dVn_dP + di_dj0 * dj0_dP) * R * T
        # T at fixed concentrations: explicit T, plus the pressures p = R T c
        di_dT = (
            di_deta * (-sign) * np.asarray(kinetic.V_nernst_half.grad_T(T, pressures))
            + scale * np.asarray(kinetic.j.grad_T(overpotential, T, j0))
            + di_dj0 * np.asarray(kinetic.j_0.grad_T(T, pressures)) * factor
            + np.sum(di_dc * concentrations, axis=0) / T
        )
        return {
            "weights": weights,
            "di_deta": di_deta,
            "di_dc": di_dc,
            "di_dT": di_dT,
            "di_dpf": di_dj0 * j0_bol,
        }

    def charge_balance_jacobian(
        self,
        potential,
        concentrations,
        T,
        sign,
        *,
        start_current=0.0,
        end_current=0.0,
        pol_deg=None,
        pol_factor=None,
    ):
        r"""
        Partial derivatives of :meth:`nest.layers.Layer.charge_balance`, element by element.

        Same arguments as :meth:`nest.layers.Layer.charge_balance`; the currents enter
        linearly, so their values do not matter. All blocks act within one element
        along the channel (last axis).

        .. math:: C_{vol} \frac{d\psi}{dt} = \frac{dj_{ion}}{dz} - i_F

        Returns
        -------
        dict
            ``"potential"`` (P, P, n_x) and ``"concentrations"`` (P, S, Z, n_x):
            derivatives of the potential rate [1/s, V m^3/(mol s)];
            ``"start_current"``, ``"end_current"`` (P, n_x) [V m^2/(A s)];
            ``"source_potential"`` (S, Z, P, n_x) and ``"source_concentrations"``
            (S, Z, S, n_x): derivatives of the species source, the latter at the same gas node;
            ``"temperature"``, ``"pol_factor"`` (P, n_x) and ``"source_temperature"``,
            ``"source_pol_factor"`` (S, Z, n_x): derivatives w.r.t. a scalar temperature
            and the exchange-current factor of each element, at fixed currents
        """
        capacitance = (
            1.0 if self.capacitance_volumetric is None else self.capacitance_volumetric
        )
        n_nodes, n_x = potential.shape
        n_species, n_z = concentrations.shape[:2]
        terms = self._reaction_terms(
            potential, concentrations, T, sign, pol_deg, pol_factor
        )
        weights, di_deta, di_dc = terms["weights"], terms["di_deta"], terms["di_dc"]
        di_dT, di_dpf = terms["di_dT"], terms["di_dpf"]

        spacing = self.delta / max(n_nodes - 1, 1)
        volume = np.full(n_nodes, spacing)
        if n_nodes > 1:
            volume[[0, -1]] = spacing / 2
        denominator = (volume * capacitance)[:, None]  # (P, 1)

        cell_width = self.delta / n_z
        d_rate_d_potential = (
            -np.einsum("zp,zq,zx->pqx", weights, weights, di_deta) * cell_width
        )
        d_rate_d_T = -np.einsum("zp,zx->px", weights, di_dT) * cell_width
        d_rate_d_pf = -np.einsum("zp,zx->px", weights, di_dpf) * cell_width
        if n_nodes > 1:
            conductance = np.broadcast_to(self.conductivity.sigma(T), (n_x,)) / spacing
            d_conductance = (
                np.broadcast_to(self.conductivity.sigma.grad_T(T), (n_x,)) / spacing
            )
            for k in range(
                1, n_nodes
            ):  # ionic current on the face between nodes k-1 and k
                d_rate_d_potential[k - 1, k] += conductance
                d_rate_d_potential[k - 1, k - 1] -= conductance
                d_rate_d_potential[k, k] -= conductance
                d_rate_d_potential[k, k - 1] += conductance
                d_current = d_conductance * (potential[k] - potential[k - 1])
                d_rate_d_T[k - 1] += d_current
                d_rate_d_T[k] -= d_current
        d_rate_d_potential /= denominator[:, None]
        d_rate_d_T /= denominator
        d_rate_d_pf /= denominator
        d_rate_d_concentrations = (
            -np.einsum("zp,szx->pszx", weights, di_dc)
            * cell_width
            / denominator[:, None, None]
        )
        d_start = np.zeros((n_nodes, n_x))
        d_end = np.zeros((n_nodes, n_x))
        d_start[0] = -1 / denominator[0]
        d_end[-1] = 1 / denominator[-1]

        mol_per_charge = np.asarray(self.kinetic.nu, dtype=float) / (
            self.kinetic.n_e * F
        )
        return {
            "potential": d_rate_d_potential,
            "concentrations": d_rate_d_concentrations,
            "start_current": d_start,
            "end_current": d_end,
            "source_potential": np.einsum(
                "s,zx,zp->szpx", mol_per_charge, di_deta, weights
            ),
            "source_concentrations": np.einsum("s,tzx->sztx", mol_per_charge, di_dc),
            "temperature": d_rate_d_T,
            "pol_factor": d_rate_d_pf,
            "source_temperature": np.einsum("s,zx->szx", mol_per_charge, di_dT),
            "source_pol_factor": np.einsum("s,zx->szx", mol_per_charge, di_dpf),
        }

    def gas_balance_jacobian(
        self,
        concentrations,
        T,
        gas,
        *,
        channel_concentrations=None,
        channel_at_start=True,
    ):
        r"""
        Partial derivatives of :meth:`nest.layers.Layer.gas_balance`, element by element.

        Same arguments as :meth:`nest.layers.Layer.gas_balance` (the source and the
        boundary fluxes enter linearly: ``d(dc/dt)/d source = 1 / epsilon``). The
        transport model needs flux gradients (:class:`nest.grad.transports.FluxGradients`).

        .. math:: \epsilon \frac{dc}{dt} = -\frac{dN}{dz} + S

        Returns
        -------
        dict
            ``"concentrations"`` (S, Z, S, Z, n_x) and ``"channel"`` (S, Z, S, n_x):
            derivatives of dc/dt [1/s]; ``"flux_concentrations"`` (S, Z+1, S, Z, n_x)
            and ``"flux_channel"`` (S, Z+1, S, n_x): derivatives of the face fluxes
            [m/s]; ``"temperature"`` (S, Z, n_x) and ``"flux_temperature"``
            (S, Z+1, n_x): derivatives w.r.t. a scalar temperature; ``"source"``:
            1 / epsilon; ``"boundary_flux"``: 1 / (dz epsilon), the derivative of the
            first node w.r.t. start_flux (the last node w.r.t. end_flux has the opposite sign)
        """
        transport = self.porous_transport()
        if not isinstance(transport, FluxGradients):
            raise NotImplementedError(
                f"{type(transport).__name__} has no flux gradients; use a nest.grad transport law"
            )
        c = np.asarray(concentrations, dtype=float)
        n_species, n_z, n_x = c.shape
        spacing = self.delta / n_z
        d_flux = np.zeros((n_species, n_z + 1, n_species, n_z, n_x))
        d_flux_channel = np.zeros((n_species, n_z + 1, n_species, n_x))
        d_flux_T = np.zeros((n_species, n_z + 1, n_x))
        if n_z > 1:
            blocks = transport.flux_partials(
                T, gas, (c[:, :-1] + c[:, 1:]) / 2, (c[:, 1:] - c[:, :-1]) / spacing
            )
            Gc, Gg = (
                blocks["concentrations"],
                blocks["concentration_gradient"],
            )  # (S, S, Z-1, n_x)
            d_flux_T[:, 1:-1] = blocks["temperature"]
            for k in range(1, n_z):
                d_flux[:, k, :, k - 1] = Gc[:, :, k - 1] / 2 - Gg[:, :, k - 1] / spacing
                d_flux[:, k, :, k] = Gc[:, :, k - 1] / 2 + Gg[:, :, k - 1] / spacing
        if channel_concentrations is not None:
            face, node, direction = (
                (0, 0, 1) if channel_at_start else (n_z, n_z - 1, -1)
            )
            cc = np.asarray(channel_concentrations, dtype=float)
            blocks = transport.flux_partials(
                T,
                gas,
                (c[:, node] + cc) / 2,
                direction * (c[:, node] - cc) / (spacing / 2),
            )
            Gc, Gg = (
                blocks["concentrations"],
                blocks["concentration_gradient"],
            )  # (S, S, n_x)
            d_flux[:, face, :, node] += Gc / 2 + direction * Gg * 2 / spacing
            d_flux_channel[:, face] = Gc / 2 - direction * Gg * 2 / spacing
            d_flux_T[:, face] = blocks["temperature"]
        scale = -1 / (spacing * transport.epsilon)
        return {
            "concentrations": scale * (d_flux[:, 1:] - d_flux[:, :-1]),
            "channel": scale * (d_flux_channel[:, 1:] - d_flux_channel[:, :-1]),
            "temperature": scale * (d_flux_T[:, 1:] - d_flux_T[:, :-1]),
            "flux_concentrations": d_flux,
            "flux_channel": d_flux_channel,
            "flux_temperature": d_flux_T,
            "source": 1 / transport.epsilon,
            "boundary_flux": -scale,
        }


def interface_flux_jacobian(first, second, c_first, c_second, T, gas):
    r"""
    Partial derivatives of :func:`nest.layers.interface_flux`.

    Same arguments as :func:`nest.layers.interface_flux`, with a scalar temperature;
    both layers need transport laws with flux gradients
    (:class:`nest.grad.transports.FluxGradients`).

    .. math:: N = -\left(\Delta z_1 M_1^{-1} + \Delta z_2 M_2^{-1}\right)^{-1} \Delta c

    Returns
    -------
    dict
        ``"first"`` and ``"second"`` (S, S, n_x): derivatives w.r.t. the
        concentrations of the last node of first and the first node of second [m/s];
        ``"temperature"`` (S, n_x) [mol/(m^2 s K)]
    """
    d1 = first.delta / c_first.shape[1] / 2
    d2 = second.delta / c_second.shape[1] / 2
    c1, c2 = (
        np.asarray(c_first, dtype=float)[:, -1],
        np.asarray(c_second, dtype=float)[:, 0],
    )
    face = (d2 * c1 + d1 * c2) / (d1 + d2)
    transports = (first.porous_transport(), second.porous_transport())
    for transport in transports:
        if not isinstance(transport, FluxGradients):
            raise NotImplementedError(
                f"{type(transport).__name__} has no flux gradients; use a nest.grad transport law"
            )
    weights = (d2 / (d1 + d2), d1 / (d1 + d2))
    if layers._same_transport(*transports):
        blocks = transports[0].flux_partials(T, gas, face, (c2 - c1) / (d1 + d2))
        Gc, Gg = blocks["concentrations"], blocks["concentration_gradient"]
        return {
            "first": Gc * weights[0] - Gg / (d1 + d2),
            "second": Gc * weights[1] + Gg / (d1 + d2),
            "temperature": np.asarray(blocks["temperature"]),
        }

    # Series resistances of the two half cells; each flux law is linear in the gradient
    zero = np.zeros_like(c1)
    inverse_M = [
        np.linalg.inv(
            -np.moveaxis(
                t.flux_partials(T, gas, face, zero)["concentration_gradient"], -1, 0
            )
        )
        for t in transports
    ]  # (n_x, S, S)
    K = np.linalg.inv(d1 * inverse_M[0] + d2 * inverse_M[1])
    flux = -np.einsum("xij,jx->ix", K, c2 - c1)
    d_face = np.zeros_like(K)
    d_T = np.zeros(flux.shape)
    for d, inv, transport in zip((d1, d2), inverse_M, transports):
        gradient = np.einsum(
            "xij,jx->ix", inv, flux
        )  # M^-1 N, minus the half-cell gradient
        blocks = transport.flux_partials(T, gas, face, gradient)
        K_inv = np.einsum("xij,xjk->xik", K, inv) * d
        d_face -= np.einsum("xij,jkx->xik", K_inv, blocks["concentrations"])
        d_T -= np.einsum("xij,jx->ix", K_inv, np.asarray(blocks["temperature"]))
    d_face = np.moveaxis(d_face, 0, -1)
    K = np.moveaxis(K, 0, -1)
    return {
        "first": K + d_face * weights[0],
        "second": -K + d_face * weights[1],
        "temperature": d_T,
    }

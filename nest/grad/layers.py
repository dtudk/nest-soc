"""
Cell layers with analytical gradients.
"""

import numpy as np

from nest import layers
from nest.constants import R
from nest.grad._utils import as_output
from nest.grad.degradation import DegradationGradients, NoDegradation
from nest.grad.differentiable import differentiable
from nest.grad.kinetics import ButlerVolmer, Kinetic
from nest.grad.transports import NoTransportLoss, PorousTransport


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
            delta, kinetic, conductivity, transport, degradation, elements,
            tpb_density, capacitance_volumetric,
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
        return as_output(np.asarray(j, dtype=float) * dh * self.conductivity.resistivity(T))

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
            (self.degradation.ohm_deg(float(v)), self.degradation.ohm_deg.grad_m(float(v)))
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
        dP_dJ = np.asarray(self._ps_transport().dP_dl.grad_mol_flux(*self._transport_args(j, T, Ps)))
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
        return as_output(self._ps_transport().dP_dl.grad_T(*self._transport_args(j, T, Ps)))

    @Ps_star.grad("Ps")
    def _Ps_star_grad_Ps(self, j, T, Ps):
        r"""
        :math:`\nabla_{P_s}` :meth:`~nest.grad.layers.Layer.Ps_star`

        Returns
        -------
        numpy.ndarray
            Jacobian [-] of shape ``Ps.shape + Ps.shape``
        """
        return as_output(self._ps_transport().dP_dl.grad_P(*self._transport_args(j, T, Ps)))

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
    def _V_grad_pol_deg(self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_{\pi}` :meth:`~nest.grad.layers.Layer.V`

        Returns
        -------
        float
            voltage derivative per unit polarization material variable
        """
        return as_output(self._act_partials(j, T, Ps, pol_deg)["pol_deg"])

    @V.grad("ohm_deg")
    def _V_grad_ohm_deg(self, j, T, Ps=np.array([0]), pol_deg=None, ohm_deg=None, **kwargs):
        r"""
        :math:`\nabla_{\omega}` :meth:`~nest.grad.layers.Layer.V`

        Returns
        -------
        float
            voltage derivative per unit ohmic material variable
        """
        return self.V_ohm.grad_ohm_deg(j, T, ohm_deg)

"""
Porous gas transport with analytical gradients.
"""

import numpy as np

from nest import transports
from nest.constants import R
from nest.grad._utils import as_output
from nest.grad.differentiable import differentiable
from nest.grad.properties import Mixture


def _grad_mixture(gas):
    """
    Gradient-aware version of a gas mixture.

    Parameters
    ----------
    gas : nest.properties.Mixture
        mixture of species

    Returns
    -------
    Mixture
        ``gas`` itself if it already is a :class:`nest.grad.properties.Mixture`
    """
    return gas if isinstance(gas, Mixture) else Mixture(gas.species)


def _location_jacobian(derivative, x):
    """
    Full Jacobian of a species-first output whose locations depend element-wise on ``x``.

    Parameters
    ----------
    derivative : numpy.ndarray
        element-wise derivative, shape ``(n_species,) + loc``
    x : float or numpy.ndarray
        variable; scalar, or of shape ``loc``

    Returns
    -------
    float or numpy.ndarray
        ``derivative`` for scalar ``x``, else shape ``(n_species,) + loc + loc``
    """
    derivative = np.asarray(derivative, dtype=float)
    x_shape = np.shape(x)
    if not x_shape:
        return as_output(derivative)
    # a derivative without location axes is the same at every location
    derivative = derivative.reshape(derivative.shape + (1,) * (1 + len(x_shape) - derivative.ndim))
    derivative = np.broadcast_to(derivative, derivative.shape[:1] + x_shape)
    n, size = derivative.shape[0], int(np.prod(x_shape))
    full = np.zeros((n, size, size))
    full[:, np.arange(size), np.arange(size)] = derivative.reshape(n, size)
    return as_output(full.reshape((n,) + x_shape + x_shape))


class PorousTransport(transports.PorousTransport):
    """
    Gradients shared by the porous transport models (abstract, as the base class).

    Same parameters as :class:`nest.transports.PorousTransport`. ``dP_dl`` of the
    subclasses takes a single location: scalar ``T``, 1-D ``mol_flux`` and partial
    pressures ``P``.
    """

    @differentiable
    def D_knudsen(self, T, specie):
        """
        Knudsen diffusion coefficient [m^2/s], see :meth:`nest.transports.PorousTransport.D_knudsen`.

        Parameters
        ----------
        T : float or numpy.ndarray
            Temperature [K].
        specie : nest.properties.Specie
            Thermodynamic specie model.

        Returns
        -------
        float or numpy.ndarray
            Knudsen diffusion coefficient [m^2/s].
        """
        return as_output(super().D_knudsen(T, specie))

    @D_knudsen.grad("T")
    def _D_knudsen_grad_T(self, T, specie):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.transports.PorousTransport.D_knudsen`

        Returns
        -------
        float or numpy.ndarray
            Diffusivity derivative [m^2/s.K] (D_K / (2 T)), same shape as T.
        """
        T = np.asarray(T, dtype=float)
        return as_output(np.asarray(super().D_knudsen(T, specie)) / (2 * T))


class NoTransportLoss(transports.NoTransportLoss, PorousTransport):
    """
    No gas-transport loss, with analytical gradients.

    Same parameters as :class:`nest.transports.NoTransportLoss`; it has no flux law.
    """

    @differentiable
    def dP_dl(self, mol_flux, T, P, gas, delta):
        """
        Partial pressures at the reaction site [Pa]: unchanged ``P``, see :meth:`nest.transports.NoTransportLoss.dP_dl`.

        Parameters
        ----------
        mol_flux : numpy.ndarray
            Molar flux [mol/(m^2 s)].
        T : float
            Temperature [K].
        P : numpy.ndarray
            Partial pressures [Pa].
        gas : nest.properties.Mixture
            Mixture of species.
        delta : float
            Thickness of the porous layer [m].

        Returns
        -------
        numpy.ndarray
            Partial pressures [Pa].
        """
        return as_output(super().dP_dl(mol_flux, T, P, gas, delta))

    @dP_dl.grad("mol_flux")
    def _dP_dl_grad_mol_flux(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_{J}` :meth:`~nest.grad.transports.NoTransportLoss.dP_dl`

        Returns
        -------
        numpy.ndarray
            Zeros of shape ``P.shape + mol_flux.shape``.
        """
        return as_output(np.zeros(np.shape(P) + np.shape(mol_flux)))

    @dP_dl.grad("T")
    def _dP_dl_grad_T(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.transports.NoTransportLoss.dP_dl`

        Returns
        -------
        numpy.ndarray
            Zeros of shape ``P.shape + T.shape``.
        """
        return as_output(np.zeros(np.shape(P) + np.shape(T)))

    @dP_dl.grad("P")
    def _dP_dl_grad_P(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_P` :meth:`~nest.grad.transports.NoTransportLoss.dP_dl`

        Returns
        -------
        numpy.ndarray
            Identity of shape ``P.shape + P.shape``.
        """
        size = np.size(P)
        return as_output(np.eye(size).reshape(np.shape(P) + np.shape(P)))


class BinaryFick(transports.BinaryFick, PorousTransport):
    """
    Binary Fick diffusion with analytical gradients.

    Same parameters as :class:`nest.transports.BinaryFick`. As in the base model, a
    pure gas (one species) broadcasts its flux and diffusivity over all entries
    of ``P``. ``D_eff`` gradients are full Jacobians (location-wise derivatives
    are spread on the diagonal for array ``T`` or ``P``).
    """

    def _D_eff_terms(self, T, P, gas):
        """
        Effective diffusivity and its T- and P-derivatives (element-wise).

        Parameters
        ----------
        T : float or numpy.ndarray
            Temperature [K].
        P : float or numpy.ndarray
            Pressure [Pa].
        gas : nest.properties.Mixture
            Pure gas or binary mixture.

        Returns
        -------
        tuple of numpy.ndarray
            ``(D, dD_dT, dD_dP)``, each of shape ``(n_species,) + loc``
        """
        gas = _grad_mixture(gas)
        D = np.asarray(transports.BinaryFick.D_eff(self, T, P, gas), dtype=float)
        T = np.asarray(T, dtype=float)
        porosity = self.epsilon / self.tau
        D_K = np.array([np.asarray(self.D_knudsen(T, s)) for s in gas.species])
        D_K = D_K.reshape(D_K.shape + (1,) * (D.ndim - D_K.ndim))  # align with P locations
        dD_K = D_K / (2 * T.reshape(T.shape + (1,) * (D.ndim - 1 - T.ndim)))
        if len(gas.species) == 1:
            # D = porosity * D_K, independent of P
            return D, np.broadcast_to(porosity * dD_K, D.shape), np.zeros(D.shape)
        D_12 = np.asarray(gas.D_ij(0, 1, T, P))
        dD_12_dT = np.asarray(gas.D_ij.grad_T(0, 1, T, P))
        dD_12_dP = np.asarray(gas.D_ij.grad_P(0, 1, T, P))
        dD_dT = D**2 * (dD_K / (porosity * D_K**2) + dD_12_dT / (porosity * D_12**2))
        dD_dP = D**2 * dD_12_dP / (porosity * D_12**2)
        return D, np.broadcast_to(dD_dT, D.shape), np.broadcast_to(dD_dP, D.shape)

    @differentiable
    def D_eff(self, T, P, gas):
        """
        Effective diffusivity of each species [m^2/s], see :meth:`nest.transports.BinaryFick.D_eff`.

        Parameters
        ----------
        T : float or numpy.ndarray
            Temperature [K].
        P : float or numpy.ndarray
            Pressure [Pa].
        gas : nest.properties.Mixture
            Pure gas or binary mixture.

        Returns
        -------
        numpy.ndarray
            Effective diffusivities [m^2/s], species on the first axis.
        """
        return as_output(super().D_eff(T, P, gas))

    @D_eff.grad("T")
    def _D_eff_grad_T(self, T, P, gas):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.transports.BinaryFick.D_eff`

        Returns
        -------
        numpy.ndarray
            Diffusivity derivative [m^2/s.K], full Jacobian.
        """
        _, dD_dT, _ = self._D_eff_terms(T, P, gas)
        return _location_jacobian(dD_dT, T)

    @D_eff.grad("P")
    def _D_eff_grad_P(self, T, P, gas):
        r"""
        :math:`\nabla_P` :meth:`~nest.grad.transports.BinaryFick.D_eff`

        Returns
        -------
        numpy.ndarray
            Diffusivity derivative [m^2/s.Pa], full Jacobian; zeros for a pure gas.
        """
        D, _, dD_dP = self._D_eff_terms(T, P, gas)
        if len(gas.species) == 1:  # D has no pressure (location) axes
            return as_output(np.zeros(D.shape + np.shape(P)))
        return _location_jacobian(dD_dP, P)

    def _dP_dl_terms(self, mol_flux, T, P, gas, delta):
        """
        Flux, diffusivity and diffusivity derivatives broadcast to the entries of ``P``.

        Parameters
        ----------
        mol_flux : numpy.ndarray
            Molar flux [mol/(m^2 s)].
        T : float
            Temperature [K].
        P : numpy.ndarray
            Partial pressures [Pa], 1-D.
        gas : nest.properties.Mixture
            Pure gas or binary mixture.
        delta : float
            Thickness of the porous layer [m].

        Returns
        -------
        tuple
            ``(J, D, dD_dT, dD_dP, broadcast)``; the first four of shape
            ``P.shape``, ``broadcast`` the Jacobian of ``J`` w.r.t. ``mol_flux``
        """
        P = np.asarray(P, dtype=float)
        mol_flux = np.atleast_1d(np.asarray(mol_flux, dtype=float))
        D, dD_dT, dD_dP = self._D_eff_terms(T, sum(P), gas)
        index = np.broadcast_to(np.arange(mol_flux.size), P.shape)
        J = mol_flux[index]
        broadcast = np.eye(mol_flux.size)[index]
        D, dD_dT, dD_dP = (np.broadcast_to(a, P.shape) for a in (D, dD_dT, dD_dP))
        return J, D, dD_dT, dD_dP, broadcast

    @differentiable
    def dP_dl(self, mol_flux, T, P, gas, delta):
        """
        Partial pressures at the reaction site [Pa], see :meth:`nest.transports.BinaryFick.dP_dl`.

        Parameters
        ----------
        mol_flux : numpy.ndarray
            Molar flux [mol/(m^2 s)].
        T : float
            Temperature [K].
        P : numpy.ndarray
            Partial pressures [Pa].
        gas : nest.properties.Mixture
            Pure gas or binary mixture.
        delta : float
            Thickness of the porous layer [m].

        Returns
        -------
        numpy.ndarray
            Partial pressures at the reaction site [Pa].
        """
        return as_output(super().dP_dl(mol_flux, T, P, gas, delta))

    @dP_dl.grad("mol_flux")
    def _dP_dl_grad_mol_flux(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_{J}` :meth:`~nest.grad.transports.BinaryFick.dP_dl`

        Returns
        -------
        numpy.ndarray
            Derivative [Pa m^2 s/mol] of shape ``P.shape + mol_flux.shape``.
        """
        _, D, _, _, broadcast = self._dP_dl_terms(mol_flux, T, P, gas, delta)
        value = (R * T * delta / D)[:, None] * broadcast
        return as_output(value.reshape(np.shape(P) + np.shape(mol_flux)))

    @dP_dl.grad("T")
    def _dP_dl_grad_T(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.transports.BinaryFick.dP_dl`

        Returns
        -------
        numpy.ndarray
            Derivative [Pa/K] of shape ``P.shape``.
        """
        J, D, dD_dT, _, _ = self._dP_dl_terms(mol_flux, T, P, gas, delta)
        return as_output(J * R * delta / D - J * R * T * delta * dD_dT / D**2)

    @dP_dl.grad("P")
    def _dP_dl_grad_P(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_P` :meth:`~nest.grad.transports.BinaryFick.dP_dl`

        Returns
        -------
        numpy.ndarray
            Jacobian [-] of shape ``P.shape + P.shape``.
        """
        J, D, _, dD_dP, _ = self._dP_dl_terms(mol_flux, T, P, gas, delta)
        n = np.size(P)
        column = J * R * T * delta * dD_dP / D**2  # through the total pressure sum(P)
        return as_output(np.eye(n) - np.outer(column, np.ones(n)))


class StefanMaxwell(transports.StefanMaxwell, PorousTransport):
    """
    Stefan-Maxwell transport; values as :class:`nest.transports.StefanMaxwell`.

    Gradients are registered but not implemented yet; they raise
    :class:`NotImplementedError`.
    """

    @differentiable
    def D_eff(self, T, P, gas):
        """
        Effective binary diffusivities [m^2/s], see :meth:`nest.transports.StefanMaxwell.D_eff`.

        Parameters
        ----------
        T : float
            Temperature [K].
        P : float
            Pressure [Pa].
        gas : nest.properties.Mixture
            Mixture of species.

        Returns
        -------
        numpy.ndarray
            Effective diffusivities [m^2/s].
        """
        return as_output(super().D_eff(T, P, gas))

    @D_eff.grad("T")
    def _D_eff_grad_T(self, T, P, gas):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.transports.StefanMaxwell.D_eff`

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("StefanMaxwell.D_eff.grad_T")

    @D_eff.grad("P")
    def _D_eff_grad_P(self, T, P, gas):
        r"""
        :math:`\nabla_P` :meth:`~nest.grad.transports.StefanMaxwell.D_eff`

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("StefanMaxwell.D_eff.grad_P")

    @differentiable
    def dP_dl(self, mol_flux, T, P, gas, delta):
        """
        Partial pressures at the reaction site [Pa], see :meth:`nest.transports.StefanMaxwell.dP_dl`.

        Parameters
        ----------
        mol_flux : numpy.ndarray
            Molar flux [mol/(m^2 s)].
        T : float
            Temperature [K].
        P : numpy.ndarray
            Partial pressures [Pa].
        gas : nest.properties.Mixture
            Mixture of species.
        delta : float
            Thickness of the porous layer [m].

        Returns
        -------
        numpy.ndarray
            Partial pressures at the reaction site [Pa].
        """
        return as_output(super().dP_dl(mol_flux, T, P, gas, delta))

    @dP_dl.grad("mol_flux")
    def _dP_dl_grad_mol_flux(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_{J}` :meth:`~nest.grad.transports.StefanMaxwell.dP_dl`

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("StefanMaxwell.dP_dl.grad_mol_flux")

    @dP_dl.grad("T")
    def _dP_dl_grad_T(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.transports.StefanMaxwell.dP_dl`

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("StefanMaxwell.dP_dl.grad_T")

    @dP_dl.grad("P")
    def _dP_dl_grad_P(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_P` :meth:`~nest.grad.transports.StefanMaxwell.dP_dl`

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("StefanMaxwell.dP_dl.grad_P")


class DustyGas(transports.DustyGas, PorousTransport):
    """
    Dusty-Gas Model with analytical gradients.

    Same parameters as :class:`nest.transports.DustyGas`.
    """

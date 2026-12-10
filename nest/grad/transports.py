"""
Porous gas transport with analytical gradients.
"""

import numpy as np
import scipy.linalg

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
    derivative = derivative.reshape(
        derivative.shape + (1,) * (1 + len(x_shape) - derivative.ndim)
    )
    derivative = np.broadcast_to(derivative, derivative.shape[:1] + x_shape)
    n, size = derivative.shape[0], int(np.prod(x_shape))
    full = np.zeros((n, size, size))
    full[:, np.arange(size), np.arange(size)] = derivative.reshape(n, size)
    return as_output(full.reshape((n,) + x_shape + x_shape))


def _sm_matrix(J, A):
    """
    Matrix of the Stefan-Maxwell pressure equations, ``diag(J) A - diag(A J)``.

    Parameters
    ----------
    J : numpy.ndarray
        molar fluxes, shape ``(n,)``
    A : numpy.ndarray
        inverse diffusivities (zero diagonal), shape ``(n, n)``

    Returns
    -------
    numpy.ndarray
        shape ``(n, n)``
    """
    return J[:, None] * A - np.diag(A @ J)


def _pair_location_jacobian(derivative, x, n_axes):
    """
    Full Jacobian of an output with ``n_axes`` leading axes whose locations depend on ``x``.

    Parameters
    ----------
    derivative : numpy.ndarray
        element-wise derivative, shape ``lead + loc``
    x : float or numpy.ndarray
        variable; scalar, or of shape ``loc``
    n_axes : int
        number of leading (species) axes

    Returns
    -------
    float or numpy.ndarray
        ``derivative`` for scalar ``x``, else shape ``lead + loc + loc``
    """
    derivative = np.asarray(derivative, dtype=float)
    lead = derivative.shape[:n_axes]
    flat = derivative.reshape((int(np.prod(lead)),) + derivative.shape[n_axes:])
    full = np.asarray(_location_jacobian(flat, x))
    return as_output(full.reshape(lead + full.shape[1:]))


def _solve_blocks(A, B):
    """
    Solve ``A X = B`` at every location.

    Parameters
    ----------
    A : numpy.ndarray
        matrices, shape ``(n, n) + loc``
    B : numpy.ndarray
        right-hand sides, shape ``(n, m) + loc``

    Returns
    -------
    numpy.ndarray
        solutions ``X``, shape ``(n, m) + loc``
    """
    A = np.moveaxis(A, (0, 1), (-2, -1))
    B = np.moveaxis(B, (0, 1), (-2, -1))
    return np.moveaxis(np.linalg.solve(A, B), (-2, -1), (0, 1))


def _full_from_blocks(block):
    """
    Full Jacobian of a location-wise species coupling.

    Parameters
    ----------
    block : numpy.ndarray
        ``d out_i / d in_k`` at each location, shape ``(n, n) + loc``

    Returns
    -------
    numpy.ndarray
        Jacobian of shape ``(n,) + loc + (n,) + loc``, zero between locations
    """
    n, loc = block.shape[0], block.shape[2:]
    size = int(np.prod(loc, dtype=int))
    flat = block.reshape(n, n, size)
    full = np.zeros((n, size, n, size))
    full[:, np.arange(size), :, np.arange(size)] = np.moveaxis(flat, -1, 0)
    return full.reshape((n,) + loc + (n,) + loc)


def _diffusion_flux_partials(
    transport, temperature, gas, concentrations, concentration_gradient, viscous
):
    """
    Location-wise partial derivatives of the dusty-gas / Stefan-Maxwell flux.

    Differentiates :func:`nest.transports._diffusion_flux`: with ``A N = d``,
    ``dN = A^{-1} (dd - dA N)``.

    Parameters
    ----------
    transport : PorousTransport
        porous layer (``dp``, ``epsilon``, ``tau``)
    temperature : float or numpy.ndarray
        temperature [K], broadcast over the locations ``concentrations.shape[1:]``
    gas : nest.properties.Mixture
        gas mixture
    concentrations : numpy.ndarray
        species concentrations [mol/m^3], shape ``(n,) + loc``
    concentration_gradient : numpy.ndarray
        concentration gradients [mol/m^4], same shape
    viscous : bool
        include the pressure-driven (Darcy) term, as :class:`DustyGas`

    Returns
    -------
    dict
        ``"concentrations"`` and ``"concentration_gradient"``: ``dN_i/dc_k`` and
        ``dN_i/d(dc_k/dx)``, shape ``(n, n) + loc``; ``"temperature"``: ``dN_i/dT``,
        shape ``(n,) + loc``
    """
    gas = _grad_mixture(gas)
    c = np.asarray(concentrations, dtype=float)
    g = np.asarray(concentration_gradient, dtype=float)
    n, loc = c.shape[0], c.shape[1:]
    T = np.broadcast_to(np.asarray(temperature, dtype=float), loc)
    total = c.sum(axis=0)
    P = R * T * total
    x = c / total
    eye = np.eye(n).reshape((n, n) + (1,) * len(loc))

    porosity_factor = transport.epsilon / transport.tau
    DK = porosity_factor * np.stack(
        [np.broadcast_to(transport.D_knudsen(T, specie), loc) for specie in gas.species]
    )
    dDK_dT = DK / (2 * T)  # D_K grows with sqrt(T)
    inverse_D = np.zeros((n, n) + loc)
    dinverse_D_dT = np.zeros((n, n) + loc)  # at fixed pressure
    dinverse_D_dP = np.zeros((n, n) + loc)
    for i in range(n):
        for j in range(i + 1, n):
            inverse = 1 / (porosity_factor * gas.D_ij(i, j, T, P))
            inverse_D[i, j] = inverse_D[j, i] = inverse
            dinverse_D_dT[i, j] = dinverse_D_dT[j, i] = (
                -(inverse**2) * porosity_factor * gas.D_ij.grad_T(i, j, T, P)
            )
            dinverse_D_dP[i, j] = dinverse_D_dP[j, i] = (
                -(inverse**2) * porosity_factor * gas.D_ij.grad_P(i, j, T, P)
            )

    # A N = d, as in the base model
    A = -x[:, None] * inverse_D
    A[np.arange(n), np.arange(n)] = 1 / DK + np.einsum("ij...,j...->i...", inverse_D, x)
    driving = -g
    dd_dg = -np.broadcast_to(eye, (n, n) + loc).copy()
    dd_dc = np.zeros((n, n) + loc)
    dd_dT = np.zeros((n,) + loc)
    dx_dc = (eye - x[:, None]) / total  # dx_i/dc_k
    if viscous:
        permeability = porosity_factor * transport.dp**2 / 32
        mu = np.asarray(gas.viscosity(T, x), dtype=float)
        dmu_dT = np.asarray(gas.viscosity.grad_T(T, x), dtype=float)
        dmu_dx = np.broadcast_to(
            np.asarray(gas.viscosity.grad_xs(T, x), dtype=float), (n,) + loc
        )
        dmu_dc = np.einsum("l...,lk...->k...", dmu_dx, dx_dc)
        G = g.sum(axis=0)
        term = permeability / mu * c / DK * (R * T * G)
        driving = driving - term
        dd_dg = dd_dg - (permeability / mu * c / DK * (R * T))[:, None]
        dd_dc = dd_dc - permeability * R * T * G / DK[:, None] * (
            eye / mu - c[:, None] * dmu_dc[None] / mu**2
        )
        dd_dT = dd_dT - term * (1 / T - dmu_dT / mu - dDK_dT / DK)
    N = _solve_blocks(A, driving[:, None])[:, 0]

    # dA/dc_k: x and the pressure (through D_ij) depend on c
    dinverse_D_dc = (dinverse_D_dP * R * T)[:, :, None]  # same for every k
    dA_dc = -dx_dc[:, None] * inverse_D[:, :, None] - x[:, None, None] * dinverse_D_dc
    dA_dc[np.arange(n), np.arange(n)] = np.einsum(
        "ijk...,j...->ik...", dinverse_D_dc, x
    ) + np.einsum("ij...,jk...->ik...", inverse_D, dx_dc)
    # dA/dT at fixed c: D_K(T) and D_ij(T, P = R T c_tot)
    dinverse_D_dT_total = dinverse_D_dT + dinverse_D_dP * R * total
    dA_dT = -x[:, None] * dinverse_D_dT_total
    dA_dT[np.arange(n), np.arange(n)] = -dDK_dT / DK**2 + np.einsum(
        "ij...,j...->i...", dinverse_D_dT_total, x
    )

    return {
        "concentrations": _solve_blocks(
            A, dd_dc - np.einsum("ijk...,j...->ik...", dA_dc, N)
        ),
        "concentration_gradient": _solve_blocks(A, dd_dg),
        "temperature": _solve_blocks(
            A, (dd_dT - np.einsum("ij...,j...->i...", dA_dT, N))[:, None]
        )[:, 0],
    }


class FluxGradients(transports.PorousTransport):
    """
    Gradients of the resolved-model ``flux`` of a transport model.

    Mixed in before the base transport class, so :meth:`flux` wraps its flux law.
    :meth:`flux_partials` gives the location-wise derivatives used to assemble
    the cell Jacobian; the registered gradients expand them to full Jacobians.
    Array temperatures must have the location shape ``concentrations.shape[1:]``.
    """

    def flux_partials(self, temperature, gas, concentrations, concentration_gradient):
        """
        Location-wise partial derivatives of :meth:`flux`.

        Parameters
        ----------
        temperature : float or numpy.ndarray
            temperature [K]
        gas : nest.properties.Mixture
            gas mixture
        concentrations : numpy.ndarray
            species concentrations [mol/m^3], shape ``(n,) + loc``
        concentration_gradient : numpy.ndarray
            concentration gradients [mol/m^4], same shape

        Returns
        -------
        dict
            ``"concentrations"``, ``"concentration_gradient"`` of shape
            ``(n, n) + loc`` and ``"temperature"`` of shape ``(n,) + loc``
        """
        raise NotImplementedError(f"{type(self).__name__}.flux_partials")

    @differentiable
    def flux(self, temperature, gas, concentrations, concentration_gradient):
        """
        Species molar fluxes [mol/(m^2 s)], see the ``flux`` of the base transport model.

        Parameters
        ----------
        temperature : float or numpy.ndarray
            temperature [K]
        gas : nest.properties.Mixture
            gas mixture
        concentrations : numpy.ndarray
            species concentrations [mol/m^3], shape ``(n,) + loc``
        concentration_gradient : numpy.ndarray
            concentration gradients [mol/m^4], same shape

        Returns
        -------
        numpy.ndarray
            species molar fluxes, shape ``(n,) + loc``
        """
        return as_output(
            super().flux(temperature, gas, concentrations, concentration_gradient)
        )

    @flux.grad("concentrations")
    def _flux_grad_concentrations(
        self, temperature, gas, concentrations, concentration_gradient
    ):
        r"""
        :math:`\nabla_c` :meth:`~nest.grad.transports.FluxGradients.flux`

        Returns
        -------
        numpy.ndarray
            full Jacobian [1/(m s)], shape ``(n,) + loc + (n,) + loc``
        """
        block = self.flux_partials(
            temperature, gas, concentrations, concentration_gradient
        )
        return as_output(_full_from_blocks(block["concentrations"]))

    @flux.grad("concentration_gradient")
    def _flux_grad_concentration_gradient(
        self, temperature, gas, concentrations, concentration_gradient
    ):
        r"""
        :math:`\nabla_{\partial c / \partial x}` :meth:`~nest.grad.transports.FluxGradients.flux`

        Returns
        -------
        numpy.ndarray
            full Jacobian [m^2/s], shape ``(n,) + loc + (n,) + loc``
        """
        block = self.flux_partials(
            temperature, gas, concentrations, concentration_gradient
        )
        return as_output(_full_from_blocks(block["concentration_gradient"]))

    @flux.grad("temperature")
    def _flux_grad_temperature(
        self, temperature, gas, concentrations, concentration_gradient
    ):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.transports.FluxGradients.flux`

        Returns
        -------
        numpy.ndarray
            ``(n,) + loc`` for a scalar temperature, else the full Jacobian
            ``(n,) + loc + loc``
        """
        dT = self.flux_partials(
            temperature, gas, concentrations, concentration_gradient
        )["temperature"]
        if np.ndim(temperature) == 0:
            return as_output(dT)
        loc = dT.shape[1:]
        if np.shape(temperature) != loc:
            raise NotImplementedError("full Jacobian for a broadcast temperature")
        n, size = dT.shape[0], int(np.prod(loc, dtype=int))
        full = np.zeros((n, size, size))
        full[:, np.arange(size), np.arange(size)] = dT.reshape(n, size)
        return as_output(full.reshape((n,) + loc + loc))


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


class BinaryFick(FluxGradients, transports.BinaryFick, PorousTransport):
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
        D_K = D_K.reshape(
            D_K.shape + (1,) * (D.ndim - D_K.ndim)
        )  # align with P locations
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

    def flux_partials(self, temperature, gas, concentrations, concentration_gradient):
        """
        Location-wise partial derivatives of :meth:`flux`, see :meth:`FluxGradients.flux_partials`.

        Parameters
        ----------
        temperature : float or numpy.ndarray
            temperature [K]
        gas : nest.properties.Mixture
            pure gas or binary mixture
        concentrations : numpy.ndarray
            species concentrations [mol/m^3], shape ``(n,) + loc``
        concentration_gradient : numpy.ndarray
            concentration gradients [mol/m^4], same shape

        Returns
        -------
        dict
            location-wise partial derivatives; ``N_i = -D_i(T, R T c_tot) dc_i/dx``
        """
        c = np.asarray(concentrations, dtype=float)
        g = np.asarray(concentration_gradient, dtype=float)
        n, loc = c.shape[0], c.shape[1:]
        T = np.broadcast_to(np.asarray(temperature, dtype=float), loc)
        total = c.sum(axis=0)
        D, dD_dT, dD_dP = (
            np.broadcast_to(term, c.shape)  # a pure gas broadcasts over the rows
            for term in self._D_eff_terms(T, R * T * total, gas)
        )
        eye = np.eye(n).reshape((n, n) + (1,) * len(loc))
        return {
            "concentrations": np.broadcast_to(
                (-g * dD_dP * R * T)[:, None], (n, n) + loc
            ).copy(),
            "concentration_gradient": -D[:, None] * eye,
            "temperature": -g * (dD_dT + dD_dP * R * total),
        }


class StefanMaxwell(FluxGradients, transports.StefanMaxwell, PorousTransport):
    r"""
    Stefan-Maxwell transport with analytical gradients.

    Same parameters as :class:`nest.transports.StefanMaxwell`. The gradients of
    :meth:`dP_dl` use its exact solution: the total pressure is constant across the
    layer, so the partial pressures follow a linear system (a matrix exponential);
    a pure gas has a closed form.

    .. math:: P(\delta) = \exp\left(\frac{\delta R T}{P_{tot}} \left(\mathrm{diag}(J) A - \mathrm{diag}(A J)\right)\right) P(0)
    """

    def _D_eff_terms(self, T, P, gas):
        """
        Effective diffusivities and their T- and P-derivatives (element-wise).

        Parameters
        ----------
        T : float or numpy.ndarray
            Temperature [K].
        P : float or numpy.ndarray
            Total pressure [Pa].
        gas : nest.properties.Mixture
            Mixture of species.

        Returns
        -------
        tuple of numpy.ndarray
            ``(D, dD_dT, dD_dP)``: shape ``(1,)`` for a pure gas, else ``(n, n) + loc``
        """
        gas = _grad_mixture(gas)
        porosity = self.epsilon / self.tau
        T_array = np.asarray(T, dtype=float)
        D_K = [np.asarray(self.D_knudsen(T, s), dtype=float) for s in gas.species]
        dD_K = [d / (2 * T_array) for d in D_K]  # D_K ~ sqrt(T)
        if len(gas.species) == 1:
            D = np.array([porosity * D_K[0]])
            return D, np.array([porosity * dD_K[0]]), np.zeros_like(D)
        n = len(gas.species)
        loc = np.broadcast_shapes(np.shape(T), np.shape(P))
        D, dD_dT, dD_dP = (np.zeros((n, n) + loc) for _ in range(3))
        for i in range(n):
            for j in range(n):
                D_ij = np.asarray(gas.D_ij(i, j, T, P), dtype=float)
                dD_ij_dT = np.asarray(gas.D_ij.grad_T(i, j, T, P), dtype=float)
                dD_ij_dP = np.asarray(gas.D_ij.grad_P(i, j, T, P), dtype=float)
                # each half: D_ij in series with the Knudsen diffusivity of one species
                for k in (i, j):
                    series = 1 / (1 / D_ij + 1 / D_K[k])
                    D[i, j] += porosity / 2 * series
                    dD_dT[i, j] += (
                        porosity
                        / 2
                        * (
                            (series / D_ij) ** 2 * dD_ij_dT
                            + (series / D_K[k]) ** 2 * dD_K[k]
                        )
                    )
                    dD_dP[i, j] += porosity / 2 * (series / D_ij) ** 2 * dD_ij_dP
        return D, dD_dT, dD_dP

    @differentiable
    def D_eff(self, T, P, gas):
        """
        Effective binary diffusivities [m^2/s], see :meth:`nest.transports.StefanMaxwell.D_eff`.

        Parameters
        ----------
        T : float
            Temperature [K].
        P : float or numpy.ndarray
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

        Returns
        -------
        numpy.ndarray
            Diffusivity derivative [m^2/s.K], full Jacobian.
        """
        D, dD_dT, _ = self._D_eff_terms(T, P, gas)
        pure = len(_grad_mixture(gas).species) == 1
        return _pair_location_jacobian(dD_dT, T, 1 if pure else 2)

    @D_eff.grad("P")
    def _D_eff_grad_P(self, T, P, gas):
        r"""
        :math:`\nabla_P` :meth:`~nest.grad.transports.StefanMaxwell.D_eff`

        Returns
        -------
        numpy.ndarray
            Diffusivity derivative [m^2/s.Pa], full Jacobian; zeros for a pure gas.
        """
        D, _, dD_dP = self._D_eff_terms(T, P, gas)
        if len(_grad_mixture(gas).species) == 1:  # pure gas: no pressure dependence
            return as_output(np.zeros(D.shape + np.shape(P)))
        return _pair_location_jacobian(dD_dP, P, 2)

    def _exponential(self, mol_flux, T, P, gas, delta):
        """
        Linear system of :meth:`dP_dl` for a mixture and its parameter derivatives.

        Parameters
        ----------
        mol_flux : numpy.ndarray
            Molar flux [mol/(m^2 s)], one per species.
        T : float
            Temperature [K].
        P : numpy.ndarray
            Partial pressures at the start [Pa].
        gas : nest.properties.Mixture
            Mixture of species.
        delta : float
            Thickness of the porous layer [m].

        Returns
        -------
        dict
            ``"K"`` (the exponent), ``"P"``, ``"J"``, ``"A"`` (inverse diffusivities off
            the diagonal), ``"scale"`` (delta R T / P_tot), ``"total"``, and the
            derivatives ``"dA_dT"``, ``"dA_dP"`` of A
        """
        P = np.asarray(P, dtype=float)
        J = np.asarray(mol_flux, dtype=float).reshape(P.shape)
        total = float(np.sum(P))
        D, dD_dT, dD_dP = self._D_eff_terms(T, total, gas)
        off = ~np.eye(P.size, dtype=bool)
        A, dA_dT, dA_dP = (np.zeros((P.size, P.size)) for _ in range(3))
        A[off] = 1 / D[off]
        dA_dT[off] = -dD_dT[off] / D[off] ** 2
        dA_dP[off] = -dD_dP[off] / D[off] ** 2
        scale = delta * R * float(T) / total
        return {
            "K": scale * _sm_matrix(J, A),
            "P": P,
            "J": J,
            "A": A,
            "scale": scale,
            "total": total,
            "dA_dT": dA_dT,
            "dA_dP": dA_dP,
        }

    def _pure(self, mol_flux, T, P, gas, delta):
        """
        Closed form of :meth:`dP_dl` for a pure gas and its derivatives.

        Returns
        -------
        dict
            ``"g"`` (rate per entry), ``"w"`` (the integral of 1/P_tot over the
            layer), ``"s"``, ``"s0"`` (total pressure at the end and start), the flux
            broadcast and the derivatives of g w.r.t. the flux entries and T
        """
        P = np.asarray(P, dtype=float)
        mol_flux = np.atleast_1d(np.asarray(mol_flux, dtype=float))
        D, dD_dT, _ = self._D_eff_terms(T, float(np.sum(P)), gas)
        index = np.broadcast_to(np.arange(mol_flux.size), P.shape)
        broadcast = np.eye(mol_flux.size)[index]
        factor = (R * float(T)) ** 2 / D[0]
        g = mol_flux[index] * factor
        s0 = float(np.sum(P))
        s = np.sqrt(s0**2 + 2 * float(np.sum(g)) * delta)
        return {
            "g": g,
            "w": 2 * delta / (s + s0),
            "s": s,
            "s0": s0,
            "dg_dJ": factor * broadcast,
            "dg_dT": g * (2 / float(T) - dD_dT[0] / D[0]),
        }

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

        Returns
        -------
        numpy.ndarray
            Derivative [Pa m^2 s/mol] of shape ``P.shape + mol_flux.shape``.
        """
        if len(_grad_mixture(gas).species) == 1:
            pure = self._pure(mol_flux, T, P, gas, delta)
            dw_dG = -(pure["w"] ** 2) / (2 * pure["s"])
            value = (
                pure["dg_dJ"] * pure["w"]
                + np.outer(pure["g"], pure["dg_dJ"].sum(axis=0)) * dw_dG
            )
            return as_output(value.reshape(np.shape(P) + np.shape(mol_flux)))
        system = self._exponential(mol_flux, T, P, gas, delta)
        n = system["P"].size
        columns = []
        for k in range(n):
            unit = np.eye(n)[k]
            dM = np.outer(unit, system["A"][k]) - np.diag(system["A"][:, k])
            columns.append(
                scipy.linalg.expm_frechet(
                    system["K"], system["scale"] * dM, compute_expm=False
                )
                @ system["P"]
            )
        return as_output(
            np.stack(columns, axis=1).reshape(np.shape(P) + np.shape(mol_flux))
        )

    @dP_dl.grad("T")
    def _dP_dl_grad_T(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_T` :meth:`~nest.grad.transports.StefanMaxwell.dP_dl`

        Returns
        -------
        numpy.ndarray
            Derivative [Pa/K] of shape ``P.shape``.
        """
        if len(_grad_mixture(gas).species) == 1:
            pure = self._pure(mol_flux, T, P, gas, delta)
            dw_dG = -(pure["w"] ** 2) / (2 * pure["s"])
            return as_output(
                pure["dg_dT"] * pure["w"] + pure["g"] * dw_dG * pure["dg_dT"].sum()
            )
        system = self._exponential(mol_flux, T, P, gas, delta)
        dK = system["K"] / float(T) + system["scale"] * _sm_matrix(
            system["J"], system["dA_dT"]
        )
        return as_output(
            scipy.linalg.expm_frechet(system["K"], dK, compute_expm=False) @ system["P"]
        )

    @dP_dl.grad("P")
    def _dP_dl_grad_P(self, mol_flux, T, P, gas, delta):
        r"""
        :math:`\nabla_P` :meth:`~nest.grad.transports.StefanMaxwell.dP_dl`

        Returns
        -------
        numpy.ndarray
            Jacobian [-] of shape ``P.shape + P.shape``.
        """
        n = np.size(P)
        if len(_grad_mixture(gas).species) == 1:
            pure = self._pure(mol_flux, T, P, gas, delta)
            dw_ds0 = -(pure["w"] ** 2) / (2 * delta) * (pure["s0"] / pure["s"] + 1)
            return as_output(np.eye(n) + np.outer(pure["g"] * dw_ds0, np.ones(n)))
        system = self._exponential(mol_flux, T, P, gas, delta)
        # every entry acts through the total pressure in the scale and in D_eff
        dK = -system["K"] / system["total"] + system["scale"] * _sm_matrix(
            system["J"], system["dA_dP"]
        )
        exponential, frechet = scipy.linalg.expm_frechet(system["K"], dK)
        return as_output(exponential + np.outer(frechet @ system["P"], np.ones(n)))

    def flux_partials(self, temperature, gas, concentrations, concentration_gradient):
        """
        Location-wise partial derivatives of :meth:`flux`, see :meth:`FluxGradients.flux_partials`.

        Parameters
        ----------
        temperature : float or numpy.ndarray
            temperature [K]
        gas : nest.properties.Mixture
            gas mixture, any number of species
        concentrations : numpy.ndarray
            species concentrations [mol/m^3], shape ``(n,) + loc``
        concentration_gradient : numpy.ndarray
            concentration gradients [mol/m^4], same shape

        Returns
        -------
        dict
            location-wise partial derivatives
        """
        return _diffusion_flux_partials(
            self, temperature, gas, concentrations, concentration_gradient, False
        )


class DustyGas(FluxGradients, transports.DustyGas, PorousTransport):
    """
    Dusty-Gas Model with analytical gradients.

    Same parameters as :class:`nest.transports.DustyGas`.
    """

    def flux_partials(self, temperature, gas, concentrations, concentration_gradient):
        """
        Location-wise partial derivatives of :meth:`flux`, see :meth:`FluxGradients.flux_partials`.

        Parameters
        ----------
        temperature : float or numpy.ndarray
            temperature [K]
        gas : nest.properties.Mixture
            gas mixture; every species needs a viscosity
        concentrations : numpy.ndarray
            species concentrations [mol/m^3], shape ``(n,) + loc``
        concentration_gradient : numpy.ndarray
            concentration gradients [mol/m^4], same shape

        Returns
        -------
        dict
            location-wise partial derivatives
        """
        return _diffusion_flux_partials(
            self, temperature, gas, concentrations, concentration_gradient, True
        )

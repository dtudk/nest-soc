"""
Resolved cell model with the analytical Jacobian of its state equations.
"""

import numpy as np
import scipy.sparse

from nest import cell
from nest.constants import R
from nest.grad.layers import Layer, _require


class _Assembler:
    """Collects sparse entries ``(row, column, value)``; duplicates are summed."""

    def __init__(self, size: int):
        self.size = size
        self.rows, self.columns, self.values = [], [], []

    def add(self, rows, columns, values):
        """
        Add entries; the three arrays are broadcast together.

        Parameters
        ----------
        rows, columns : numpy.ndarray
            row and column indices
        values : numpy.ndarray
            values; zeros are dropped
        """
        rows, columns, values = np.broadcast_arrays(rows, columns, values)
        keep = values != 0
        self.rows.append(rows[keep])
        self.columns.append(columns[keep])
        self.values.append(values[keep])

    def matrix(self) -> scipy.sparse.csr_matrix:
        """
        Assembled matrix.

        Returns
        -------
        scipy.sparse.csr_matrix
            square matrix of the collected entries
        """
        if not self.values:
            return scipy.sparse.csr_matrix((self.size, self.size))
        return scipy.sparse.csr_matrix(
            (np.concatenate(self.values), (np.concatenate(self.rows), np.concatenate(self.columns))),
            shape=(self.size, self.size),
        )


def _local(rows, columns, values):
    """
    Index arrays of a block that acts within each element along the channel.

    Parameters
    ----------
    rows : numpy.ndarray
        row indices, shape ``A + (n_x,)``
    columns : numpy.ndarray
        column indices, shape ``B + (n_x,)``
    values : numpy.ndarray
        values, shape ``A + B + (n_x,)``

    Returns
    -------
    tuple of numpy.ndarray
        rows, columns and values, broadcastable to ``A + B + (n_x,)``
    """
    a, b = rows.ndim - 1, columns.ndim - 1
    rows = rows.reshape(rows.shape[:-1] + (1,) * b + rows.shape[-1:])
    columns = columns.reshape((1,) * a + columns.shape)
    return rows, columns, values


def _add_channel_mean(assembler, rows, channel, block):
    """
    Add a dependence on the channel gas seen by an electrode.

    The electrode sees the mean of each element's inlet and outlet face
    (:meth:`nest.cell.Cell.channel_electrode_concentrations`); the inlet face of the
    first element is the (constant) inlet gas.

    Parameters
    ----------
    assembler : _Assembler
        target
    rows : numpy.ndarray
        row indices, shape ``A + (n_x,)``
    channel : numpy.ndarray
        indices of the channel concentrations, shape ``(S, n_x)``
    block : numpy.ndarray
        derivative w.r.t. the seen concentrations, shape ``A + (S, n_x)``
    """
    a = rows.ndim - 1
    rows = rows.reshape(rows.shape[:-1] + (1,) + rows.shape[-1:])
    columns = channel.reshape((1,) * a + channel.shape)
    assembler.add(rows, columns, 0.5 * block)
    assembler.add(rows[..., 1:], columns[..., :-1], 0.5 * block[..., 1:])


class Cell(cell.Cell):
    """
    Resolved cell model with the analytical Jacobian of its state equations.

    Same parameters as :class:`nest.cell.Cell`. The electrodes, electrolyte layers and
    support must be :class:`nest.grad.layers.Layer`, with ``nest.grad`` transport
    laws on the porous layers.

    Notes
    -----
    The Jacobian covers the isothermal model without a fuel support for now; the
    support and the energy balance raise :class:`NotImplementedError`.
    """

    def __init__(
        self,
        area,
        electrode_fuel,
        electrolyte,
        electrode_air,
        elements=10,
        reactions=(cell.NoReaction(),),
        delta_channel=0.001,
        fuel_channel=None,
        air_channel=None,
        fuel_support=None,
        energy_balance=False,
    ):
        electrolyte = tuple(electrolyte)
        _require(electrode_fuel, Layer, "electrode_fuel")
        _require(electrode_air, Layer, "electrode_air")
        for layer in electrolyte:
            _require(layer, Layer, "electrolyte layer")
        if fuel_support is not None:
            _require(fuel_support, Layer, "fuel_support")
        super().__init__(
            area, electrode_fuel, electrolyte, electrode_air, elements, reactions,
            delta_channel, fuel_channel, air_channel, fuel_support, energy_balance,
        )

    def _check_jacobian_support(self):
        """
        Raise for the model features the Jacobian does not cover yet.

        Raises
        ------
        NotImplementedError
            with the energy balance or a fuel support
        ValueError
            without channels
        """
        if self.energy_balance:
            raise NotImplementedError("state Jacobian with energy_balance")
        if self.fuel_support is not None and self.grid.n_zs:
            raise NotImplementedError("state Jacobian with a fuel support")
        if self.fuel_channel is None or self.air_channel is None:
            raise ValueError("Transient model requires fuel_channel and air_channel")

    @staticmethod
    def _indices(state: cell.CellState) -> tuple:
        """
        Positions of the state fields in :meth:`nest.cell.CellState.to_vector`.

        Returns
        -------
        tuple
            index arrays shaped like each field (unpack_states order), and the length
        """
        indices, start = [], 0
        for field in state.unpack_states():
            size = int(np.size(field))
            indices.append(start + np.arange(size).reshape(np.shape(field)))
            start += size
        return tuple(indices), start

    def local_current_jacobian(self, state, boundary, degradation=None, terms=None):
        r"""
        Derivatives of :meth:`nest.cell.Cell.local_current` (isothermal).

        .. math:: j_k = \frac{\psi_{a,k}^{(0)} - \psi_{f,k}^{(-1)} - V}{R}

        Parameters
        ----------
        state : CellState
            cell state
        boundary : BoundaryData
            voltage [V] and temperature [K]
        degradation : numpy.ndarray, optional
            degradation material variables
        terms : FrozenTerms, optional
            :meth:`nest.cell.Cell.frozen_terms` at the temperature

        Returns
        -------
        tuple
            ``dj/dy`` as a sparse matrix (n_x, state length) [A/(m^2 V)] and
            ``dj/dV`` (n_x,)
        """
        self._check_jacobian_support()
        T = float(boundary.T)
        if terms is None or terms.T != T:
            terms = self.frozen_terms(T, degradation)
        n_x = self.elements
        conductance = 1 / np.broadcast_to(terms.resistance, (n_x,))
        (psi_f, psi_a, *_), size = self._indices(state)
        rows = np.concatenate((np.arange(n_x), np.arange(n_x)))
        columns = np.concatenate((psi_f[-1], psi_a[0]))
        values = np.concatenate((-conductance, conductance))
        return scipy.sparse.csr_matrix((values, (rows, columns)), shape=(n_x, size)), -conductance

    def channel_gas_balance_jacobian(
        self, geometry, concentrations, electrode_flux, inlet_flows, pressure, T
    ):
        r"""
        Partial derivatives of :meth:`nest.cell.Cell.channel_gas_balance` (isothermal).

        .. math:: \frac{dc}{dt} = -\frac{d(u c)}{dx} - \frac{w_{active}}{A_{channel}} N

        Parameters
        ----------
        geometry : ChannelGeometry
            channel length, width and height [m]
        concentrations : numpy.ndarray
            channel concentrations [mol/m^3], shape (S, n_x)
        electrode_flux : numpy.ndarray
            species flux out of the channel [mol/(m^2 s)], shape (S, n_x)
        inlet_flows : numpy.ndarray
            inlet species molar flows [mol/s]
        pressure : float
            channel pressure [Pa]
        T : float
            temperature [K]

        Returns
        -------
        dict
            ``"concentrations"`` and ``"electrode_flux"``: derivatives of dc/dt, shape
            (S, n_x, S, n_x), [1/s] and [1/m]; the flux part is lower triangular
            along the channel (upstream exchange changes the velocity)
        """
        c = np.asarray(concentrations, dtype=float)
        n_species, n_x = c.shape
        spacing = geometry.length / n_x
        width_active = self.area / geometry.length
        channel_area = geometry.width * geometry.height
        total = pressure / (R * float(T))
        inlet_flow = np.sum(inlet_flows)
        flow = np.concatenate(
            ([inlet_flow], inlet_flow - np.cumsum(width_active * spacing * np.sum(electrode_flux, axis=0)))
        )
        velocity = flow / (total * channel_area)

        x = np.arange(n_x)
        d_c = np.zeros((n_species, n_x, n_species, n_x))
        for s in range(n_species):
            d_c[s, x, s, x] = -velocity[1:] / spacing
            d_c[s, x[1:], s, x[:-1]] = velocity[1:-1] / spacing

        # molar_flux[s, k] = velocity[k] c[s, k-1] (k >= 1); velocity[k] falls with the
        # flux of every element upstream of face k
        rate = width_active * spacing / (total * channel_area)
        faces = np.arange(n_x + 1)
        upstream = (x[None, :] < faces[:, None]).astype(float)  # (n_x + 1, n_x): y < k
        c_before = np.concatenate((np.zeros((n_species, 1)), c), axis=1)  # c[s, k-1], 0 at k = 0
        d_molar_flux = -rate * c_before[:, :, None] * upstream[None]  # (S, n_x + 1, n_x)
        d_rate = -(d_molar_flux[:, 1:] - d_molar_flux[:, :-1]) / spacing  # (S, n_x, n_x)
        d_flux = np.broadcast_to(d_rate[:, :, None, :], (n_species, n_x, n_species, n_x)).copy()
        for s in range(n_species):
            d_flux[s, x, s, x] -= width_active / channel_area
        return {"concentrations": d_c, "electrode_flux": d_flux}

    def state_derivative_jacobian(self, state, boundary, degradation=None, terms=None):
        r"""
        Jacobian of :meth:`nest.cell.Cell._voltage_state_derivative`.

        .. math:: \frac{\partial f}{\partial y}, \quad \frac{\partial f}{\partial V}, \quad \frac{dy}{dt} = f(y, V)

        Parameters
        ----------
        state : CellState
            cell state
        boundary : BoundaryData
            voltage [V], temperature [K], channel pressures [Pa] and inlet flows [mol/s]
        degradation : numpy.ndarray, optional
            degradation material variables (layout of Cell.degradation_by_layer)
        terms : FrozenTerms, optional
            :meth:`nest.cell.Cell.frozen_terms` at the temperature and degradation

        Returns
        -------
        tuple
            ``df/dy`` as a sparse matrix (state length squared), in the
            :meth:`nest.cell.CellState.to_vector` layout, and ``df/dV`` (state length,)
        """
        self._check_jacobian_support()
        T = float(boundary.T)
        if terms is None or terms.T != T:
            terms = self.frozen_terms(T, degradation)
        fuel, air = self.electrode_fuel, self.electrode_air
        gas_f, gas_a = fuel.kinetic.gas, air.kinetic.gas
        psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, _ = state.unpack_states()
        (i_pf, i_pa, i_cpf, i_cpa, i_ccf, i_cca, _), size = self._indices(state)
        n_x = self.elements

        conductance = 1 / np.broadcast_to(terms.resistance, (n_x,))
        current = (-boundary.V - psi_f[-1] + psi_a[0]) * conductance
        seen_f = self.channel_electrode_concentrations(c_cf, boundary.n_fuel, boundary.fuel_pressure, T)
        seen_a = self.channel_electrode_concentrations(c_ca, boundary.n_air, boundary.air_pressure, T)

        charge_f = fuel.charge_balance_jacobian(
            psi_f, c_pf, T, 1, end_current=current, pol_factor=terms.pol_factor_fuel
        )
        charge_a = air.charge_balance_jacobian(
            psi_a, c_pa, T, -1, start_current=current, pol_factor=terms.pol_factor_air
        )
        gas_jac_f = fuel.gas_balance_jacobian(c_pf, T, gas_f, channel_concentrations=seen_f)
        gas_jac_a = air.gas_balance_jacobian(
            c_pa, T, gas_a, channel_concentrations=seen_a, channel_at_start=False
        )

        # Electrode fluxes into the channels, as in _voltage_state_derivative
        _, source_f = fuel.charge_balance(
            psi_f, c_pf, T, 1, end_current=current, pol_factor=terms.pol_factor_fuel
        )
        _, source_a = air.charge_balance(
            psi_a, c_pa, T, -1, start_current=current, pol_factor=terms.pol_factor_air
        )
        _, flux_f = fuel.gas_balance(c_pf, T, gas_f, source_f, channel_concentrations=seen_f)
        _, flux_a = air.gas_balance(
            c_pa, T, gas_a, -source_a, channel_concentrations=seen_a, channel_at_start=False
        )
        channel_f = self.channel_gas_balance_jacobian(
            self.fuel_channel, c_cf, flux_f[:, 0], boundary.n_fuel, boundary.fuel_pressure, T
        )
        channel_a = self.channel_gas_balance_jacobian(
            self.air_channel, c_ca, -flux_a[:, -1], boundary.n_air, boundary.air_pressure, T
        )

        jacobian = _Assembler(size)
        d_voltage = np.zeros(size)

        # Charge balances; the electrolyte current couples the two electrodes and V
        for i_psi, i_c, charge, current_key in (
            (i_pf, i_cpf, charge_f, "end_current"),
            (i_pa, i_cpa, charge_a, "start_current"),
        ):
            jacobian.add(*_local(i_psi, i_psi, charge["potential"]))
            jacobian.add(*_local(i_psi, i_c, charge["concentrations"]))
            d_current = charge[current_key]  # (P, n_x)
            jacobian.add(*_local(i_psi, i_pf[-1], -d_current * conductance))
            jacobian.add(*_local(i_psi, i_pa[0], d_current * conductance))
            d_voltage[i_psi] -= d_current * conductance

        # Electrode gas: fluxes, Faradaic source (reversed on the air side), channel gas
        for i_c, i_psi, i_channel, charge, gas_jac, sign in (
            (i_cpf, i_pf, i_ccf, charge_f, gas_jac_f, 1.0),
            (i_cpa, i_pa, i_cca, charge_a, gas_jac_a, -1.0),
        ):
            jacobian.add(*_local(i_c, i_c, gas_jac["concentrations"]))
            source = sign * gas_jac["source"]
            jacobian.add(*_local(i_c, i_psi, source * charge["source_potential"]))
            # the source of a gas node depends on the gas of that node only
            jacobian.add(
                i_c[:, :, None, :], np.moveaxis(i_c, 0, 1)[None], source * charge["source_concentrations"]
            )
            _add_channel_mean(jacobian, i_c, i_channel, gas_jac["channel"])

        # Channels: upwind convection, and the exchange with the electrode next to them
        for i_channel, i_c, channel, gas_jac, face, sign in (
            (i_ccf, i_cpf, channel_f, gas_jac_f, 0, 1.0),
            (i_cca, i_cpa, channel_a, gas_jac_a, -1, -1.0),
        ):
            rows = i_channel[:, :, None, None]
            jacobian.add(rows, i_channel[None, None], channel["concentrations"])
            d_exchange = sign * channel["electrode_flux"]  # d(dc/dt) / d(face flux), (S, n_x, S, n_x)
            d_face_c = gas_jac["flux_concentrations"][:, face]  # (S, S, Z, n_x)
            jacobian.add(
                rows[..., None],
                i_c[None, None],
                np.einsum("sxty,tuzy->sxuzy", d_exchange, d_face_c),
            )
            d_face_channel = gas_jac["flux_channel"][:, face]  # (S, S, n_x)
            self._add_channel_exchange(
                jacobian, i_channel, np.einsum("sxty,tuy->sxuy", d_exchange, d_face_channel)
            )

        return jacobian.matrix(), d_voltage

    @staticmethod
    def _add_channel_exchange(assembler, i_channel, block):
        """
        Add the channel's dependence on its own gas through the electrode flux.

        Parameters
        ----------
        assembler : _Assembler
            target
        i_channel : numpy.ndarray
            indices of the channel concentrations, shape (S, n_x)
        block : numpy.ndarray
            d(dc/dt)[s, x] / d(seen gas)[u, y], shape (S, n_x, S, n_y)
        """
        rows = i_channel[:, :, None, None]
        columns = i_channel[None, None]
        assembler.add(rows, columns, 0.5 * block)
        assembler.add(rows, columns[..., :-1], 0.5 * block[..., 1:])

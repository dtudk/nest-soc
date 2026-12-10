"""
Resolved cell model with the analytical Jacobian of its state equations.
"""

import numpy as np
import scipy.sparse

from nest import cell, layers
from nest.boundary import BoundaryData
from nest.constants import F, R
from nest.grad.layers import Layer, _require, interface_flux_jacobian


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
            (
                np.concatenate(self.values),
                (np.concatenate(self.rows), np.concatenate(self.columns)),
            ),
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


def _scatter(out, rows, values):
    """
    Add values at rows of a dense vector, or at (rows, element) of a dense matrix.

    Parameters
    ----------
    out : numpy.ndarray
        target, shape (size,) or (size, n_x); for the matrix the column is the
        element (last axis of rows)
    rows : numpy.ndarray
        row indices, last axis along the channel
    values : numpy.ndarray
        values, broadcastable to rows
    """
    rows, values = np.broadcast_arrays(rows, values)
    if out.ndim == 1:
        np.add.at(out, rows, values)
    else:
        columns = np.broadcast_to(np.arange(rows.shape[-1]), rows.shape)
        np.add.at(out, (rows, columns), values)


class Cell(cell.Cell):
    """
    Resolved cell model with the analytical Jacobian of its state equations.

    Same parameters as :class:`nest.cell.Cell`. The electrodes, electrolyte layers and
    support must be :class:`nest.grad.layers.Layer`, with ``nest.grad`` transport
    laws on the porous layers.

    Notes
    -----
    The Jacobians cover the isothermal model and the energy balance.
    """

    # nest.grad layers (checked in __init__), for the type checker
    electrode_fuel: Layer
    electrode_air: Layer
    electrolyte: tuple[Layer, ...]
    fuel_support: Layer | None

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
            area,
            electrode_fuel,
            electrolyte,
            electrode_air,
            elements,
            reactions,
            delta_channel,
            fuel_channel,
            air_channel,
            fuel_support,
            energy_balance,
        )

    @property
    def has_support(self) -> bool:
        """
        Whether a fuel support with gas nodes takes part in the model.

        Returns
        -------
        bool
            True with a fuel support of at least one element
        """
        return self.fuel_support is not None and self.grid.n_zs > 0

    def _check_jacobian_support(self):
        """
        Raise for a cell the Jacobians cannot describe.

        Raises
        ------
        ValueError
            without channels
        """
        if self.fuel_channel is None or self.air_channel is None:
            raise ValueError("Transient model requires fuel_channel and air_channel")

    @staticmethod
    def _indices(state: cell.CellState) -> tuple:
        """
        Positions of the state fields in :meth:`nest.cell.CellState.to_vector`.

        Returns
        -------
        tuple
            dict of index arrays shaped like each field (keys pf, pa, cpf, cpa, ccf,
            cca, cps: unpack_states order), and the state length
        """
        indices, start = {}, 0
        for key, field in zip(
            ("pf", "pa", "cpf", "cpa", "ccf", "cca", "cps"), state.unpack_states()
        ):
            size = int(np.size(field))
            indices[key] = start + np.arange(size).reshape(np.shape(field))
            start += size
        return indices, start

    @staticmethod
    def _inlet_concentrations(inlet_flows, pressure, T):
        """
        Inlet channel concentrations and their derivatives.

        .. math:: c_{in} = \\frac{\\dot{n}}{\\sum \\dot{n}} \\frac{P}{R T}

        Returns
        -------
        dict
            ``"value"`` (S,) [mol/m^3]; ``"flows"`` (S, S) [mol/(m^3 mol/s)];
            ``"pressure"`` (S,) [mol/(m^3 Pa)]; ``"temperature"`` (S,) [mol/(m^3 K)]
        """
        flows = np.asarray(inlet_flows, dtype=float)
        total_flow = flows.sum()
        total = pressure / (R * T)
        value = flows / total_flow * total
        d_flows = (
            (np.eye(flows.size) - (flows / total_flow)[:, None]) / total_flow * total
        )
        return {
            "value": value,
            "flows": d_flows,
            "pressure": value / pressure,
            "temperature": -value / T,
        }

    def _linearize(self, state, boundary, degradation=None, terms=None) -> dict:
        """
        Layer and channel partial derivatives at a state, as in _voltage_state_derivative.

        Returns
        -------
        dict
            the blocks used by the Jacobian methods
        """
        self._check_jacobian_support()
        T_inlet = float(boundary.T)
        if terms is None or terms.T != T_inlet:
            terms = self.frozen_terms(T_inlet, degradation)
        fuel, air, support = self.electrode_fuel, self.electrode_air, self.fuel_support
        gas_f, gas_a = fuel.kinetic.gas, air.kinetic.gas
        psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps = state.unpack_states()
        indices, size = self._indices(state)
        n_x = self.elements

        # Element temperatures T and channel-face temperatures T_faces, as in
        # _voltage_state_derivative: the inlet temperature, or the energy-balance profile
        if self.energy_balance:
            T_faces = self.temperature_profile(state, boundary, degradation)
            T = T_faces[:-1]
            resistance = np.asarray(self.resistance(T, degradation), dtype=float)
        else:
            T = T_faces = T_inlet
            resistance = np.asarray(terms.resistance, dtype=float)
        resistance = np.broadcast_to(resistance, (n_x,))
        conductance = 1 / resistance
        current = (-boundary.V - psi_f[-1] + psi_a[0]) * conductance
        seen_f = self.channel_electrode_concentrations(
            c_cf, boundary.n_fuel, boundary.fuel_pressure, T_inlet
        )
        seen_a = self.channel_electrode_concentrations(
            c_ca, boundary.n_air, boundary.air_pressure, T_inlet
        )

        charge_f = fuel.charge_balance_jacobian(
            psi_f, c_pf, T, 1, end_current=current, pol_factor=terms.pol_factor_fuel
        )
        charge_a = air.charge_balance_jacobian(
            psi_a, c_pa, T, -1, start_current=current, pol_factor=terms.pol_factor_air
        )
        _, source_f = fuel.charge_balance(
            psi_f, c_pf, T, 1, end_current=current, pol_factor=terms.pol_factor_fuel
        )
        _, source_a = air.charge_balance(
            psi_a, c_pa, T, -1, start_current=current, pol_factor=terms.pol_factor_air
        )

        lin = {
            "T": T,
            "T_faces": T_faces,
            "T_inlet": T_inlet,
            "terms": terms,
            "indices": indices,
            "size": size,
            "boundary": boundary,
            "degradation": degradation,
            "resistance": resistance,
            "conductance": conductance,
            "current": current,
            "charge_f": charge_f,
            "charge_a": charge_a,
        }
        if support is not None and self.has_support:
            lin["gas_s"] = support.gas_balance_jacobian(
                c_ps, T, gas_f, channel_concentrations=seen_f
            )
            lin["gas_f"] = fuel.gas_balance_jacobian(c_pf, T, gas_f)
            lin["interface"] = interface_flux_jacobian(
                support, fuel, c_ps, c_pf, T, gas_f
            )
            interface = layers.interface_flux(support, fuel, c_ps, c_pf, T, gas_f)
            _, flux_s = support.gas_balance(
                c_ps, T, gas_f, channel_concentrations=seen_f, end_flux=interface
            )
            fuel_channel_flux = flux_s[:, 0]
            lin["facing_f"] = (indices["cps"], lin["gas_s"])
        else:
            lin["gas_f"] = fuel.gas_balance_jacobian(
                c_pf, T, gas_f, channel_concentrations=seen_f
            )
            _, flux_f = fuel.gas_balance(
                c_pf, T, gas_f, source_f, channel_concentrations=seen_f
            )
            fuel_channel_flux = flux_f[:, 0]
            lin["facing_f"] = (indices["cpf"], lin["gas_f"])
        lin["gas_a"] = air.gas_balance_jacobian(
            c_pa, T, gas_a, channel_concentrations=seen_a, channel_at_start=False
        )
        _, flux_a = air.gas_balance(
            c_pa,
            T,
            gas_a,
            -source_a,
            channel_concentrations=seen_a,
            channel_at_start=False,
        )
        lin["facing_a"] = (indices["cpa"], lin["gas_a"])
        lin["channel_f"] = self.channel_gas_balance_jacobian(
            self.fuel_channel,
            c_cf,
            fuel_channel_flux,
            boundary.n_fuel,
            boundary.fuel_pressure,
            T_faces,
        )
        lin["channel_a"] = self.channel_gas_balance_jacobian(
            self.air_channel,
            c_ca,
            -flux_a[:, -1],
            boundary.n_air,
            boundary.air_pressure,
            T_faces,
        )
        lin["inlet_f"] = self._inlet_concentrations(
            boundary.n_fuel, boundary.fuel_pressure, T_inlet
        )
        lin["inlet_a"] = self._inlet_concentrations(
            boundary.n_air, boundary.air_pressure, T_inlet
        )
        lin["temperature_profile"] = self.temperature_profile_jacobian(
            state, boundary, degradation
        )
        return lin

    @staticmethod
    def _channel_sides(lin):
        """
        Per channel: indices, channel blocks, facing layer and its face, and the sign of
        the exchange flux.

        Returns
        -------
        tuple
            ``(i_channel, channel, (i_layer, gas_layer), face, sign, inlet)`` for the
            fuel and the air channel
        """
        i = lin["indices"]
        return (
            (i["ccf"], lin["channel_f"], lin["facing_f"], 0, 1.0, lin["inlet_f"]),
            (i["cca"], lin["channel_a"], lin["facing_a"], -1, -1.0, lin["inlet_a"]),
        )

    def local_current_jacobian(self, state, boundary, degradation=None, terms=None):
        r"""
        Derivatives of :meth:`nest.cell.Cell.local_current`.

        .. math:: j_k = \frac{\psi_{a,k}^{(0)} - \psi_{f,k}^{(-1)} - V}{R(T_k)}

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
        n_x = self.elements
        indices, size = self._indices(state)
        if self.energy_balance:
            T_elements = self.temperature_profile(state, boundary, degradation)[:-1]
            resistance = np.broadcast_to(
                np.asarray(self.resistance(T_elements, degradation)), (n_x,)
            )
        else:
            if terms is None or terms.T != T:
                terms = self.frozen_terms(T, degradation)
            resistance = np.broadcast_to(terms.resistance, (n_x,))
        conductance = 1 / resistance
        rows = np.concatenate((np.arange(n_x), np.arange(n_x)))
        columns = np.concatenate((indices["pf"][-1], indices["pa"][0]))
        values = np.concatenate((-conductance, conductance))
        d_state = scipy.sparse.csr_matrix((values, (rows, columns)), shape=(n_x, size))
        d_voltage = -conductance
        if self.energy_balance:
            # Each element's resistance at its temperature, which the upstream currents set
            profile = self.temperature_profile_jacobian(state, boundary, degradation)
            dR_dT, _ = self._resistance_partials(T_elements, degradation)
            current = (
                -boundary.V
                - state.fuel_electrode_potentials[-1]
                + state.air_electrode_potentials[0]
            ) / resistance
            j_T = -current / resistance * dR_dT  # (n_x,)
            d_state = d_state + scipy.sparse.csr_matrix(
                j_T[:, None] * profile["state"][:n_x]
            )
            d_voltage = d_voltage + j_T * profile["V"][:n_x]
        return d_state, d_voltage

    def channel_gas_balance_jacobian(
        self, geometry, concentrations, electrode_flux, inlet_flows, pressure, T
    ):
        r"""
        Partial derivatives of :meth:`nest.cell.Cell.channel_gas_balance`.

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
        T : float or numpy.ndarray
            temperature [K], or of each face (n_x + 1,): the inlet, then each outlet

        Returns
        -------
        dict
            derivatives of dc/dt: ``"concentrations"`` and ``"electrode_flux"`` (S, n_x,
            S, n_x) [1/s, 1/m], the flux part lower triangular along the channel
            (upstream exchange changes the velocity); ``"inlet_flows"`` (S, n_x, S);
            ``"pressure"`` (S, n_x); ``"temperature_faces"`` (S, n_x, n_x + 1) w.r.t.
            each face temperature
        """
        c = np.asarray(concentrations, dtype=float)
        n_species, n_x = c.shape
        spacing = geometry.length / n_x
        width_active = self.area / geometry.length
        channel_area = geometry.width * geometry.height
        T_faces = np.broadcast_to(np.asarray(T, dtype=float), (n_x + 1,))
        total = pressure / (R * T_faces)  # at each face
        inlet_flow = np.sum(inlet_flows)
        flow = np.concatenate(
            (
                [inlet_flow],
                inlet_flow
                - np.cumsum(width_active * spacing * np.sum(electrode_flux, axis=0)),
            )
        )
        velocity = flow / (total * channel_area)

        x = np.arange(n_x)
        d_c = np.zeros((n_species, n_x, n_species, n_x))
        for s in range(n_species):
            d_c[s, x, s, x] = -velocity[1:] / spacing
            d_c[s, x[1:], s, x[:-1]] = velocity[1:-1] / spacing

        # molar_flux[s, k] = velocity[k] c[s, k-1] (k >= 1); velocity[k] falls with the
        # flux of every element upstream of face k
        rate = width_active * spacing / (total * channel_area)  # at each face
        faces = np.arange(n_x + 1)
        upstream = (x[None, :] < faces[:, None]).astype(float)  # (n_x + 1, n_x): y < k
        c_before = np.concatenate(
            (np.zeros((n_species, 1)), c), axis=1
        )  # c[s, k-1], 0 at k = 0
        d_molar_flux = (
            -(rate[:, None] * upstream)[None] * c_before[:, :, None]
        )  # (S, n_x + 1, n_x)
        d_rate = (
            -(d_molar_flux[:, 1:] - d_molar_flux[:, :-1]) / spacing
        )  # (S, n_x, n_x)
        d_flux = np.broadcast_to(
            d_rate[:, :, None, :], (n_species, n_x, n_species, n_x)
        ).copy()
        for s in range(n_species):
            d_flux[s, x, s, x] -= width_active / channel_area

        # The inlet face carries inlet_flows / A whatever P and T; the other faces move
        # with velocity ~ (sum of flows) T / P
        molar_flux = velocity[1:] * c  # faces 1..n_x
        upstream_flux = np.concatenate(
            (np.zeros((n_species, 1)), molar_flux[:, :-1]), axis=1
        )
        d_scale = (
            -(molar_flux - upstream_flux) / spacing
        )  # d(dc/dt) per unit relative velocity
        # d(inlet_flows): the velocity of face k grows with 1 / total_k
        per_flow = c / (total[1:] * channel_area)  # dF_k/dn, faces 1..n_x
        upstream_per_flow = np.concatenate(
            (np.zeros((n_species, 1)), per_flow[:, :-1]), axis=1
        )
        d_inlet = np.zeros((n_species, n_x, n_species))
        d_inlet += (-(per_flow - upstream_per_flow) / spacing)[:, :, None]
        d_inlet[:, 0, :] += np.eye(n_species) / (channel_area * spacing)
        # Face k >= 1 carries velocity_k c ~ T_k: dF_k/dT_k = F_k / T_k
        d_T = np.zeros((n_species, n_x, n_x + 1))
        d_T[:, x, x + 1] = -molar_flux / T_faces[1:] / spacing
        d_T[:, x[1:], x[1:]] += molar_flux[:, :-1] / T_faces[1:-1] / spacing
        return {
            "concentrations": d_c,
            "electrode_flux": d_flux,
            "inlet_flows": d_inlet,
            "pressure": -d_scale / pressure,
            "temperature_faces": d_T,
        }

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
        lin = self._linearize(state, boundary, degradation, terms)
        i = lin["indices"]
        conductance = lin["conductance"]
        jacobian = _Assembler(lin["size"])
        d_voltage = np.zeros(lin["size"])

        # Charge balances; the electrolyte current couples the two electrodes and V
        for i_psi, i_c, charge, current_key in (
            (i["pf"], i["cpf"], lin["charge_f"], "end_current"),
            (i["pa"], i["cpa"], lin["charge_a"], "start_current"),
        ):
            jacobian.add(*_local(i_psi, i_psi, charge["potential"]))
            jacobian.add(*_local(i_psi, i_c, charge["concentrations"]))
            d_current = charge[current_key]  # (P, n_x)
            jacobian.add(*_local(i_psi, i["pf"][-1], -d_current * conductance))
            jacobian.add(*_local(i_psi, i["pa"][0], d_current * conductance))
            d_voltage[i_psi] -= d_current * conductance

        # Electrode gas: fluxes and Faradaic source (reversed on the air side)
        for i_c, i_psi, charge, gas_jac, sign in (
            (i["cpf"], i["pf"], lin["charge_f"], lin["gas_f"], 1.0),
            (i["cpa"], i["pa"], lin["charge_a"], lin["gas_a"], -1.0),
        ):
            jacobian.add(*_local(i_c, i_c, gas_jac["concentrations"]))
            source = sign * gas_jac["source"]
            jacobian.add(*_local(i_c, i_psi, source * charge["source_potential"]))
            # the source of a gas node depends on the gas of that node only
            jacobian.add(
                i_c[:, :, None, :],
                np.moveaxis(i_c, 0, 1)[None],
                source * charge["source_concentrations"],
            )

        # Support gas, and the flux across the support/electrode interface
        if self.has_support:
            gas_s, interface = lin["gas_s"], lin["interface"]
            jacobian.add(*_local(i["cps"], i["cps"], gas_s["concentrations"]))
            for rows, scale in (
                (i["cpf"][:, 0], lin["gas_f"]["boundary_flux"]),
                (i["cps"][:, -1], -gas_s["boundary_flux"]),
            ):
                jacobian.add(*_local(rows, i["cps"][:, -1], scale * interface["first"]))
                jacobian.add(*_local(rows, i["cpf"][:, 0], scale * interface["second"]))

        # Channels: the gas the facing layer sees, upwind convection, and the exchange
        for i_channel, channel, (
            i_layer,
            gas_layer,
        ), face, sign, _ in self._channel_sides(lin):
            _add_channel_mean(jacobian, i_layer, i_channel, gas_layer["channel"])
            rows = i_channel[:, :, None, None]
            jacobian.add(rows, i_channel[None, None], channel["concentrations"])
            d_exchange = (
                sign * channel["electrode_flux"]
            )  # d(dc/dt) / d(face flux), (S, n_x, S, n_x)
            jacobian.add(
                rows[..., None],
                i_layer[None, None],
                np.einsum(
                    "sxty,tuzy->sxuzy",
                    d_exchange,
                    gas_layer["flux_concentrations"][:, face],
                ),
            )
            self._add_channel_exchange(
                jacobian,
                i_channel,
                np.einsum(
                    "sxty,tuy->sxuy", d_exchange, gas_layer["flux_channel"][:, face]
                ),
            )

        if self.energy_balance:
            # Element temperatures follow the currents of every upstream element
            profile, (F_T, _) = self._temperature_chain(
                lin, self._parameter_columns(lin)
            )
            used = np.nonzero(np.any(profile["state"] != 0, axis=0))[0]
            block = F_T @ profile["state"][:, used]  # (size, used)
            jacobian.add(np.arange(lin["size"])[:, None], used[None, :], block)
            d_voltage = d_voltage + F_T @ profile["V"]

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

    def _parameter_columns(self, lin) -> dict:
        """
        Derivatives of the state equations w.r.t. the intermediate parameters.

        Returns
        -------
        dict
            ``"resistance"``, ``"pol_factor_fuel"``, ``"pol_factor_air"`` (size, n_x):
            per element; ``"temperature_faces"`` (size, n_x + 1): w.r.t. the temperature
            of each channel face (element k is at face k), the resistance included, at
            fixed inlet concentrations; ``"inlet_fuel"``, ``"inlet_air"`` (size, S): w.r.t. the
            inlet concentrations seen by the facing layer; ``"flows_fuel"``,
            ``"flows_air"`` (size, S) and ``"pressure_fuel"``, ``"pressure_air"``
            (size,): through the channel convection only
        """
        i, size, n_x = lin["indices"], lin["size"], self.elements
        charge_f, charge_a = lin["charge_f"], lin["charge_a"]
        gas_f, gas_a = lin["gas_f"], lin["gas_a"]
        columns = {}

        # Electrolyte resistance of each element: the current falls as -j / R
        d_current = -lin["current"] / lin["resistance"]
        resistance = np.zeros((size, n_x))
        _scatter(resistance, i["pf"], charge_f["end_current"] * d_current)
        _scatter(resistance, i["pa"], charge_a["start_current"] * d_current)
        columns["resistance"] = resistance

        # Exchange-current factors of each element
        for key, i_psi, i_c, charge, gas_jac, sign in (
            ("pol_factor_fuel", i["pf"], i["cpf"], charge_f, gas_f, 1.0),
            ("pol_factor_air", i["pa"], i["cpa"], charge_a, gas_a, -1.0),
        ):
            column = np.zeros((size, n_x))
            _scatter(column, i_psi, charge["pol_factor"])
            _scatter(
                column, i_c, sign * gas_jac["source"] * charge["source_pol_factor"]
            )
            columns[key] = column

        # Temperature of each element (layers act element by element), and its resistance
        temperature = np.zeros((size, n_x))
        _scatter(temperature, i["pf"], charge_f["temperature"])
        _scatter(temperature, i["pa"], charge_a["temperature"])
        _scatter(
            temperature,
            i["cpf"],
            gas_f["temperature"] + gas_f["source"] * charge_f["source_temperature"],
        )
        _scatter(
            temperature,
            i["cpa"],
            gas_a["temperature"] - gas_a["source"] * charge_a["source_temperature"],
        )
        if self.has_support:
            gas_s, interface = lin["gas_s"], lin["interface"]
            _scatter(temperature, i["cps"], gas_s["temperature"])
            _scatter(
                temperature,
                i["cpf"][:, 0],
                gas_f["boundary_flux"] * interface["temperature"],
            )
            _scatter(
                temperature,
                i["cps"][:, -1],
                -gas_s["boundary_flux"] * interface["temperature"],
            )
        dR_dT, _ = self._resistance_partials(lin["T"], lin["degradation"])
        temperature += resistance * dR_dT
        # Faces: element k is at face k; the channels see every face
        temperature = np.hstack((temperature, np.zeros((size, 1))))

        for name, (i_channel, channel, (i_layer, gas_layer), face, sign, _) in zip(
            ("fuel", "air"), self._channel_sides(lin)
        ):
            d_exchange = sign * channel["electrode_flux"]
            temperature[i_channel] += channel["temperature_faces"]
            temperature[i_channel, :n_x] += np.einsum(
                "sxty,ty->sxy",
                d_exchange,
                np.broadcast_to(
                    gas_layer["flux_temperature"][:, face], (len(d_exchange), n_x)
                ),
            )
            # Inlet concentrations: half of the gas the first element sees
            n_species = i_channel.shape[0]
            inlet = np.zeros((size, n_species))
            inlet[i_layer[:, :, 0]] += 0.5 * gas_layer["channel"][:, :, :, 0]
            exchange = np.einsum(
                "sxty,tuy->sxuy", d_exchange, gas_layer["flux_channel"][:, face]
            )
            inlet[i_channel] += 0.5 * exchange[:, :, :, 0]
            columns[f"inlet_{name}"] = inlet
            flows = np.zeros((size, n_species))
            flows[i_channel] += channel["inlet_flows"]
            columns[f"flows_{name}"] = flows
            pressure = np.zeros(size)
            pressure[i_channel] += channel["pressure"]
            columns[f"pressure_{name}"] = pressure
        columns["temperature_faces"] = temperature
        return columns

    def _temperature_chain(self, lin, columns):
        """
        Effects through the face temperatures of the energy balance.

        Returns
        -------
        tuple
            ``dT_faces`` (temperature_profile_jacobian) and ``(F_T, j_T)``: the
            derivatives of the state equations (size, n_x + 1) and of the local
            currents (n_x, n_x + 1) w.r.t. the face temperatures
        """
        n_x = self.elements
        dR_dT, _ = self._resistance_partials(lin["T"], lin["degradation"])
        j_T = np.zeros((n_x, n_x + 1))
        j_T[np.arange(n_x), np.arange(n_x)] = (
            -lin["current"] / lin["resistance"] * dR_dT
        )
        return lin["temperature_profile"], (columns["temperature_faces"], j_T)

    def _resistance_partials(self, T, degradation):
        """
        Derivatives of the electrolyte resistance of each element.

        Returns
        -------
        tuple
            ``dR/dT`` (n_x,) [ohm m^2/K] and, per electrolyte layer, ``dR/d ohm_deg``
            (n_x,) or None where the layer has no active ohmic degradation
        """
        n_x = self.elements
        ohm_deg = self.degradation_by_layer(degradation)["electrolyte"]
        d_T = np.zeros(n_x)
        d_ohm = []
        for layer, m in zip(self.electrolyte, ohm_deg):
            if m is None:
                d_T = d_T + np.asarray(layer.asr.grad_T(T))
                d_ohm.append(None)
            else:
                d_T = d_T + np.asarray(layer.asr.grad_T(T, ohm_deg=m))
                d_ohm.append(
                    np.broadcast_to(
                        np.asarray(layer.asr.grad_ohm_deg(T, ohm_deg=m)), (n_x,)
                    )
                )
        return d_T, d_ohm

    def boundary_jacobian(self, state, boundary, degradation=None, terms=None) -> dict:
        r"""
        Derivatives of the state equations and local currents w.r.t. the boundary data.

        .. math:: \frac{\partial f}{\partial \theta}, \quad \frac{\partial j}{\partial \theta}

        Parameters
        ----------
        state : CellState
            cell state
        boundary : BoundaryData
            constant load (time None)
        degradation : numpy.ndarray, optional
            degradation material variables (layout of Cell.degradation_by_layer)
        terms : FrozenTerms, optional
            :meth:`nest.cell.Cell.frozen_terms` at the temperature and degradation

        Returns
        -------
        dict
            for each name of :data:`nest.grad.boundary.THETA`: a tuple of ``df/dθ``
            (state length, size of θ) and ``dj/dθ`` (n_x, size of θ); j and P do not
            enter f (the current-mode residual holds j)
        """
        lin = self._linearize(state, boundary, degradation, terms)
        columns = self._parameter_columns(lin)
        size, n_x = lin["size"], self.elements
        profile, (F_T, j_T) = self._temperature_chain(lin, columns)

        i = lin["indices"]
        d_voltage = np.zeros(size)
        _scatter(
            d_voltage, i["pf"], -lin["charge_f"]["end_current"] * lin["conductance"]
        )
        _scatter(
            d_voltage, i["pa"], -lin["charge_a"]["start_current"] * lin["conductance"]
        )
        inlet_f, inlet_a = lin["inlet_f"], lin["inlet_a"]
        d_T = (
            F_T @ profile["T"]
            + columns["inlet_fuel"] @ inlet_f["temperature"]
            + columns["inlet_air"] @ inlet_a["temperature"]
        )
        return {
            "V": (
                (d_voltage + F_T @ profile["V"])[:, None],
                (-lin["conductance"] + j_T @ profile["V"])[:, None],
            ),
            "j": (np.zeros((size, 1)), np.zeros((n_x, 1))),
            "n_fuel": (
                columns["inlet_fuel"] @ inlet_f["flows"]
                + columns["flows_fuel"]
                + F_T @ profile["n_fuel"],
                j_T @ profile["n_fuel"],
            ),
            "n_air": (
                columns["inlet_air"] @ inlet_a["flows"]
                + columns["flows_air"]
                + F_T @ profile["n_air"],
                j_T @ profile["n_air"],
            ),
            "T": (d_T[:, None], (j_T @ profile["T"])[:, None]),
            "P": (np.zeros((size, 1)), np.zeros((n_x, 1))),
            "fuel_pressure": (
                (
                    columns["inlet_fuel"] @ inlet_f["pressure"]
                    + columns["pressure_fuel"]
                )[:, None],
                np.zeros((n_x, 1)),
            ),
            "air_pressure": (
                (columns["inlet_air"] @ inlet_a["pressure"] + columns["pressure_air"])[
                    :, None
                ],
                np.zeros((n_x, 1)),
            ),
        }

    def degradation_jacobian(self, state, boundary, degradation, terms=None):
        r"""
        Derivatives of the state equations and local currents w.r.t. the degradation variables.

        .. math:: \frac{\partial f}{\partial m}, \quad \frac{\partial j}{\partial m}

        Parameters
        ----------
        state : CellState
            cell state
        boundary : BoundaryData
            voltage [V], temperature [K], channel pressures [Pa] and inlet flows [mol/s]
        degradation : numpy.ndarray
            degradation material variables (layout of Cell.degradation_by_layer,
            with or without the trailing integrated power)
        terms : FrozenTerms, optional
            :meth:`nest.cell.Cell.frozen_terms` at the temperature and degradation

        Returns
        -------
        tuple
            ``df/dm`` (state length, len(degradation)) and ``dj/dm`` (n_x, len(degradation))
        """
        lin = self._linearize(state, boundary, degradation, terms)
        columns = self._parameter_columns(lin)
        n_x, T = self.elements, lin["T"]
        n_pol, n_ohm = self.count_pol_deg(), self.count_ohm_deg()
        y = np.asarray(degradation, dtype=float)
        d_f = np.zeros((lin["size"], y.size))
        d_j = np.zeros((n_x, y.size))
        x = np.arange(n_x)
        by_layer = self.degradation_by_layer(y)

        k = 0
        for key, electrode in (
            ("fuel", self.electrode_fuel),
            ("air", self.electrode_air),
        ):
            if not electrode.degradation.pol_active:
                continue
            slope = np.array(
                [
                    float(np.asarray(electrode.degradation.pol_deg.grad_m(m)))
                    for m in by_layer[key]
                ]
            )
            d_f[:, x * n_pol + k] = columns[f"pol_factor_{key}"] * slope
            k += 1

        _, d_ohm = self._resistance_partials(T, y)
        d_current_d_R = -lin["current"] / lin["resistance"]
        k = 0
        for slope in d_ohm:
            if slope is None:
                continue
            column = n_pol * n_x + x * n_ohm + k
            d_f[:, column] = columns["resistance"] * slope
            d_j[x, column] = d_current_d_R * slope
            k += 1
        if self.energy_balance:
            profile, (F_T, j_T) = self._temperature_chain(lin, columns)
            d_T = profile["degradation"]
            if d_T.shape[1] < y.size:  # without the trailing integrated power
                d_T = np.hstack((d_T, np.zeros((n_x + 1, y.size - d_T.shape[1]))))
            d_f += F_T @ d_T
            d_j += j_T @ d_T
        return d_f, d_j

    def degradation_rate_jacobian(self, state, boundary, y, t=0.0) -> dict:
        r"""
        Partial derivatives of :meth:`nest.cell.Cell.degradation_rate`.

        The degradation models must be ``nest.grad`` models (material_dt_partials).
        With the energy balance, the element temperatures follow the state, the
        voltage, the inlet data and y (:meth:`temperature_profile_jacobian`).

        .. math:: \frac{\partial g}{\partial (y_{state}, V, m, \theta)}, \quad \frac{dm}{dt} = g(y_{state}, V, m, \theta, t)

        Parameters
        ----------
        state : CellState
            cell state
        boundary : BoundaryData
            voltage [V] (boundary.V), temperature [K] and pressures [Pa]
        y : numpy.ndarray
            material variables, then the integrated power density
        t : float, optional
            time [h]

        Returns
        -------
        dict
            ``"state"`` (n_y, state length), ``"voltage"`` (n_y,), ``"y"`` (n_y, n_y),
            ``"T"`` and ``"P"`` (n_y,), ``"n_fuel"`` and ``"n_air"`` (n_y, n_species), zero
            without the energy balance, and ``"fuel_pressure"``, ``"air_pressure"``
            (n_y,), zero (the models see the pressures through P and the gas)
        """
        self._check_jacobian_support()
        fuel, air = self.electrode_fuel, self.electrode_air
        n_x, n_pol, n_ohm = self.elements, self.count_pol_deg(), self.count_ohm_deg()
        y = np.asarray(y, dtype=float)
        n_y = y.size
        P, voltage = boundary.P, float(boundary.V)
        # Element temperatures: the inlet temperature, or the energy-balance profile
        T = (
            self.temperature_profile(state, boundary, y)[:-1]
            if self.energy_balance
            else np.full(n_x, float(boundary.T))
        )
        indices, n_state = self._indices(state)
        # Columns: state, V, y, the temperature of each element, P
        i_V, i_y = n_state, n_state + 1 + np.arange(n_y)
        i_T, i_P = n_state + 1 + n_y + np.arange(n_x), n_state + 1 + n_y + n_x
        n_columns = n_state + 2 + n_y + n_x

        def unit(column):
            vector = np.zeros(n_columns)
            vector[column] = 1.0
            return vector

        def scaled(coefficient, gradient):
            # an exact zero drops out (0 * inf would give NaN in the column of an empty oxide)
            coefficient = np.asarray(coefficient, dtype=float)
            if not np.any(coefficient):
                return 0.0
            with np.errstate(invalid="ignore"):  # only in the infinite columns
                return coefficient * gradient

        psi_f, psi_a, c_pf, c_pa = state.unpack_states()[:4]
        resistance = np.broadcast_to(
            np.asarray(self.resistance(T, y), dtype=float), (n_x,)
        )
        driving = -voltage - psi_f[-1] + psi_a[0]
        current = driving / resistance
        c_f, c_a = c_pf[:, -1], c_pa[:, 0]
        Ps_f, Ps_a = R * T * c_f, R * T * c_a
        Vn_f, Vn_a = fuel.kinetic.V_nernst_half, air.kinetic.V_nernst_half
        eta_f = psi_f[-1] - Vn_f(T, Ps_f)
        eta_a = -(psi_a[0] + Vn_a(T, Ps_a))
        dVf_dP, dVa_dP = (
            np.asarray(Vn_f.grad_Ps(T, Ps_f)),
            np.asarray(Vn_a.grad_Ps(T, Ps_a)),
        )
        dVf_dT = np.broadcast_to(np.asarray(Vn_f.grad_T(T, Ps_f)), (n_x,))
        dVa_dT = np.broadcast_to(np.asarray(Vn_a.grad_T(T, Ps_a)), (n_x,))

        # Resistance of each element: T and the ohm_deg of each electrolyte layer
        dR_dT, d_ohm = self._resistance_partials(T, y)
        ohm_columns = []
        k = 0
        for slope in d_ohm:
            ohm_columns.append(
                None
                if slope is None
                else (n_pol * n_x + np.arange(n_x) * n_ohm + k, slope)
            )
            k += slope is not None

        rows = np.zeros((n_y, n_columns))
        mean_current = np.zeros(n_columns)
        for e in range(n_x):
            g_current = (
                -unit(indices["pf"][-1, e]) + unit(indices["pa"][0, e]) - unit(i_V)
            ) / resistance[e]
            g_resistance = dR_dT[e] * unit(i_T[e])
            for entry in ohm_columns:
                if entry is not None:
                    # into its own column only: infinite for an oxide of zero thickness
                    g_resistance[i_y[entry[0][e]]] += entry[1][e]
            g_current = g_current - current[e] / resistance[e] * g_resistance
            mean_current += g_current / n_x
            T_e, g_T = float(T[e]), unit(i_T[e])
            g_Ps_f = np.stack(
                [
                    R * T_e * unit(indices["cpf"][s, -1, e]) + R * c_f[s, e] * g_T
                    for s in range(c_f.shape[0])
                ]
            )
            g_eta_f = (
                unit(indices["pf"][-1, e]) - dVf_dP[:, e] @ g_Ps_f - dVf_dT[e] * g_T
            )
            g_Ps_a = np.stack(
                [
                    R * T_e * unit(indices["cpa"][s, 0, e]) + R * c_a[s, e] * g_T
                    for s in range(c_a.shape[0])
                ]
            )
            g_eta_a = (
                -unit(indices["pa"][0, e]) - dVa_dP[:, e] @ g_Ps_a - dVa_dT[e] * g_T
            )

            layer_state = BoundaryData(
                V=0.0,
                j=current[e],
                n_fuel=Ps_f[:, e],
                n_air=Ps_a[:, e],
                T=T_e,
                P=P,
                fuel_pressure=boundary.fuel_pressure,
                air_pressure=boundary.air_pressure,
            )

            def row(model, m, slot, g_V, eta_fuel=None):
                partials = model.material_dt_partials(
                    m, layer_state, t, eta_fuel=eta_fuel
                )
                return (
                    scaled(partials["m"], unit(i_y[slot]))
                    + scaled(partials["T"], g_T)
                    + scaled(partials["P"], unit(i_P))
                    + scaled(partials["j"], g_current)
                    + scaled(partials["V"], g_V)
                    + np.asarray(partials["n_fuel"], dtype=float) @ g_Ps_f
                    + (
                        0.0
                        if eta_fuel is None
                        else scaled(partials["eta_fuel"], g_eta_f)
                    )
                )

            i = 0
            for electrode, eta, g_eta in (
                (fuel, eta_f[e], g_eta_f),
                (air, eta_a[e], g_eta_a),
            ):
                if electrode.degradation.pol_active:
                    _require_partials(electrode.degradation)
                    slot = i + e * n_pol
                    layer_state.V = eta
                    rows[slot] += row(electrode.degradation, y[slot], slot, g_eta)
                    i += 1
            i = 0
            for layer in self.electrolyte:
                if layer.degradation.ohm_active:
                    _require_partials(layer.degradation)
                    slot = n_pol * n_x + i + e * n_ohm
                    m = y[slot]
                    layer_state.V = layer.V_ohm(current[e], T_e, ohm_deg=m)
                    g_V = (
                        scaled(
                            layer.V_ohm.grad_j(current[e], T_e, ohm_deg=m), g_current
                        )
                        + scaled(layer.V_ohm.grad_T(current[e], T_e, ohm_deg=m), g_T)
                        + scaled(
                            layer.V_ohm.grad_ohm_deg(current[e], T_e, ohm_deg=m),
                            unit(i_y[slot]),
                        )
                    )
                    rows[slot] += row(
                        layer.degradation, m, slot, g_V, eta_fuel=eta_f[e]
                    )
                    i += 1
        # Integrated power density
        rows[-1] = voltage * mean_current + np.mean(current) * unit(i_V)

        # The element temperatures: the inlet one, or the profile of the energy balance
        rows_T = rows[:, i_T]
        profile = self.temperature_profile_jacobian(state, boundary, y)
        d_y = rows[:, i_y]
        if profile["degradation"] is not None:
            d_y = d_y + rows_T @ profile["degradation"][:n_x]
        zeros = np.zeros(n_y)
        return {
            "state": rows[:, :n_state] + rows_T @ profile["state"][:n_x],
            "voltage": rows[:, i_V] + rows_T @ profile["V"][:n_x],
            "y": d_y,
            "T": rows_T @ profile["T"][:n_x],
            "P": rows[:, i_P],
            "n_fuel": rows_T @ profile["n_fuel"][:n_x],
            "n_air": rows_T @ profile["n_air"][:n_x],
            "fuel_pressure": zeros,
            "air_pressure": zeros.copy(),
        }

    def temperature_profile_jacobian(self, state, boundary, degradation=None) -> dict:
        r"""
        Derivatives of :meth:`nest.cell.Cell.temperature_profile` (energy balance).

        .. math:: T_{k+1} = T_k + \frac{j_k A_k \left(V_{tn}(T_k) - V\right)}{\sum_i \dot{n}_i c_{p,i}(T_k)}

        Parameters
        ----------
        state : CellState
            cell state
        boundary : BoundaryData
            voltage [V], inlet temperature [K] and inlet flows [mol/s]
        degradation : numpy.ndarray, optional
            degradation material variables (layout of Cell.degradation_by_layer)

        Returns
        -------
        dict
            derivatives of the face temperatures (n_x + 1): ``"state"`` (n_x + 1,
            state length), ``"V"`` and ``"T"`` (n_x + 1,), ``"n_fuel"``, ``"n_air"``
            (n_x + 1, n_species) and ``"degradation"`` (n_x + 1, len(degradation)), or
            None without degradation; isothermal: 1 for the inlet temperature, else 0
        """
        n_x = self.elements
        indices, n_state = self._indices(state)
        n_f, n_a = np.size(boundary.n_fuel), np.size(boundary.n_air)
        n_y = 0 if degradation is None else np.size(degradation)
        # Variables: psi_f[-1] and psi_a[0] of each element, V, T_in, n_fuel, n_air, degradation
        i_pf, i_pa, i_V, i_T = (
            np.arange(n_x),
            n_x + np.arange(n_x),
            2 * n_x,
            2 * n_x + 1,
        )
        i_nf = 2 * n_x + 2 + np.arange(n_f)
        i_na = i_nf[-1] + 1 + np.arange(n_a) if n_a else np.array([], dtype=int)
        i_y = 2 * n_x + 2 + n_f + n_a + np.arange(n_y)
        n_w = 2 * n_x + 2 + n_f + n_a + n_y
        faces = np.zeros((n_x + 1, n_w))
        faces[:, i_T] = 1.0
        if self.energy_balance:
            faces = self._profile_recursion(
                state, boundary, degradation, n_w, i_pf, i_pa, i_V, i_T, i_nf, i_na, i_y
            )
        d_state = np.zeros((n_x + 1, n_state))
        d_state[:, indices["pf"][-1]] = faces[:, i_pf]
        d_state[:, indices["pa"][0]] = faces[:, i_pa]
        return {
            "state": d_state,
            "V": faces[:, i_V],
            "T": faces[:, i_T],
            "n_fuel": faces[:, i_nf],
            "n_air": faces[:, i_na],
            "degradation": None if degradation is None else faces[:, i_y],
        }

    def _profile_recursion(
        self, state, boundary, degradation, n_w, i_pf, i_pa, i_V, i_T, i_nf, i_na, i_y
    ):
        """
        Forward recursion of the face temperatures and their gradients, as temperature_profile.

        Returns
        -------
        numpy.ndarray
            gradients of the face temperatures, shape (n_x + 1, n_w)
        """
        n_x = self.elements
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
        g_fuel = np.zeros((fuel_flows.size, n_w))
        g_fuel[np.arange(fuel_flows.size), i_nf] = 1.0
        g_air = np.zeros((air_flows.size, n_w))
        g_air[np.arange(air_flows.size), i_na] = 1.0
        nu_f = (
            np.asarray(fuel.kinetic.nu, dtype=float)
            / (fuel.kinetic.n_e * F)
            * element_area
        )
        nu_a = (
            np.asarray(air.kinetic.nu, dtype=float)
            / (air.kinetic.n_e * F)
            * element_area
        )
        species_f = fuel.kinetic.gas.species
        species_a = air.kinetic.gas.species
        n_pol, n_ohm = self.count_pol_deg(), self.count_ohm_deg()
        ohm_deg = self.degradation_by_layer(degradation)["electrolyte"]

        temperature = float(boundary.T)
        faces = np.zeros((n_x + 1, n_w))
        faces[0, i_T] = 1.0
        for k in range(n_x):
            g_T = faces[k]
            T = temperature
            # Resistance of element k at T, and its derivatives
            resistance, dR_dT, g_R = 0.0, 0.0, np.zeros(n_w)
            slot = 0
            for layer, m in zip(self.electrolyte, ohm_deg):
                if m is None:
                    resistance += float(np.asarray(layer.asr(T)))
                    dR_dT += float(np.asarray(layer.asr.grad_T(T)))
                else:
                    resistance += float(np.asarray(layer.asr(T, ohm_deg=m[k])))
                    dR_dT += float(np.asarray(layer.asr.grad_T(T, ohm_deg=m[k])))
                    g_R[i_y[n_pol * n_x + k * n_ohm + slot]] += float(
                        np.asarray(layer.asr.grad_ohm_deg(T, ohm_deg=m[k]))
                    )
                    slot += 1
            g_R = g_R + dR_dT * g_T
            current = driving[k] / resistance
            g_current = np.zeros(n_w)
            g_current[i_V] -= 1.0
            g_current[i_pf[k]] -= 1.0
            g_current[i_pa[k]] += 1.0
            g_current = g_current / resistance - current / resistance * g_R

            fuel_flows = fuel_flows + nu_f * current
            air_flows = air_flows + nu_a * current
            g_fuel = g_fuel + np.outer(nu_f, g_current)
            g_air = g_air + np.outer(nu_a, g_current)
            cp_f = np.array([float(np.asarray(s.cp(T))) for s in species_f])
            cp_a = np.array([float(np.asarray(s.cp(T))) for s in species_a])
            dcp_f = np.array([float(np.asarray(s.cp.grad_T(T))) for s in species_f])
            dcp_a = np.array([float(np.asarray(s.cp.grad_T(T))) for s in species_a])
            capacity = fuel_flows @ cp_f + air_flows @ cp_a
            g_capacity = (
                cp_f @ g_fuel
                + cp_a @ g_air
                + (fuel_flows @ dcp_f + air_flows @ dcp_a) * g_T
            )

            V_tn = float(np.asarray(self.V_thermoneutral(T)))
            dV_tn = -float(
                np.asarray(fuel.kinetic.V_thermoneutral_half.grad_T(T))
                + np.asarray(air.kinetic.V_thermoneutral_half.grad_T(T))
            )
            scale = self._heat_scale * element_area
            heat = scale * current * (V_tn - voltage)
            g_heat = scale * ((V_tn - voltage) * g_current + current * dV_tn * g_T)
            g_heat[i_V] -= scale * current
            new = T + heat / capacity
            low, high = cell._TEMPERATURE_LIMITS
            if low < new < high:
                faces[k + 1] = g_T + g_heat / capacity - heat / capacity**2 * g_capacity
            temperature = float(np.clip(new, low, high))
        return faces


def _require_partials(model):
    """
    Raise unless a degradation model gives the partials of its rate.

    Raises
    ------
    TypeError
        for a model that is not a ``nest.grad`` degradation model
    """
    if not hasattr(model, "material_dt_partials"):
        raise TypeError(
            f"{type(model).__name__} has no rate gradients; use a nest.grad.degradation model"
        )

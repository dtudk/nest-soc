"""
Resolved cell model with the analytical Jacobian of its state equations.
"""

import numpy as np
import scipy.sparse

from nest import cell, layers
from nest.boundary import BoundaryData
from nest.constants import R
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
    The Jacobians cover the isothermal model; the energy balance raises
    :class:`NotImplementedError`.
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
        Raise for the model features the Jacobian does not cover yet.

        Raises
        ------
        NotImplementedError
            with the energy balance
        ValueError
            without channels
        """
        if self.energy_balance:
            raise NotImplementedError("state Jacobian with energy_balance")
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
        for key, field in zip(("pf", "pa", "cpf", "cpa", "ccf", "cca", "cps"), state.unpack_states()):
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
        d_flows = (np.eye(flows.size) - (flows / total_flow)[:, None]) / total_flow * total
        return {"value": value, "flows": d_flows, "pressure": value / pressure, "temperature": -value / T}

    def _linearize(self, state, boundary, degradation=None, terms=None) -> dict:
        """
        Layer and channel partial derivatives at a state, as in _voltage_state_derivative.

        Returns
        -------
        dict
            the blocks used by the Jacobian methods
        """
        self._check_jacobian_support()
        T = float(boundary.T)
        if terms is None or terms.T != T:
            terms = self.frozen_terms(T, degradation)
        fuel, air, support = self.electrode_fuel, self.electrode_air, self.fuel_support
        gas_f, gas_a = fuel.kinetic.gas, air.kinetic.gas
        psi_f, psi_a, c_pf, c_pa, c_cf, c_ca, c_ps = state.unpack_states()
        indices, size = self._indices(state)
        n_x = self.elements

        resistance = np.broadcast_to(np.asarray(terms.resistance, dtype=float), (n_x,))
        conductance = 1 / resistance
        current = (-boundary.V - psi_f[-1] + psi_a[0]) * conductance
        seen_f = self.channel_electrode_concentrations(c_cf, boundary.n_fuel, boundary.fuel_pressure, T)
        seen_a = self.channel_electrode_concentrations(c_ca, boundary.n_air, boundary.air_pressure, T)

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
            "T": T, "terms": terms, "indices": indices, "size": size, "boundary": boundary,
            "resistance": resistance, "conductance": conductance, "current": current,
            "charge_f": charge_f, "charge_a": charge_a,
        }
        if self.has_support:
            lin["gas_s"] = support.gas_balance_jacobian(c_ps, T, gas_f, channel_concentrations=seen_f)
            lin["gas_f"] = fuel.gas_balance_jacobian(c_pf, T, gas_f)
            lin["interface"] = interface_flux_jacobian(support, fuel, c_ps, c_pf, T, gas_f)
            interface = layers.interface_flux(support, fuel, c_ps, c_pf, T, gas_f)
            _, flux_s = support.gas_balance(
                c_ps, T, gas_f, channel_concentrations=seen_f, end_flux=interface
            )
            fuel_channel_flux = flux_s[:, 0]
            lin["facing_f"] = (indices["cps"], lin["gas_s"])
        else:
            lin["gas_f"] = fuel.gas_balance_jacobian(c_pf, T, gas_f, channel_concentrations=seen_f)
            _, flux_f = fuel.gas_balance(c_pf, T, gas_f, source_f, channel_concentrations=seen_f)
            fuel_channel_flux = flux_f[:, 0]
            lin["facing_f"] = (indices["cpf"], lin["gas_f"])
        lin["gas_a"] = air.gas_balance_jacobian(
            c_pa, T, gas_a, channel_concentrations=seen_a, channel_at_start=False
        )
        _, flux_a = air.gas_balance(
            c_pa, T, gas_a, -source_a, channel_concentrations=seen_a, channel_at_start=False
        )
        lin["facing_a"] = (indices["cpa"], lin["gas_a"])
        lin["channel_f"] = self.channel_gas_balance_jacobian(
            self.fuel_channel, c_cf, fuel_channel_flux, boundary.n_fuel, boundary.fuel_pressure, T
        )
        lin["channel_a"] = self.channel_gas_balance_jacobian(
            self.air_channel, c_ca, -flux_a[:, -1], boundary.n_air, boundary.air_pressure, T
        )
        lin["inlet_f"] = self._inlet_concentrations(boundary.n_fuel, boundary.fuel_pressure, T)
        lin["inlet_a"] = self._inlet_concentrations(boundary.n_air, boundary.air_pressure, T)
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
        indices, size = self._indices(state)
        rows = np.concatenate((np.arange(n_x), np.arange(n_x)))
        columns = np.concatenate((indices["pf"][-1], indices["pa"][0]))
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
            derivatives of dc/dt: ``"concentrations"`` and ``"electrode_flux"`` (S, n_x,
            S, n_x) [1/s, 1/m], the flux part lower triangular along the channel
            (upstream exchange changes the velocity); ``"inlet_flows"`` (S, n_x, S);
            ``"pressure"`` and ``"temperature"`` (S, n_x)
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

        # The inlet face carries inlet_flows / A whatever P and T; the other faces move
        # with velocity ~ (sum of flows) T / P
        molar_flux = velocity[1:] * c  # faces 1..n_x
        upstream_flux = np.concatenate((np.zeros((n_species, 1)), molar_flux[:, :-1]), axis=1)
        d_scale = -(molar_flux - upstream_flux) / spacing  # d(dc/dt) per unit relative velocity
        c_upstream = np.concatenate((np.zeros((n_species, 1)), c[:, :-1]), axis=1)
        d_inlet = np.zeros((n_species, n_x, n_species))
        d_inlet += (-(c - c_upstream) / (total * channel_area * spacing))[:, :, None]
        d_inlet[:, 0, :] += np.eye(n_species) / (channel_area * spacing)
        return {
            "concentrations": d_c,
            "electrode_flux": d_flux,
            "inlet_flows": d_inlet,
            "pressure": -d_scale / pressure,
            "temperature": d_scale / float(T),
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
                i_c[:, :, None, :], np.moveaxis(i_c, 0, 1)[None], source * charge["source_concentrations"]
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
        for i_channel, channel, (i_layer, gas_layer), face, sign, _ in self._channel_sides(lin):
            _add_channel_mean(jacobian, i_layer, i_channel, gas_layer["channel"])
            rows = i_channel[:, :, None, None]
            jacobian.add(rows, i_channel[None, None], channel["concentrations"])
            d_exchange = sign * channel["electrode_flux"]  # d(dc/dt) / d(face flux), (S, n_x, S, n_x)
            jacobian.add(
                rows[..., None],
                i_layer[None, None],
                np.einsum("sxty,tuzy->sxuzy", d_exchange, gas_layer["flux_concentrations"][:, face]),
            )
            self._add_channel_exchange(
                jacobian,
                i_channel,
                np.einsum("sxty,tuy->sxuy", d_exchange, gas_layer["flux_channel"][:, face]),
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

    def _parameter_columns(self, lin) -> dict:
        """
        Derivatives of the state equations w.r.t. the intermediate parameters.

        Returns
        -------
        dict
            ``"resistance"``, ``"pol_factor_fuel"``, ``"pol_factor_air"`` (size, n_x):
            per element; ``"temperature"`` (size,): at fixed resistance and inlet
            concentrations; ``"inlet_fuel"``, ``"inlet_air"`` (size, S): w.r.t. the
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
            _scatter(column, i_c, sign * gas_jac["source"] * charge["source_pol_factor"])
            columns[key] = column

        # Temperature, at fixed resistance and inlet concentrations
        temperature = np.zeros(size)
        _scatter(temperature, i["pf"], charge_f["temperature"])
        _scatter(temperature, i["pa"], charge_a["temperature"])
        _scatter(temperature, i["cpf"], gas_f["temperature"] + gas_f["source"] * charge_f["source_temperature"])
        _scatter(temperature, i["cpa"], gas_a["temperature"] - gas_a["source"] * charge_a["source_temperature"])
        if self.has_support:
            gas_s, interface = lin["gas_s"], lin["interface"]
            _scatter(temperature, i["cps"], gas_s["temperature"])
            _scatter(temperature, i["cpf"][:, 0], gas_f["boundary_flux"] * interface["temperature"])
            _scatter(temperature, i["cps"][:, -1], -gas_s["boundary_flux"] * interface["temperature"])

        for name, (i_channel, channel, (i_layer, gas_layer), face, sign, _) in zip(
            ("fuel", "air"), self._channel_sides(lin)
        ):
            d_exchange = sign * channel["electrode_flux"]
            _scatter(
                temperature,
                i_channel,
                channel["temperature"]
                + np.einsum("sxty,ty->sx", d_exchange, gas_layer["flux_temperature"][:, face]),
            )
            # Inlet concentrations: half of the gas the first element sees
            n_species = i_channel.shape[0]
            inlet = np.zeros((size, n_species))
            inlet[i_layer[:, :, 0]] += 0.5 * gas_layer["channel"][:, :, :, 0]
            exchange = np.einsum("sxty,tuy->sxuy", d_exchange, gas_layer["flux_channel"][:, face])
            inlet[i_channel] += 0.5 * exchange[:, :, :, 0]
            columns[f"inlet_{name}"] = inlet
            flows = np.zeros((size, n_species))
            flows[i_channel] += channel["inlet_flows"]
            columns[f"flows_{name}"] = flows
            pressure = np.zeros(size)
            pressure[i_channel] += channel["pressure"]
            columns[f"pressure_{name}"] = pressure
        columns["temperature"] = temperature
        return columns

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
                d_ohm.append(np.broadcast_to(np.asarray(layer.asr.grad_ohm_deg(T, ohm_deg=m)), (n_x,)))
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
        size, n_x, T = lin["size"], self.elements, lin["T"]
        d_current_d_R = -lin["current"] / lin["resistance"]

        i = lin["indices"]
        d_voltage = np.zeros(size)
        _scatter(d_voltage, i["pf"], -lin["charge_f"]["end_current"] * lin["conductance"])
        _scatter(d_voltage, i["pa"], -lin["charge_a"]["start_current"] * lin["conductance"])
        dR_dT, _ = self._resistance_partials(T, degradation)
        inlet_f, inlet_a = lin["inlet_f"], lin["inlet_a"]
        d_T = (
            columns["temperature"]
            + columns["resistance"] @ dR_dT
            + columns["inlet_fuel"] @ inlet_f["temperature"]
            + columns["inlet_air"] @ inlet_a["temperature"]
        )
        n_fuel, n_air = np.size(boundary.n_fuel), np.size(boundary.n_air)
        return {
            "V": (d_voltage[:, None], -lin["conductance"][:, None]),
            "j": (np.zeros((size, 1)), np.zeros((n_x, 1))),
            "n_fuel": (
                columns["inlet_fuel"] @ inlet_f["flows"] + columns["flows_fuel"],
                np.zeros((n_x, n_fuel)),
            ),
            "n_air": (
                columns["inlet_air"] @ inlet_a["flows"] + columns["flows_air"],
                np.zeros((n_x, n_air)),
            ),
            "T": (d_T[:, None], (d_current_d_R * dR_dT)[:, None]),
            "P": (np.zeros((size, 1)), np.zeros((n_x, 1))),
            "fuel_pressure": (
                (columns["inlet_fuel"] @ inlet_f["pressure"] + columns["pressure_fuel"])[:, None],
                np.zeros((n_x, 1)),
            ),
            "air_pressure": (
                (columns["inlet_air"] @ inlet_a["pressure"] + columns["pressure_air"])[:, None],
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
        for key, electrode in (("fuel", self.electrode_fuel), ("air", self.electrode_air)):
            if not electrode.degradation.pol_active:
                continue
            slope = np.array([float(np.asarray(electrode.degradation.pol_deg.grad_m(m))) for m in by_layer[key]])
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
        return d_f, d_j

    def degradation_rate_jacobian(self, state, boundary, y, t=0.0) -> dict:
        r"""
        Partial derivatives of :meth:`nest.cell.Cell.degradation_rate` (isothermal).

        The degradation models must be ``nest.grad`` models (material_dt_partials).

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
            ``"state"`` (n_y, state length), ``"voltage"`` (n_y,), ``"y"`` (n_y, n_y), and
            ``"T"``, ``"P"``, ``"fuel_pressure"``, ``"air_pressure"`` (n_y,), the last two
            zero (the models see the pressures through P and the gas)
        """
        self._check_jacobian_support()
        fuel, air = self.electrode_fuel, self.electrode_air
        n_x, n_pol, n_ohm = self.elements, self.count_pol_deg(), self.count_ohm_deg()
        y = np.asarray(y, dtype=float)
        n_y = y.size
        T, P, voltage = float(boundary.T), boundary.P, float(boundary.V)
        indices, n_state = self._indices(state)
        # Columns: state, V, y, T, P
        i_V, i_y, i_T, i_P = n_state, n_state + 1 + np.arange(n_y), n_state + 1 + n_y, n_state + 2 + n_y
        n_columns = n_state + 3 + n_y

        def unit(column):
            vector = np.zeros(n_columns)
            vector[column] = 1.0
            return vector

        psi_f, psi_a, c_pf, c_pa = state.unpack_states()[:4]
        resistance = np.broadcast_to(np.asarray(self.resistance(T, y), dtype=float), (n_x,))
        driving = -voltage - psi_f[-1] + psi_a[0]
        current = driving / resistance
        c_f, c_a = c_pf[:, -1], c_pa[:, 0]
        Ps_f, Ps_a = R * T * c_f, R * T * c_a
        Vn_f, Vn_a = fuel.kinetic.V_nernst_half, air.kinetic.V_nernst_half
        eta_f = psi_f[-1] - Vn_f(T, Ps_f)
        eta_a = -(psi_a[0] + Vn_a(T, Ps_a))
        dVf_dP, dVa_dP = np.asarray(Vn_f.grad_Ps(T, Ps_f)), np.asarray(Vn_a.grad_Ps(T, Ps_a))
        dVf_dT = np.broadcast_to(np.asarray(Vn_f.grad_T(T, Ps_f)), (n_x,))
        dVa_dT = np.broadcast_to(np.asarray(Vn_a.grad_T(T, Ps_a)), (n_x,))

        # Resistance of each element: T and the ohm_deg of each electrolyte layer
        dR_dT, d_ohm = self._resistance_partials(T, y)
        ohm_columns = []
        k = 0
        for slope in d_ohm:
            ohm_columns.append(None if slope is None else (n_pol * n_x + np.arange(n_x) * n_ohm + k, slope))
            k += slope is not None

        rows = np.zeros((n_y, n_columns))
        mean_current = np.zeros(n_columns)
        for e in range(n_x):
            g_current = (-unit(indices["pf"][-1, e]) + unit(indices["pa"][0, e]) - unit(i_V)) / resistance[e]
            g_resistance = dR_dT[e] * unit(i_T)
            for entry in ohm_columns:
                if entry is not None:
                    g_resistance = g_resistance + entry[1][e] * unit(i_y[entry[0][e]])
            g_current = g_current - current[e] / resistance[e] * g_resistance
            mean_current += g_current / n_x
            g_Ps_f = np.stack([R * T * unit(indices["cpf"][s, -1, e]) + R * c_f[s, e] * unit(i_T)
                               for s in range(c_f.shape[0])])
            g_eta_f = unit(indices["pf"][-1, e]) - dVf_dP[:, e] @ g_Ps_f - dVf_dT[e] * unit(i_T)
            g_Ps_a = np.stack([R * T * unit(indices["cpa"][s, 0, e]) + R * c_a[s, e] * unit(i_T)
                               for s in range(c_a.shape[0])])
            g_eta_a = -unit(indices["pa"][0, e]) - dVa_dP[:, e] @ g_Ps_a - dVa_dT[e] * unit(i_T)

            layer_state = BoundaryData(
                V=0.0, j=current[e], n_fuel=Ps_f[:, e], n_air=Ps_a[:, e], T=T, P=P,
                fuel_pressure=boundary.fuel_pressure, air_pressure=boundary.air_pressure,
            )

            def row(model, m, slot, g_V, eta_fuel=None):
                partials = model.material_dt_partials(m, layer_state, t, eta_fuel=eta_fuel)
                return (
                    partials["m"] * unit(i_y[slot])
                    + partials["T"] * unit(i_T)
                    + partials["P"] * unit(i_P)
                    + partials["j"] * g_current
                    + partials["V"] * g_V
                    + np.asarray(partials["n_fuel"], dtype=float) @ g_Ps_f
                    + (0.0 if eta_fuel is None else partials["eta_fuel"] * g_eta_f)
                )

            i = 0
            for electrode, eta, g_eta in ((fuel, eta_f[e], g_eta_f), (air, eta_a[e], g_eta_a)):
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
                    layer_state.V = layer.V_ohm(current[e], T, ohm_deg=m)
                    g_V = (
                        np.asarray(layer.V_ohm.grad_j(current[e], T, ohm_deg=m)) * g_current
                        + np.asarray(layer.V_ohm.grad_T(current[e], T, ohm_deg=m)) * unit(i_T)
                        + np.asarray(layer.V_ohm.grad_ohm_deg(current[e], T, ohm_deg=m)) * unit(i_y[slot])
                    )
                    rows[slot] += row(layer.degradation, m, slot, g_V, eta_fuel=eta_f[e])
                    i += 1
        # Integrated power density
        rows[-1] = voltage * mean_current + np.mean(current) * unit(i_V)

        zeros = np.zeros(n_y)
        return {
            "state": rows[:, :n_state],
            "voltage": rows[:, i_V],
            "y": rows[:, i_y],
            "T": rows[:, i_T],
            "P": rows[:, i_P],
            "fuel_pressure": zeros,
            "air_pressure": zeros.copy(),
        }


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

"""Physical consistency of the resolved cell: equilibrium, gas and charge balances."""

import numpy as np
import pytest
from conftest import make_resolved_cell

from nest.constants import F, R
from nest.solvers.steadystate import SteadyStateSolver


def _electrode_volume(electrode):
    """
    Control volume per area of each potential node [m] (Layer.charge_balance).

    Returns
    -------
    np.ndarray
        Volumes, shaped (n_nodes, 1).
    """
    n_nodes = electrode.potential_nodes
    spacing = electrode.delta / max(n_nodes - 1, 1)
    volume = np.full(n_nodes, spacing)
    if n_nodes > 1:
        volume[[0, -1]] /= 2
    return volume[:, None]


def _reaction_current(electrode, rate, start_current, end_current):
    """
    Faradaic current of each element from its charge balance [A/m^2].

    Returns
    -------
    np.ndarray
        Current in minus current out minus stored charge, shaped (n_x,).
    """
    stored = electrode.capacitance_volumetric * (_electrode_volume(electrode) * rate)
    return end_current - start_current - stored.sum(axis=0)


def _perturbed_state(cell, boundary):
    """
    Open-circuit state with gas gradients across the layers and active reactions.

    The channels keep the inlet gas, so the outlet composition is the inlet one.

    Returns
    -------
    CellState
        Perturbed state.
    """
    state = SteadyStateSolver().initial_state(cell, boundary)
    rng = np.random.default_rng(0)
    for c in (
        state.fuel_pore_concentrations,
        state.air_pore_concentrations,
        state.support_pore_concentrations,
    ):
        c *= 1 + 0.05 * rng.random(c.shape)
    state.fuel_electrode_potentials += 0.01 * rng.random(
        state.fuel_electrode_potentials.shape
    )
    state.air_electrode_potentials -= 0.01 * rng.random(
        state.air_electrode_potentials.shape
    )
    return state


def test_equilibrium(make_boundary):
    """At the Nernst voltage of the inlet gas nothing changes and no current flows."""
    cell = make_resolved_cell()
    boundary = make_boundary()
    state = SteadyStateSolver().initial_state(cell, boundary)
    T = boundary.T
    boundary.V = cell.V_nernst(T, boundary.Ps_fuel(), boundary.Ps_air())

    # Zero activation overpotential at every gas node
    for electrode, potential, c, sign in (
        (
            cell.electrode_fuel,
            state.fuel_electrode_potentials,
            state.fuel_pore_concentrations,
            1,
        ),
        (
            cell.electrode_air,
            state.air_electrode_potentials,
            state.air_pore_concentrations,
            -1,
        ),
    ):
        eta = electrode.potential_at_gas_nodes(
            potential, c.shape[1]
        ) - sign * electrode.kinetic.V_nernst_half(T, R * T * c)
        np.testing.assert_allclose(eta, 0, atol=1e-12)

    derivatives = cell._voltage_state_derivative(state, boundary)
    for field in derivatives.unpack_states():
        np.testing.assert_allclose(field, 0, atol=1e-9)


def test_reaction_stoichiometry(make_boundary):
    """
    Without gas gradients and electrolyte current, the gas follows the reaction:
    H2O is produced as H2 is consumed, at n_e = 2 (fuel) and 4 (air, for O2), and N2
    is inert.
    """
    cell = make_resolved_cell()
    boundary = make_boundary()
    state = SteadyStateSolver().initial_state(cell, boundary)
    state.fuel_electrode_potentials += 0.01
    state.air_electrode_potentials -= 0.01
    # No electrolyte current: the voltage across the electrolyte faces
    boundary.V = SteadyStateSolver._open_circuit_voltage(state)
    rate = cell._voltage_state_derivative(state, boundary)

    for electrode, potential_rate, gas_rate, sign in (
        (
            cell.electrode_fuel,
            rate.fuel_electrode_potentials,
            rate.fuel_pore_concentrations,
            1,
        ),
        (
            cell.electrode_air,
            rate.air_electrode_potentials,
            rate.air_pore_concentrations,
            -1,
        ),
    ):
        reaction = _reaction_current(electrode, potential_rate, 0.0, 0.0)
        assert np.all(np.abs(reaction) > 0)
        # Gas produced per area of each element [mol/(m^2 s)]
        epsilon = electrode.porous_transport().epsilon
        produced = epsilon * electrode.delta / electrode.elements * gas_rate.sum(axis=1)
        kinetic = electrode.kinetic
        expected = sign * np.outer(kinetic.nu, reaction) / (kinetic.n_e * F)
        np.testing.assert_allclose(produced, expected, rtol=1e-9)

    fuel_rate = rate.fuel_pore_concentrations
    np.testing.assert_allclose(fuel_rate[1], -fuel_rate[0], rtol=1e-12)
    np.testing.assert_allclose(rate.air_pore_concentrations[1], 0, atol=1e-12)


@pytest.mark.parametrize("with_support", [True, False])
def test_species_conservation(make_boundary, with_support):
    """
    Gas stored in each channel and its porous layers equals the inlet flow minus the
    outlet flow plus the Faradaic production, for every species, with transport
    between the channel, the electrode, and the support, and reactions running.
    """
    cell = make_resolved_cell()
    if not with_support:
        cell.fuel_support = None
    boundary = make_boundary()
    boundary.V = 0.9
    state = _perturbed_state(cell, boundary)
    rate = cell._voltage_state_derivative(state, boundary)

    T = boundary.T
    psi_f, psi_a = state.fuel_electrode_potentials, state.air_electrode_potentials
    current = (-boundary.V - psi_f[-1] + psi_a[0]) / cell.resistance(T)
    fuel, air, support = cell.electrode_fuel, cell.electrode_air, cell.fuel_support

    def porous(layer, gas_rate):
        # Gas stored per area of each element [mol/(m^2 s)], shaped (n_s, n_x)
        epsilon = layer.porous_transport().epsilon
        return epsilon * layer.delta / layer.elements * gas_rate.sum(axis=1)

    sides = (
        (
            cell.fuel_channel,
            rate.fuel_channel_concentrations,
            porous(fuel, rate.fuel_pore_concentrations)
            + (
                0
                if support is None
                else porous(support, rate.support_pore_concentrations)
            ),
            fuel.kinetic,
            _reaction_current(fuel, rate.fuel_electrode_potentials, 0.0, current),
            boundary.n_fuel,
            boundary.fuel_pressure,
        ),
        (
            cell.air_channel,
            rate.air_channel_concentrations,
            porous(air, rate.air_pore_concentrations),
            air.kinetic,
            # The air reaction consumes gas where the fuel reaction produces it
            -_reaction_current(air, rate.air_electrode_potentials, current, 0.0),
            boundary.n_air,
            boundary.air_pressure,
        ),
    )
    for channel, channel_rate, porous_rate, kinetic, reaction, n_in, pressure in sides:
        dx = channel.length / cell.elements
        width = cell.area / channel.length
        channel_area = channel.width * channel.height
        assert np.all(np.abs(porous_rate) > 0) and np.all(np.abs(reaction) > 0)

        produced = width * dx * (np.outer(kinetic.nu, reaction) / (kinetic.n_e * F))
        # The channel gas keeps its total concentration: the outlet flow is the inlet
        # flow minus the net flow into the porous layers
        np.testing.assert_allclose(channel_rate.sum(axis=0), 0, atol=1e-9)
        into_layers = width * dx * porous_rate - produced
        n_out = (n_in.sum() - into_layers.sum()) * n_in / n_in.sum()

        stored = dx * (channel_area * channel_rate + width * porous_rate)
        np.testing.assert_allclose(
            stored.sum(axis=1),
            n_in - n_out + produced.sum(axis=1),
            rtol=1e-9,
            atol=1e-12 * n_in.sum(),
        )

"""Vertex-centred electrode potentials (Layer.charge_balance) and Cell.resistance."""

import numpy as np
import pytest
from conftest import make_resolved_cell

from nest.constants import R
from nest.layers import _vertex_weights


@pytest.mark.parametrize("n_nodes, n_z", [(1, 4), (2, 4), (3, 4), (5, 4)])
def test_weights_interpolate_linear_potentials(n_nodes, n_z):
    weights = _vertex_weights(n_nodes, n_z)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    if n_nodes > 1:
        # A linear potential across the layer is exact at the gas-node centres
        faces = np.linspace(0, 1, n_nodes)
        centres = (np.arange(n_z) + 0.5) / n_z
        np.testing.assert_allclose(weights @ faces, centres)


def test_resistance_is_the_electrolyte_only():
    cell = make_resolved_cell()
    T = 1000.0
    expected = sum(layer.asr(T) for layer in cell.electrolyte)
    assert cell.resistance(T) == pytest.approx(expected)
    assert cell.grid.n_pf == cell.electrode_fuel.elements + 1


def test_charge_balance_conserves_charge():
    electrode = make_resolved_cell().electrode_fuel
    electrode.elements = 4
    T, n_x, n_z = 1000.0, 3, electrode.elements
    rng = np.random.default_rng(0)
    potential = -0.9 + 0.05 * rng.random((electrode.potential_nodes, n_x))
    concentrations = 6.0 + rng.random((2, n_z, n_x))
    start, end = 0.0, np.array([100.0, -50.0, 20.0])

    rate, _ = electrode.charge_balance(
        potential, concentrations, T, 1, start_current=start, end_current=end
    )

    # Stored charge equals the current in minus the current out minus the reaction
    spacing = electrode.delta / (electrode.potential_nodes - 1)
    volume = np.full(electrode.potential_nodes, spacing)
    volume[[0, -1]] /= 2
    stored = electrode.capacitance_volumetric * (volume[:, None] * rate).sum(axis=0)
    eta = electrode.potential_at_gas_nodes(
        potential, n_z
    ) - electrode.kinetic.V_nernst_half(T, R * T * concentrations)
    reaction = electrode.i_F_vol(eta, T, R * T * concentrations).sum(axis=0) * (
        electrode.delta / n_z
    )
    np.testing.assert_allclose(stored, end - start - reaction, rtol=1e-10)

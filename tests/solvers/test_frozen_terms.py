"""Tests for the terms computed once per solve, and the faster transport paths."""

import copy

import numpy as np
from conftest import make_resolved_cell

from nest import degradation
from nest.constants import R
from nest.layers import BinaryFick, DustyGas, Layer, interface_flux
from nest.properties import BasicSpecies, Mixture
from nest.solvers.steadystate import SteadyStateSolver


class _HalfExchange(degradation.Degradation):
    """Polarization degradation that scales the exchange current by 1 / (1 + m)."""

    def __init__(self):
        super().__init__()
        self.pol_active = True

    def material_dt(self, m, state, time, **kwargs):
        return 0.0

    def pol_deg(self, m, **kwargs):
        return 1 / (1 + m)

    def ohm_deg(self, m, **kwargs):
        return 0.0


def test_frozen_terms_give_the_same_derivative(make_boundary):
    cell = make_resolved_cell(with_oxide=True)
    cell.electrode_fuel.degradation = _HalfExchange()
    boundary = make_boundary()
    y = cell.initial_degradation()
    y[: cell.elements] = np.linspace(0.1, 1.0, cell.elements)  # pol_deg
    state = SteadyStateSolver().initial_state(cell, boundary, 1000.0)
    terms = cell.frozen_terms(boundary.T, y)

    with_terms = cell._voltage_state_derivative(state, boundary, y, terms)
    without = cell._voltage_state_derivative(state, boundary, y)

    np.testing.assert_array_equal(with_terms.to_vector(), without.to_vector())
    np.testing.assert_allclose(terms.pol_factor_fuel, 1 / (1 + y[: cell.elements]))
    assert terms.pol_factor_air is None
    # Terms at another temperature are recomputed, not used
    hotter = copy.copy(boundary)
    hotter.T = boundary.T + 50
    np.testing.assert_array_equal(
        cell._voltage_state_derivative(state, hotter, y, terms).to_vector(),
        cell._voltage_state_derivative(state, hotter, y).to_vector(),
    )


def test_interface_flux_of_equal_transports_matches_one_material():
    gas = Mixture((BasicSpecies.H2, BasicSpecies.H2O))
    rng = np.random.default_rng(0)
    c1 = 5 + rng.random((2, 3, 4))
    c2 = 5 + rng.random((2, 2, 4))
    for model in (BinaryFick, DustyGas):
        shared = model(dp=600e-9, epsilon=0.3, tau=2.0)
        twin = model(dp=600e-9, epsilon=0.3, tau=2.0)
        other = model(dp=300e-9, epsilon=0.3, tau=2.0)
        first = Layer(delta=10e-6, transport=shared)

        same = interface_flux(
            first, Layer(delta=20e-6, transport=shared), c1, c2, 1000.0, gas
        )
        equal = interface_flux(
            first, Layer(delta=20e-6, transport=twin), c1, c2, 1000.0, gas
        )
        series = interface_flux(
            first, Layer(delta=20e-6, transport=other), c1, c2, 1000.0, gas
        )

        np.testing.assert_array_equal(equal, same)
        assert not np.allclose(series, same)


def test_dusty_gas_closed_form_matches_linear_solve():
    gas = Mixture((BasicSpecies.H2, BasicSpecies.H2O))
    model = DustyGas(dp=600e-9, epsilon=0.3, tau=2.0)
    rng = np.random.default_rng(1)
    c = 5 + rng.random((2, 3, 4))
    grad = rng.standard_normal((2, 3, 4)) * 1e3

    flux = model.flux(1000.0, gas, c, grad)
    # Linearity: the flux of a sum of gradients is the sum of the fluxes
    np.testing.assert_allclose(
        model.flux(1000.0, gas, c, grad) + model.flux(1000.0, gas, c, 2 * grad),
        model.flux(1000.0, gas, c, 3 * grad),
        rtol=1e-12,
    )
    # Against an explicit 2x2 solve of the dusty-gas equations at one position
    T, x = 1000.0, c[:, 0, 0] / c[:, 0, 0].sum()
    pf = model.epsilon / model.tau
    D12 = pf * gas.D_ij(0, 1, T, R * T * c[:, 0, 0].sum())
    DK = pf * np.array([model.D_knudsen(T, s) for s in gas.species])
    matrix = np.array(
        [[1 / DK[0] + x[1] / D12, -x[0] / D12], [-x[1] / D12, 1 / DK[1] + x[0] / D12]]
    )
    mu = gas.viscosity(T, x)
    driving = -grad[:, 0, 0] - pf * model.dp**2 / 32 / mu * c[:, 0, 0] / DK * (
        R * T * grad[:, 0, 0].sum()
    )
    np.testing.assert_allclose(
        flux[:, 0, 0], np.linalg.solve(matrix, driving), rtol=1e-6
    )

"""Multicomponent fluxes of StefanMaxwell and DustyGas (resolved cell model)."""

import numpy as np
import pytest

from nest.constants import R
from nest.layers import DustyGas, StefanMaxwell
from nest.properties import BasicSpecies, Mixture

S = BasicSpecies
SYNGAS = Mixture((S.H2, S.H2O, S.CO2, S.CO))
FUEL_N2 = Mixture((S.H2, S.H2O, S.N2))
T = 1000.0


def _gas(gas, seed=0):
    """
    Concentrations and gradients at random positions, shaped (n_s, 3, 4).

    Returns
    -------
    tuple
        Concentrations [mol/m^3] and gradients [mol/m^4].
    """
    rng = np.random.default_rng(seed)
    n = len(gas.species)
    c = 2.0 + 10.0 * rng.random((n, 3, 4))
    return c, rng.standard_normal(c.shape) * 1e3


def _residual(model, gas, c, grad, flux, viscous):
    """
    Dusty-gas equations at every position, written out species by species.

    Returns
    -------
    np.ndarray
        Left-hand side minus right-hand side, shaped like c.
    """
    pf = model.epsilon / model.tau
    total = c.sum(axis=0)
    x = c / total
    pressure = R * T * total
    n = len(gas.species)
    lhs = np.empty_like(c)
    for i in range(n):
        lhs[i] = flux[i] / (pf * model.D_knudsen(T, gas.species[i]))
        for j in range(n):
            if j != i:
                D = pf * gas.D_ij(i, j, T, pressure)
                lhs[i] += (x[j] * flux[i] - x[i] * flux[j]) / D
    rhs = -grad
    if viscous:
        mu = gas.viscosity(T, x)
        DK = np.stack([pf * model.D_knudsen(T, s) for s in gas.species])
        rhs = rhs - pf * model.dp**2 / 32 / mu * c / DK[:, None, None] * (
            R * T * grad.sum(axis=0)
        )
    return lhs - rhs, np.abs(rhs).max()


@pytest.mark.parametrize("gas", [SYNGAS, FUEL_N2, Mixture((S.H2, S.H2O))])
def test_stefan_maxwell_solves_its_equations(gas):
    model = StefanMaxwell(dp=600e-9, epsilon=0.3, tau=2.0)
    c, grad = _gas(gas)
    flux = model.flux(T, gas, c, grad)
    residual, scale = _residual(model, gas, c, grad, flux, viscous=False)
    assert flux.shape == c.shape
    np.testing.assert_allclose(residual, 0, atol=1e-10 * scale)


def test_dusty_gas_solves_its_equations_for_three_species():
    model = DustyGas(dp=600e-9, epsilon=0.3, tau=2.0)
    c, grad = _gas(FUEL_N2)
    flux = model.flux(T, FUEL_N2, c, grad)
    residual, scale = _residual(model, FUEL_N2, c, grad, flux, viscous=True)
    np.testing.assert_allclose(residual, 0, atol=1e-10 * scale)


def test_stefan_maxwell_is_dusty_gas_at_uniform_pressure():
    """Without a total-pressure gradient the Dusty-Gas viscous term vanishes."""
    c, grad = _gas(FUEL_N2, seed=1)
    grad -= grad.mean(axis=0)  # zero total concentration gradient
    args = dict(dp=600e-9, epsilon=0.3, tau=2.0)
    np.testing.assert_allclose(
        StefanMaxwell(**args).flux(T, FUEL_N2, c, grad),
        DustyGas(**args).flux(T, FUEL_N2, c, grad),
        rtol=1e-10,
    )


def test_inert_trace_species_leaves_the_binary_flux():
    """A vanishing third species gives the binary fluxes of the other two."""
    model = StefanMaxwell(dp=600e-9, epsilon=0.3, tau=2.0)
    c, grad = _gas(Mixture((S.H2, S.H2O)), seed=2)
    c3 = np.concatenate((c, np.full((1,) + c.shape[1:], 1e-12)))
    grad3 = np.concatenate((grad, np.zeros((1,) + c.shape[1:])))
    np.testing.assert_allclose(
        model.flux(T, FUEL_N2, c3, grad3)[:2],
        model.flux(T, Mixture((S.H2, S.H2O)), c, grad),
        rtol=1e-9,
    )


def test_flux_with_a_temperature_per_position():
    model = StefanMaxwell(dp=600e-9, epsilon=0.3, tau=2.0)
    c, grad = _gas(SYNGAS, seed=3)
    temperatures = np.array([950.0, 1000.0, 1050.0, 1100.0])
    flux = model.flux(temperatures, SYNGAS, c, grad)
    for k, T_k in enumerate(temperatures):
        np.testing.assert_allclose(
            flux[..., k], model.flux(T_k, SYNGAS, c[..., k], grad[..., k]), rtol=1e-12
        )


def test_species_count_must_match():
    with pytest.raises(ValueError, match="species"):
        StefanMaxwell(dp=600e-9, epsilon=0.3, tau=2.0).flux(
            T, SYNGAS, np.ones((2, 3)), np.zeros((2, 3))
        )

"""
Resolved-model flux gradients of ``nest.grad.transports`` beyond the generic check.

``test_gradients.py`` checks the registered ``flux`` gradients on a binary gas;
this file covers three species and the location-wise ``flux_partials`` blocks
(array temperatures broadcast over several axes, as in ``Layer.gas_balance``).
"""

import numpy as np
import pytest

from nest import transports as base_transports
from nest.grad import properties, transports

species = properties.BasicSpecies
POROUS = dict(dp=6e-7, epsilon=0.3, tau=2.8)
GAS_3 = properties.Mixture((species.H2, species.H2O, species.N2))
# Concentrations [mol/m^3] and gradients [mol/m^4], shaped (3 species, 2, 4)
C = np.stack(
    [
        np.array([[9.0, 8.0, 7.0, 6.0], [8.5, 7.5, 6.5, 5.5]]),
        np.array([[2.0, 3.0, 4.0, 5.0], [2.5, 3.5, 4.5, 5.5]]),
        np.full((2, 4), 1.5),
    ]
)
GRAD_C = np.stack(
    [
        -400.0 * np.ones((2, 4)),
        300.0 * np.ones((2, 4)),
        np.linspace(-50, 50, 8).reshape(2, 4),
    ]
)
T = np.array(
    [900.0, 950.0, 1000.0, 1050.0]
)  # one per element (last axis), as in the cell


def _central(f, x, h):
    # Central difference of f along a perturbation h (same shape as x)
    return (f(x + h) - f(x - h)) / 2


@pytest.mark.parametrize("cls", [transports.StefanMaxwell, transports.DustyGas])
def test_three_species_partials(cls):
    model = cls(**POROUS)
    blocks = model.flux_partials(T, GAS_3, C, GRAD_C)
    n = C.shape[0]
    for k in range(n):
        for name, x in (("concentrations", C), ("concentration_gradient", GRAD_C)):
            h = np.zeros_like(x)
            h[k] = 1e-6 * np.maximum(np.abs(x[k]), 1.0)

            def flux(x_new, name=name):
                args = {
                    "concentrations": C,
                    "concentration_gradient": GRAD_C,
                    name: x_new,
                }
                return model.flux(T, GAS_3, **args)

            numerical = _central(flux, x, h) / h[k]
            np.testing.assert_allclose(
                blocks[name][:, k], numerical, rtol=1e-6, atol=1e-12
            )
    h = 1e-3
    numerical = (
        model.flux(T + h, GAS_3, C, GRAD_C) - model.flux(T - h, GAS_3, C, GRAD_C)
    ) / (2 * h)
    np.testing.assert_allclose(blocks["temperature"], numerical, rtol=1e-6, atol=1e-14)


@pytest.mark.parametrize(
    "cls, base",
    [
        (transports.BinaryFick, base_transports.BinaryFick),
        (transports.StefanMaxwell, base_transports.StefanMaxwell),
        (transports.DustyGas, base_transports.DustyGas),
    ],
)
def test_flux_matches_base(cls, base):
    gas = properties.Mixture((species.H2, species.H2O))
    np.testing.assert_array_equal(
        cls(**POROUS).flux(T, gas, C[:2], GRAD_C[:2]),
        base(**POROUS).flux(T, gas, C[:2], GRAD_C[:2]),
    )


def test_binary_fick_broadcast_temperature():
    gas = properties.Mixture((species.H2, species.H2O))
    model = transports.BinaryFick(**POROUS)
    dT = model.flux_partials(T, gas, C[:2], GRAD_C[:2])["temperature"]
    h = 1e-3
    numerical = (
        model.flux(T + h, gas, C[:2], GRAD_C[:2])
        - model.flux(T - h, gas, C[:2], GRAD_C[:2])
    ) / (2 * h)
    np.testing.assert_allclose(dT, numerical, rtol=1e-6)


def test_no_transport_loss_has_no_flux_gradients():
    assert not isinstance(
        transports.NoTransportLoss(**POROUS), transports.FluxGradients
    )

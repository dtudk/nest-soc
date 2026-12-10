"""
Gradient test cases for the transport and conductivity classes in ``nest.grad.layers`` and ``nest.grad.transports``.

Merged into ``test_gradients.py``; lists of ``INSTANCES`` and ``CLASS_INPUTS``
extend the ones already there.
"""

import numpy as np

from nest import properties as base_properties
from nest.grad import kinetics, layers, properties, transports

species = properties.BasicSpecies
H2_H2O = properties.Mixture((species.H2, species.H2O))
O2 = properties.Mixture((species.O2,))
# Durability-example air electrode: O2-only gas, but 2-species (O2, N2) partial pressures.
AIR_O2 = dict(
    gas=O2,
    nu=[-0.5],
    n_e=2,
    alpha=0.65,
    beta=0.35,
    theta=1,
    E_act=1.496e5,
    p=[0.22],
    gamma=10.0,
)
POROUS = dict(dp=1e-6, epsilon=0.3, tau=3.0)

INSTANCES = {
    kinetics.Kinetic: [kinetics.Kinetic(**AIR_O2)],
    kinetics.ButlerVolmer: [kinetics.ButlerVolmer(**AIR_O2)],
    layers.Conductivity: [
        layers.Conductivity(sigma0=3.34e4, E_act=8.6e4, theta=-1),
        layers.Conductivity(sigma0=1.0e5, E_act=1.0e4, theta=0),
        layers.Conductivity(),  # sigma0 = inf: no resistance
    ],
    # PorousTransport is abstract: its shared gradients are checked on a concrete model
    transports.PorousTransport: [transports.NoTransportLoss(**POROUS)],
    transports.NoTransportLoss: [transports.NoTransportLoss(**POROUS)],
    transports.BinaryFick: [transports.BinaryFick(**POROUS)],
    transports.StefanMaxwell: [transports.StefanMaxwell(**POROUS)],
    # flux gradients of each resolved-model transport law
    transports.FluxGradients: [
        transports.BinaryFick(**POROUS),
        transports.StefanMaxwell(**POROUS),
        transports.DustyGas(**POROUS),
    ],
}

# One location: scalar T, 1-D flux and partial pressures (P is partial pressures for dP_dl
# and total pressures for D_eff).
_BINARY = {
    "T": 950.0,
    "P": np.array([4.0e4, 6.0e4]),
    "gas": H2_H2O,
    "mol_flux": np.array([-0.02, 0.02]),
    "delta": 1e-3,
}
# Resolved-model flux: one location, and three locations [mol/m^3], [mol/m^4].
_FLUX = {
    "temperature": 950.0,
    "gas": H2_H2O,
    "concentrations": np.array([11.4, 1.3]),
    "concentration_gradient": np.array([-500.0, 450.0]),
}
_FLUX_3 = {
    **_FLUX,
    "concentrations": np.array([[11.4, 9.0, 6.5], [1.3, 3.7, 6.2]]),
    "concentration_gradient": np.array(
        [[-500.0, -800.0, -300.0], [450.0, 820.0, 280.0]]
    ),
}

CLASS_INPUTS = {
    transports.PorousTransport: [
        {**_BINARY, "T": np.array([600.0, 950.0, 1400.0]), "specie": species.H2},
    ],
    transports.NoTransportLoss: [_BINARY],
    transports.BinaryFick: [
        _BINARY,
        # nest.properties gas (converted internally for the gradients)
        {
            **_BINARY,
            "gas": base_properties.Mixture(
                (base_properties.BasicSpecies.H2, base_properties.BasicSpecies.H2O)
            ),
        },
        # O2-only gas with (O2, N2) partial pressures: flux and D broadcast
        {
            **_BINARY,
            "P": np.array([2.0e4, 8.0e4]),
            "gas": O2,
            "mol_flux": np.array([-0.005]),
        },
    ],
    transports.StefanMaxwell: [
        _BINARY,
        # O2-only gas with (O2, N2) partial pressures: the closed form of a pure gas
        {
            **_BINARY,
            "P": np.array([2.0e4, 8.0e4]),
            "gas": O2,
            "mol_flux": np.array([-0.005]),
        },
    ],
    transports.FluxGradients: [
        _FLUX,
        _FLUX_3,
        {**_FLUX_3, "temperature": np.array([900.0, 950.0, 1000.0])},
    ],
}

# sigma = inf for sigma0 = inf: no finite differences (checked in test_grad_layers.py).
EXCLUDE = {"Conductivity.sigma[2]"}

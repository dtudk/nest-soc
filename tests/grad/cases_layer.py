"""
Gradient-check cases for ``nest.grad.layers.Layer`` (merged by ``test_gradients.py``).

The builders make the layers of the durability example from either the base
``nest`` classes or the ``nest.grad`` ones (``ns`` is :data:`GRAD` or :data:`BASE`),
so value tests can compare the two.
"""

from types import SimpleNamespace

import numpy as np

from nest import degradation as base_degradation
from nest import kinetics as base_kinetics
from nest import layers as base_layers
from nest import properties as base_properties
from nest import transports as base_transports
from nest.grad import degradation, kinetics, layers, properties, transports

GRAD = SimpleNamespace(
    degradation=degradation,
    kinetics=kinetics,
    layers=layers,
    properties=properties,
    transports=transports,
)
BASE = SimpleNamespace(
    degradation=base_degradation,
    kinetics=base_kinetics,
    layers=base_layers,
    properties=base_properties,
    transports=base_transports,
)

T = 700 + 273.15  # K
EV = 8.314510 / 8.617333262e-5  # J/mol per eV
# Degradation parameters from examples/durability.py.
NI_AGGLOMERATION = dict(
    psi_ed=0.4,
    psi_el=0.6,
    r0_ed=250e-9,
    r0_el=350e-9,
    epsilon=0.3,
    alpha=3.04e8,
    r_ed_max=500e-9,
)
CHROMIUM = dict(x_H2O=0.01, j0=4.27254e7, E_act=1.45 * EV)
OXIDATION = dict(k_mg=0.02361158401133492, E_ox=260_000)


def fuel_electrode(
    ns, fuel_species=("H2", "H2O"), transport="BinaryFick", degradation=True
):
    """Ni-YSZ fuel electrode of the durability example.

    Returns
    -------
    Layer
        fuel electrode built from the classes of ``ns``
    """
    species = ns.properties.BasicSpecies
    n_extra = len(fuel_species) - 2
    return ns.layers.Layer(
        delta=1000e-6 + 10e-6,
        kinetic=ns.kinetics.ButlerVolmer(
            ns.properties.Mixture(tuple(getattr(species, s) for s in fuel_species)),
            nu=np.array([-1, 1] + [0] * n_extra),
            n_e=2,
            alpha=0.59,
            beta=1 - 0.59,
            # per TPB length with Ni agglomeration (pol_deg is the TPB density), else per area
            gamma=1.82527e6 / 4.19e12 if degradation else 0.56 * 1.82527e6,
            p=np.array([-0.1, 0.33] + [0.0] * n_extra),
            theta=1,
            E_act=1.09 * EV,
        ),
        transport=getattr(ns.transports, transport)(dp=600e-9, epsilon=0.3, tau=2),
        degradation=(
            ns.degradation.NickelAgglomeration(**NI_AGGLOMERATION)
            if degradation
            else ns.degradation.NoDegradation()
        ),
    )


def air_electrode(ns, degradation=True):
    """LSCF-CGO air electrode with O2-only kinetics, as in the durability example.

    Returns
    -------
    Layer
        air electrode built from the classes of ``ns``
    """
    return ns.layers.Layer(
        delta=32e-6,
        kinetic=ns.kinetics.ButlerVolmer(
            ns.properties.Mixture((ns.properties.BasicSpecies.O2,)),
            alpha=0.65,
            beta=1 - 0.65,
            gamma=1.51556e8,
            nu=np.array([-0.5]),
            E_act=1.45 * EV,
            p=np.array([0.22]),
        ),
        transport=ns.transports.BinaryFick(dp=6e-7, epsilon=0.3, tau=2.8),
        degradation=(
            ns.degradation.ChromiumPoison(**CHROMIUM)
            if degradation
            else ns.degradation.NoDegradation()
        ),
    )


def electrolytes(ns):
    """YSZ electrolyte and oxidising chromium scale of the durability example.

    Returns
    -------
    tuple of Layer
        electrolyte-like layers built from the classes of ``ns``
    """
    return (
        ns.layers.Layer(
            delta=8e-6 - 1.5e-6,
            conductivity=ns.layers.Conductivity(sigma0=3.6e7, E_act=8e4),
        ),
        ns.layers.Layer(
            delta=0,
            conductivity=ns.layers.Conductivity(sigma0=45.8, E_act=33.3e3, theta=0),
            degradation=ns.degradation.InterconnectOxidation(**OXIDATION),
        ),
    )


INSTANCES = {
    layers.Layer: [
        fuel_electrode(GRAD),
        air_electrode(GRAD),  # O2-only kinetics, evaluated with (O2, N2) pressures
        electrolytes(GRAD)[1],  # Conductivity + InterconnectOxidation
        layers.Layer(
            delta=1e-5
        ),  # default sigma0 = inf: no resistance; no transport model
    ],
}

CLASS_INPUTS = {
    # pol_deg: Ni radius [μm] or Cr ratio; ohm_deg: oxide thickness squared [m^2]
    layers.Layer: [
        {"T": T, "Ps": np.array([6.0e4, 4.0e4]), "pol_deg": 0.3, "ohm_deg": 1e-11}
    ],
}

# asr also element-wise: one temperature and oxide thickness per element.
METHOD_INPUTS = {
    "Layer.asr": [
        {"T": T, "ohm_deg": 1e-11},
        {
            "T": np.array([950.0, 975.0, 1000.0]),
            "ohm_deg": np.array([1e-11, 2e-11, 3e-11]),
        },
    ],
}

# The oxide thickness squared [m^2] is small; use relative steps.
STEP_FLOOR = {"ohm_deg": 1e-20}

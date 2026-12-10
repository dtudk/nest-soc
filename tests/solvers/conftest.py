"""Shared cells and boundary conditions for the solver tests (small grids, fast)."""

import numpy as np
import pytest

from nest import degradation
from nest.boundary import BoundaryData
from nest.cell import Cell, ChannelGeometry
from nest.layers import BinaryFick, ButlerVolmer, Conductivity, DustyGas, Layer
from nest.properties import BasicSpecies, Mixture

FUEL = Mixture((BasicSpecies.H2, BasicSpecies.H2O))
AIR = Mixture((BasicSpecies.O2, BasicSpecies.N2))
CHANNEL = ChannelGeometry(length=0.04, width=0.03, height=1e-3)
AREA = 0.04 * 0.03
OXIDE_SIGMA = 50.0  # S/m, conductivity of the growing oxide layer
OXIDE_RATE = 1e-6  # m/h, growth rate of the oxide layer


class ConstantGrowth(degradation.Degradation):
    """Ohmic degradation: a layer that thickens at a constant rate [m/h]."""

    def __init__(self, rate=OXIDE_RATE):
        self.rate = rate
        self.m0 = 0.0
        self.pol_active = False
        self.ohm_active = True

    def material_dt(self, m, state, time, **kwargs):
        return self.rate

    def pol_deg(self, m, **kwargs):
        return 1

    def ohm_deg(self, m, **kwargs):
        return m


def _electrolyte(with_oxide=False):
    layers = [Layer(delta=10e-6, conductivity=Conductivity(sigma0=2.0, theta=0))]
    if with_oxide:
        layers.append(
            Layer(
                delta=0.0,
                conductivity=Conductivity(sigma0=OXIDE_SIGMA, theta=0),
                degradation=ConstantGrowth(),
            )
        )
    return tuple(layers)


def make_resolved_cell(sigma=3.0, with_oxide=False, elements=4):
    """
    Resolved cell: TPB kinetics, Dusty-Gas transport, finite ionic conductivity.

    Returns
    -------
    Cell
        Cell with channels and a fuel support.
    """
    transport = DustyGas(dp=600e-9, epsilon=0.35, tau=2.0)

    def electrode(gas, nu, n_e):
        return Layer(
            delta=20e-6,
            elements=2,
            transport=transport,
            kinetic=ButlerVolmer(
                gas=gas,
                nu=np.array(nu),
                n_e=n_e,
                alpha=0.5,
                beta=0.5,
                theta=0,
                exchange_current_prefactor=1e-2,
            ),
            conductivity=Conductivity(sigma0=sigma, theta=0),
            tpb_density=1e8,
            capacitance_volumetric=1e6,
        )

    return Cell(
        area=AREA,
        elements=elements,
        electrode_fuel=electrode(FUEL, [-1, 1], 2),
        electrolyte=_electrolyte(with_oxide),
        electrode_air=electrode(AIR, [-1, 0], 4),
        fuel_channel=CHANNEL,
        air_channel=CHANNEL,
        fuel_support=Layer(delta=200e-6, elements=2, transport=transport),
    )


def make_lumped_style_cell():
    """
    Electrodes defined as for the lumped model: area-based kinetics (gamma), no
    conductivity (infinite), no tpb_density, no capacitance.

    Returns
    -------
    Cell
        Cell with channels, without a fuel support.
    """

    def electrode(gas, nu, n_e):
        return Layer(
            delta=20e-6,
            elements=2,
            transport=BinaryFick(dp=600e-9, epsilon=0.35, tau=2.0),
            kinetic=ButlerVolmer(
                gas=gas,
                nu=np.array(nu),
                n_e=n_e,
                alpha=0.5,
                beta=0.5,
                theta=0,
                gamma=2e3,
            ),
        )

    return Cell(
        area=AREA,
        elements=4,
        electrode_fuel=electrode(FUEL, [-1, 1], 2),
        electrolyte=_electrolyte(),
        electrode_air=electrode(AIR, [-1, 0], 4),
        fuel_channel=CHANNEL,
        air_channel=CHANNEL,
    )


@pytest.fixture
def resolved_cell():
    return make_resolved_cell()


@pytest.fixture
def lumped_style_cell():
    return make_lumped_style_cell()


@pytest.fixture
def make_boundary():
    """
    Factory for fresh boundary conditions (solvers and tests may modify them).

    Returns
    -------
    Callable
        make(V, j) -> BoundaryData.
    """

    def _make(V=0.8, j=0.0):
        return BoundaryData(
            V=V, j=j, n_fuel=[2e-5, 3e-5], n_air=[1e-5, 4e-5], T=1000.0, P=1e5
        )

    return _make

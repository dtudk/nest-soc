"""
Regression: the steady-state solvers reproduce the deprecated lumped model.

The cells are those of examples/tutorials/2_degradation.ipynb. The reference
values come from the lumped solver (Cell.solve_for_voltage, Cell.solve_for_time), as
printed by the former lumped version of 2_degradation.ipynb (git history before the
notebooks were ported); Activity 2 was computed with the same lumped code. The
degradation run uses the Ni-YSZ microstructure, Crofer22 contact resistance and
percolation model of dev's feature/percolation (its lumped notebook outputs).

Each tolerance is the current difference between the two models, rounded up a
little, so that a change making the models diverge further fails the test.
"""

import numpy as np
import pytest

from nest import boundary, cell, degradation, layers, properties
from nest.solvers.steadystate import SteadyStateSolver
from nest.solvers.time_integrator import AsymptoticSolver

FUEL = properties.Mixture((properties.BasicSpecies.H2, properties.BasicSpecies.H2O))
AIR = properties.Mixture((properties.BasicSpecies.O2, properties.BasicSpecies.N2))
CHANNEL = cell.ChannelGeometry(length=0.04, width=0.04, height=1e-3)
L_TPB = 1e12  # m/m^3
T_END = 5000.0  # h

# Lumped model (former lumped 2_degradation.ipynb)
LUMPED_CURRENT = 6964.348359560108  # A/m^2, mean current at 0.7 V, no degradation
LUMPED_V_START = 0.6925613109364717  # V, 0.7 A/cm^2, beginning of life
LUMPED_V_END = 0.6127834812986134  # V, after 5000 h
LUMPED_LAZY_V_START = 0.6817402297881989  # V, Activity 2
LUMPED_LAZY_V_END = 0.6076400166789765  # V, Activity 2 after 5000 h


class DummyDegradation(degradation.Degradation):
    """Activity 2: the equivalent layer thickens at a constant rate."""

    def material_dt(self, m, state, time, **kwargs):
        return 5e-5

    def pol_deg(self, m, **kwargs):
        return 0

    def ohm_deg(self, m, **kwargs):
        return m


def make_conditions(V=0.7, j=0.7e4):
    n_fuel, n_air = 8.23e-05, 0.000345476
    return boundary.BoundaryData(
        V=V,
        j=j,
        n_fuel=[n_fuel * 0.94, n_fuel * 0.06],
        n_air=[n_air * 0.21, n_air * 0.79],
        T=700 + 273.15,
        P=1e5,
    )


def make_tutorial_cell(with_degradation: bool) -> cell.Cell:
    """
    Cell of 2_degradation.ipynb.

    Returns
    -------
    Cell
        The beginning-of-life cell, or the cell with Ni agglomeration, Cr poisoning,
        and interconnect oxidation.
    """
    gamma_fuel = 1.82527e6 / 4.19e12 if with_degradation else 1.82527e6
    fuel = layers.Layer(
        delta=10e-6,
        kinetic=layers.ButlerVolmer(
            FUEL,
            nu=np.array([-1, 1]),
            n_e=2,
            alpha=0.59,
            beta=1 - 0.59,
            exchange_current_prefactor=gamma_fuel / (L_TPB * 10e-6),
            p=np.array([-0.1, 0.33]),
            theta=1,
            E_act=1.09 / 8.617333262e-5 * 8.314510,
        ),
        transport=layers.BinaryFick(dp=600e-9, epsilon=0.3, tau=2),
        conductivity=layers.Conductivity(sigma0=np.inf, theta=0),
        tpb_density=L_TPB,
        capacitance_volumetric=1e6,
    )
    air = layers.Layer(
        delta=32e-6,
        kinetic=layers.ButlerVolmer(
            AIR,
            alpha=1 - 0.65,
            beta=0.65,
            exchange_current_prefactor=1.51556e8 / (L_TPB * 32e-6),
            nu=np.array([-0.5, 0.0]),
            E_act=1.45 / 8.617333262e-5 * 8.314510,
            p=np.array([0.22, 0.0]),
        ),
        transport=layers.BinaryFick(dp=6e-7, epsilon=0.3, tau=2.8),
        conductivity=layers.Conductivity(sigma0=np.inf, theta=0),
        tpb_density=L_TPB,
        capacitance_volumetric=1e6,
    )
    electrolyte = [
        layers.Layer(
            delta=8e-6 - 1.5e-6,
            conductivity=layers.Conductivity(sigma0=3.6e7, E_act=8e4),
        ),
        layers.Layer(
            delta=3e-6,
            conductivity=layers.Conductivity(
                sigma0=1715, E_act=8785 * 8.314510, theta=0
            ),
        ),
        layers.Layer(
            delta=5e-6 - 1.5e-6,
            conductivity=layers.Conductivity(
                sigma0=1.09e7, E_act=0.64 / 8.617333262e-5 * 8.314510
            ),
        ),
    ]
    if with_degradation:
        air.degradation = degradation.ChromiumPoison(
            x_H2O=0.01, j0=4.27254e7, E_act=1.45 / 8.617333262e-5 * 8.314510
        )
        fuel.degradation = degradation.NickelAgglomeration(
            psi_ed=0.285 / (0.493 + 0.285),
            psi_el=0.493 / (0.493 + 0.285),
            r0_ed=211e-9,
            r0_el=241e-9,
            epsilon=0.22,
            alpha=3.04e8,
            E_act=242e3,
            r_ed_max=500e-9,
        )
        # Crofer22 contact resistance, 0.2 Ohm*cm^2
        electrolyte.append(
            layers.Layer(
                delta=1, conductivity=layers.Conductivity(sigma0=1 / 0.2e-5, theta=0)
            )
        )
        electrolyte.append(
            layers.Layer(
                delta=0,
                conductivity=layers.Conductivity(sigma0=45.8, E_act=33.3e3, theta=0),
                degradation=degradation.InterconnectOxidation(
                    k_mg=0.02361, E_ox=260_000
                ),
            )
        )
    return cell.Cell(
        16e-4,
        fuel,
        tuple(electrolyte),
        air,
        fuel_channel=CHANNEL,
        air_channel=CHANNEL,
        fuel_support=layers.Layer(
            delta=1000e-6, transport=layers.BinaryFick(dp=600e-9, epsilon=0.3, tau=2)
        ),
    )


def make_lazy_cell() -> cell.Cell:
    """
    Activity 2 of 2_degradation.ipynb: equivalent ASR, dummy electrodes.

    Returns
    -------
    Cell
        Cell with a degrading equivalent layer.
    """
    equivalent_layer = layers.Layer(
        delta=1,
        conductivity=layers.Conductivity(sigma0=1e4 / 0.43, theta=0),
        degradation=DummyDegradation(),
    )
    equivalent_layer.degradation.ohm_active = True

    def dummy_electrode(gas, nu):
        return layers.Layer(
            delta=1e-5,
            kinetic=layers.ButlerVolmer(
                gas=gas, nu=nu, alpha=0.5, beta=0.5, theta=0, gamma=1e7
            ),
            transport=layers.BinaryFick(dp=1e-5, epsilon=0.5, tau=1),
        )

    return cell.Cell(
        area=16e-4,
        electrode_fuel=dummy_electrode(FUEL, np.array([-1, 1])),
        electrolyte=(equivalent_layer,),
        electrode_air=dummy_electrode(AIR, np.array([-0.5, 0])),
        fuel_channel=CHANNEL,
        air_channel=CHANNEL,
    )


@pytest.fixture(scope="module")
def degradation_run():
    return AsymptoticSolver().solve(
        make_tutorial_cell(with_degradation=True),
        make_conditions(),
        np.array([0.0, T_END]),
        "current",
    )


@pytest.fixture(scope="module")
def lazy_run():
    return AsymptoticSolver().solve(
        make_lazy_cell(), make_conditions(V=0.69), np.array([0.0, T_END]), "current"
    )


def test_beginning_of_life_current():
    """Notebook cell 1: mean current at 0.7 V (now +13.0 A/m^2)."""
    result = SteadyStateSolver().solve(
        make_tutorial_cell(with_degradation=False), make_conditions(), "voltage"
    )
    assert np.mean(result.current_density) == pytest.approx(LUMPED_CURRENT, abs=15.0)


def test_degradation_start_voltage(degradation_run):
    """Notebook cell 24: voltage at the beginning of the simulation (now +0.57 mV)."""
    assert degradation_run.voltage[0] == pytest.approx(LUMPED_V_START, abs=0.7e-3)


def test_degradation_end_voltage(degradation_run):
    """Notebook cell 24: voltage after 5000 h (now +4.0 mV)."""
    assert degradation_run.voltage[-1] == pytest.approx(LUMPED_V_END, abs=4.5e-3)


def test_lazy_model_voltages(lazy_run):
    """Activity 2: start and end voltages (now -1.2 mV) and the voltage loss (now
    equal to the lumped one within 0.1 mV)."""
    assert lazy_run.voltage[0] == pytest.approx(LUMPED_LAZY_V_START, abs=1.5e-3)
    assert lazy_run.voltage[-1] == pytest.approx(LUMPED_LAZY_V_END, abs=1.5e-3)
    loss = lazy_run.voltage[0] - lazy_run.voltage[-1]
    assert loss == pytest.approx(LUMPED_LAZY_V_START - LUMPED_LAZY_V_END, abs=0.1e-3)

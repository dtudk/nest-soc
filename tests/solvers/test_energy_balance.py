"""Tests for the energy balance of the resolved model (Cell(energy_balance=True))."""

import numpy as np
import pytest
from conftest import FUEL, make_resolved_cell
from test_tutorial_degradation import make_conditions, make_tutorial_cell

from nest import cell, degradation, layers
from nest.properties import BasicSpecies
from nest.solvers.frequency import ImpendanceSolver
from nest.solvers.steadystate import SteadyStateSolver
from nest.solvers.time_integrator import AsymptoticSolver, TransientSolver

T_INLET = 700 + 273.15  # K, as in make_conditions


def cooled_conditions(V, air_factor=10.0):
    """
    Tutorial conditions with more (cooling) air, for a moderate temperature rise.

    Returns
    -------
    BoundaryData
        Operating point with air_factor times the air flow.
    """
    conditions = make_conditions(V=V)
    conditions.n_air = conditions.n_air * air_factor
    return conditions


# Former lumped model (Cell.solve_for_voltage with energy_balance, layers as
# make_tutorial_cell(False)) at 0.75 V, per air_factor of cooled_conditions:
# temperature at the inlet and each element outlet [K], and mean current [A/m^2]
LUMPED_ENERGY_BALANCE = {
    10.0: (
        [
            973.15,
            978.2601526276999,
            983.4126260952553,
            988.6144090898272,
            993.8609761168942,
            999.1379483942525,
            1004.4205446438183,
            1009.6716793548961,
            1014.8387740230462,
            1019.8491799891955,
            1024.6040384014987,
        ],
        7030.558562630065,
    ),
    1.0: (
        [
            973.15,
            1015.9211982634021,
            1075.8799154625717,
            1162.5291545134278,
            1275.8130740742977,
            1364.8156593336416,
            1393.95187701673,
            1399.4519799693076,
            1400.3576962576828,
            1400.5031714659408,
            1400.5264929746634,
        ],
        7001.887945416025,
    ),
}


def resolved_cell_with_energy_balance() -> cell.Cell:
    """
    make_tutorial_cell(False) with the energy balance on.

    Returns
    -------
    Cell
        Resolved cell with energy_balance.
    """
    resolved = make_tutorial_cell(False)
    resolved.energy_balance = True
    return resolved


# --- Building blocks with a temperature per element ---------------------------------


@pytest.mark.parametrize(
    "species", [BasicSpecies.H2, BasicSpecies.H2O, BasicSpecies.O2, BasicSpecies.N2]
)
def test_nasa_properties_accept_temperature_arrays(species):
    # Points on both sides of the 1000 K boundary between the NASA ranges
    T = np.array([400.0, 999.0, 1000.0, 1001.0, 1200.0])
    for prop in (species.cp, species.h, species.gT):
        np.testing.assert_array_equal(prop(T), [prop(t) for t in T])


@pytest.mark.parametrize(
    "transport",
    [
        layers.DustyGas(dp=600e-9, epsilon=0.35, tau=2.0),
        layers.BinaryFick(dp=600e-9, epsilon=0.35, tau=2.0),
    ],
)
def test_transport_flux_per_element_temperature(transport):
    """A temperature per element (last axis) gives each element its own flux."""
    rng = np.random.default_rng(0)
    c = 5.0 + rng.random((2, 3, 4))  # (n_s, n_z, n_x)
    grad = rng.normal(size=c.shape) * 1e3
    T = np.array([950.0, 1000.0, 1050.0, 1100.0])
    flux = transport.flux(T, FUEL, c, grad)
    for k, T_k in enumerate(T):
        np.testing.assert_allclose(
            flux[..., k], transport.flux(T_k, FUEL, c[..., k], grad[..., k]), rtol=1e-12
        )


def test_without_energy_balance_the_profile_is_the_inlet(make_boundary):
    resolved = make_resolved_cell()
    boundary = make_boundary(V=0.8)
    state = SteadyStateSolver().solve(resolved, boundary).cell_state
    np.testing.assert_array_equal(
        resolved.temperature_profile(state, boundary),
        np.full(resolved.elements + 1, boundary.T),
    )


# --- Against the former lumped energy balance --------------------------------------


@pytest.mark.parametrize("air_factor", [10.0, 1.0])
def test_matches_lumped_energy_balance(air_factor):
    """
    Same temperature profile and current as the lumped model: a moderate rise
    (cooling air, ~50 K) and a strong one (~430 K, needs the heat continuation).
    """
    lumped_faces, lumped_current = LUMPED_ENERGY_BALANCE[air_factor]
    lumped_faces = np.asarray(lumped_faces)

    resolved = resolved_cell_with_energy_balance()
    conditions = cooled_conditions(V=0.75, air_factor=air_factor)
    result = SteadyStateSolver().solve(resolved, conditions, "voltage")
    faces = resolved.temperature_profile(result.cell_state, conditions)

    assert faces[-1] - T_INLET > 40.0  # the energy balance does heat the cell
    np.testing.assert_allclose(faces, lumped_faces, atol=2.0)
    assert faces[-1] == pytest.approx(lumped_faces[-1], abs=0.2)
    # Same current difference as the isothermal comparison (test_tutorial_degradation)
    assert np.mean(result.current_density) == pytest.approx(lumped_current, rel=3e-3)


def test_isothermal_and_heated_solves_keep_separate_jacobians():
    """The energy balance couples each element to the upstream ones: a solver that
    first solved the cell isothermally must not reuse that Jacobian pattern."""
    resolved = make_tutorial_cell(False)
    solver = SteadyStateSolver()
    solver.solve(resolved, cooled_conditions(V=0.75))
    resolved.energy_balance = True
    heated = solver.solve(resolved, cooled_conditions(V=0.75))
    keys = [key[-1] for key in solver._jacobians if key[0] == id(resolved)]
    assert sorted(keys) == [False, True]

    fresh = SteadyStateSolver().solve(
        resolved_cell_with_energy_balance(), cooled_conditions(V=0.75)
    )
    np.testing.assert_allclose(heated.current_density, fresh.current_density, rtol=1e-6)


def test_current_mode_warm_start_from_a_poor_voltage_guess():
    """
    Current mode with the energy balance iterates on the voltage from boundary.V;
    a guess far from the answer is reached in limited voltage steps.
    """
    resolved = resolved_cell_with_energy_balance()
    conditions = cooled_conditions(V=0.75)
    start = SteadyStateSolver().solve(resolved, conditions, "voltage")
    target = float(np.mean(start.current_density))

    conditions.j = target
    conditions.V = 0.95  # 200 mV off
    result = SteadyStateSolver().solve(
        resolved, conditions, "current", initial_state=start.cell_state
    )
    assert np.mean(result.current_density) == pytest.approx(target, rel=1e-6)
    assert result.voltage == pytest.approx(0.75, abs=1e-6)


def test_current_mode(make_boundary):
    resolved = resolved_cell_with_energy_balance()
    conditions = cooled_conditions(V=0.75)
    conditions.j = 5000.0
    result = SteadyStateSolver().solve(resolved, conditions, "current")
    assert np.mean(result.current_density) == pytest.approx(5000.0, rel=1e-6)

    # The voltage-mode solve at that voltage gives the same state
    conditions.V = result.voltage
    check = SteadyStateSolver().solve(resolved, conditions, "voltage")
    np.testing.assert_allclose(check.current_density, result.current_density, rtol=1e-6)


# --- Degradation at the local temperature -------------------------------------------


def oxide_cell() -> cell.Cell:
    """
    make_tutorial_cell(False) with interconnect oxidation and the energy balance.

    Returns
    -------
    Cell
        Resolved cell whose oxide scale grows faster where it is hotter.
    """
    base = resolved_cell_with_energy_balance()
    oxide = layers.Layer(
        delta=0,
        conductivity=layers.Conductivity(sigma0=45.8, E_act=33.3e3, theta=0),
        degradation=degradation.InterconnectOxidation(k_mg=0.02361, E_ox=260_000),
    )
    base.electrolyte = (*base.electrolyte, oxide)
    return base


def test_degradation_rates_follow_the_local_temperature():
    resolved = oxide_cell()
    conditions = cooled_conditions(V=0.75)
    y = resolved.initial_degradation()
    state = SteadyStateSolver().solve(resolved, conditions, degradation=y).cell_state
    rates = resolved.degradation_rate(state, conditions, y)[: resolved.elements]
    # Fuel-cell operation heats the gas along the channel: the oxide grows faster
    assert np.all(np.diff(rates) > 0)


def test_asymptotic_solver_with_energy_balance():
    resolved = oxide_cell()
    conditions = cooled_conditions(V=0.75)
    conditions.j = 5000.0
    result = AsymptoticSolver().solve(
        resolved, conditions, np.array([0.0, 500.0, 1000.0]), "current"
    )
    assert np.all(np.isfinite(result.voltage))
    assert np.all(np.diff(result.voltage) < 0)  # the oxide scale adds resistance


# --- Solvers without a thermal mass -------------------------------------------------


def test_transient_and_impedance_reject_energy_balance(make_boundary):
    resolved = make_resolved_cell()
    resolved.energy_balance = True
    boundary = make_boundary(V=0.8)
    with pytest.raises(ValueError, match="energy_balance"):
        TransientSolver().solve(resolved, boundary, np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="energy_balance"):
        ImpendanceSolver().solve(resolved, boundary, 1.0)

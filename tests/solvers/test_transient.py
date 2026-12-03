"""Tests for the transient solver (TransientSolver) and the time-dependent boundary."""

import numpy as np
import pytest
from conftest import make_resolved_cell

from nest.boundary import BoundaryData
from nest.solvers.frequency import ImpendanceSolver
from nest.solvers.steadystate import SteadyStateSolver
from nest.solvers.time_integrator import AsymptoticSolver, TransientSolver

T_END = 100.0  # s, long enough to settle after a step
STEP_AT = 1.0  # s


def _step_boundary(make_boundary, name, before, after):
    """
    Boundary with a piecewise-constant step of V or j at STEP_AT.

    Returns
    -------
    BoundaryData
        Boundary with the step in V or j.
    """
    boundary = make_boundary()
    boundary.time = np.array([0.0, STEP_AT])
    boundary.interpolation = "previous"
    setattr(boundary, name, np.array([before, after]))
    return boundary


# --- BoundaryData -------------------------------------------------------------------


def test_boundary_constant_load():
    boundary = BoundaryData(V=0.8, j=100.0)
    assert boundary.V_at(5.0) == 0.8
    assert boundary.j_at(-1.0) == 100.0
    assert boundary.breakpoints(0.0, 10.0).size == 0


def test_boundary_interpolation():
    time, V = np.array([0.0, 1.0, 2.0]), np.array([0.8, 0.9, 0.7])
    linear = BoundaryData(V=V, time=time)
    previous = BoundaryData(V=V, time=time, interpolation="previous")

    assert linear.V_at(0.5) == pytest.approx(0.85)
    assert previous.V_at(0.5) == pytest.approx(0.8)
    assert previous.V_at(1.0) == pytest.approx(0.9)  # the new value from the jump on
    # End values are held outside the time range
    assert linear.V_at(-1.0) == pytest.approx(0.8)
    assert previous.V_at(3.0) == pytest.approx(0.7)
    np.testing.assert_allclose(linear.breakpoints(0.0, 2.0), [1.0])
    np.testing.assert_allclose(linear.breakpoints(-1.0, 5.0), time)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"V": [0.8, 0.9]},  # array without time
        {"V": [0.8, 0.9], "time": [0.0, 1.0, 2.0]},  # wrong length
        {"V": [0.8, 0.9], "time": [1.0, 0.0]},  # not increasing
        {"interpolation": "cubic"},
    ],
)
def test_boundary_invalid_input_raises(kwargs):
    with pytest.raises(ValueError):
        BoundaryData(**kwargs)


# --- TransientSolver ----------------------------------------------------------------


def test_steady_state_stays_steady(resolved_cell, make_boundary):
    boundary = make_boundary(V=0.8)
    steady = SteadyStateSolver().solve(resolved_cell, boundary, "voltage")
    times = np.linspace(0.0, 10.0, 6)
    result = TransientSolver().solve(resolved_cell, boundary, times)

    assert result.solution.shape == (times.size, steady.cell_state.to_vector().size)
    assert result.current_density.shape == (times.size, resolved_cell.elements)
    np.testing.assert_allclose(result.time, times)
    np.testing.assert_allclose(result.voltage, 0.8)
    np.testing.assert_allclose(
        result.solution,
        np.tile(steady.cell_state.to_vector(), (times.size, 1)),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        result.current_density,
        np.tile(steady.current_density, (times.size, 1)),
        rtol=1e-5,
        atol=1e-3,
    )


def test_voltage_step_relaxes_to_new_steady_state(resolved_cell, make_boundary):
    boundary = _step_boundary(make_boundary, "V", 0.85, 0.80)
    times = np.array([0.0, STEP_AT, T_END])
    result = TransientSolver().solve(resolved_cell, boundary, times)

    expected = SteadyStateSolver().solve(resolved_cell, make_boundary(V=0.80))
    np.testing.assert_allclose(result.voltage, [0.85, 0.80, 0.80])
    np.testing.assert_allclose(
        result.solution[-1], expected.cell_state.to_vector(), rtol=1e-4, atol=1e-6
    )
    np.testing.assert_allclose(
        result.current_density[-1], expected.current_density, rtol=1e-4
    )


def test_current_step_relaxes_to_new_steady_state(resolved_cell, make_boundary):
    boundary = _step_boundary(make_boundary, "j", 1000.0, 2000.0)
    times = np.array([0.0, STEP_AT, T_END])
    result = TransientSolver().solve(resolved_cell, boundary, times, "current")

    expected = SteadyStateSolver().solve(
        resolved_cell, make_boundary(j=2000.0), "current"
    )
    np.testing.assert_allclose(
        result.current_density.mean(axis=1), [1000.0, 2000.0, 2000.0], rtol=1e-8
    )
    assert result.voltage[-1] == pytest.approx(expected.voltage, abs=1e-5)


def test_small_step_matches_dc_impedance(resolved_cell, make_boundary):
    """The settled current change of a small voltage step is the DC admittance."""
    dV = -1e-4
    boundary = _step_boundary(make_boundary, "V", 0.8, 0.8 + dV)
    result = TransientSolver().solve(resolved_cell, boundary, np.array([0.0, T_END]))
    dj = np.diff(result.current_density.mean(axis=1))[0]

    impedance = ImpendanceSolver().solve(resolved_cell, make_boundary(V=0.8), 1e-6)
    # Fuel-cell current is positive, so dj/dV = -1/Z (see ImpendanceSolver.solve)
    assert dj / dV == pytest.approx(-1 / impedance.real[0], rel=2e-3)


def test_frozen_degradation(make_boundary):
    """With the oxide grown by AsymptoticSolver, the transient settles to the
    degraded steady state, not to the beginning-of-life one."""
    cell = make_resolved_cell(with_oxide=True, elements=2)
    boundary = make_boundary(j=2000.0)
    aged = AsymptoticSolver().solve(cell, boundary, np.array([0.0, 1000.0]), "current")
    y = aged.solution[-1]

    result = TransientSolver().solve(
        cell,
        make_boundary(j=2000.0),
        np.array([0.0, T_END]),
        "current",
        degradation=y,
    )
    degraded = SteadyStateSolver().solve(
        cell, make_boundary(j=2000.0), "current", degradation=y
    )
    fresh = SteadyStateSolver().solve(cell, make_boundary(j=2000.0), "current")
    assert result.voltage[-1] == pytest.approx(degraded.voltage, abs=1e-6)
    assert result.voltage[-1] < fresh.voltage - 1e-3


def test_without_capacitance_raises(lumped_style_cell, make_boundary):
    with pytest.raises(ValueError, match="capacitance"):
        TransientSolver().solve(lumped_style_cell, make_boundary(), np.array([0, 1.0]))


def test_invalid_mode_raises(resolved_cell, make_boundary):
    with pytest.raises(ValueError, match="mode"):
        TransientSolver().solve(resolved_cell, make_boundary(), np.array([0, 1.0]), "x")

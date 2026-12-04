"""Tests for the steady-state solver (SteadyStateSolve)."""

import numpy as np
import pytest
from conftest import make_resolved_cell

from nest.cell import Cell
from nest.eis import Model, solve_steady  # ty: ignore[deprecated]
from nest.solvers.steadystate import SteadyStateSolver


def _ocv(cell, boundary):
    solver = SteadyStateSolver()
    return solver._open_circuit_voltage(solver.initial_state(cell, boundary))


def test_voltage_mode_converges(resolved_cell, make_boundary):
    solver = SteadyStateSolver()
    boundary = make_boundary()
    boundary.V = _ocv(resolved_cell, boundary) - 0.1
    result = solver.solve(resolved_cell, boundary, "voltage")

    assert result.residual <= 1e-4
    assert result.voltage == pytest.approx(boundary.V)
    assert result.current_density.shape == (resolved_cell.elements,)
    # All concentrations stay positive
    state = result.cell_state
    for field in state.unpack_states()[2:]:
        assert np.all(field > 0)


def test_open_circuit_gives_zero_current(resolved_cell, make_boundary):
    boundary = make_boundary()
    boundary.V = _ocv(resolved_cell, boundary)
    result = SteadyStateSolver().solve(resolved_cell, boundary, "voltage")

    assert np.max(np.abs(result.current_density)) < 1e-3


def test_current_sign_fuel_cell_and_electrolysis(resolved_cell, make_boundary):
    boundary = make_boundary()
    ocv = _ocv(resolved_cell, boundary)
    solver = SteadyStateSolver()

    boundary.V = ocv - 0.1
    fuel_cell = solver.solve(resolved_cell, boundary, "voltage")
    boundary.V = ocv + 0.1
    electrolysis = solver.solve(resolved_cell, boundary, "voltage")

    assert np.all(fuel_cell.current_density > 0)
    assert np.all(electrolysis.current_density < 0)


def test_current_mode_round_trip(resolved_cell, make_boundary):
    solver = SteadyStateSolver()
    boundary = make_boundary(j=2000.0)
    by_current = solver.solve(resolved_cell, boundary, "current")
    assert np.mean(by_current.current_density) == pytest.approx(2000.0, rel=1e-6)

    boundary.V = by_current.voltage
    by_voltage = solver.solve(resolved_cell, boundary, "voltage")
    assert np.mean(by_voltage.current_density) == pytest.approx(2000.0, rel=1e-5)
    np.testing.assert_allclose(
        by_voltage.cell_state.to_vector(), by_current.cell_state.to_vector(), rtol=1e-6
    )


def test_matches_eis_steady_solver(resolved_cell, make_boundary):
    """The EIS model solves the same equations with a different algorithm."""
    boundary = make_boundary()
    boundary.V = _ocv(resolved_cell, boundary) - 0.05
    result = SteadyStateSolver().solve(resolved_cell, boundary, "voltage")

    model = Model(resolved_cell, boundary, n_x=4, n_zf=2, n_za=2, n_zs=2)  # ty: ignore[deprecated]
    reference = solve_steady(model, boundary.V)  # ty: ignore[deprecated]

    np.testing.assert_allclose(result.cell_state.to_vector(), reference.x, rtol=1e-6)


def test_infinite_conductivity_matches_large_conductivity(make_boundary):
    boundary = make_boundary(j=2000.0)
    solver = SteadyStateSolver()
    large = solver.solve(make_resolved_cell(sigma=1e6), boundary, "current")
    infinite = solver.solve(make_resolved_cell(sigma=np.inf), boundary, "current")

    assert infinite.voltage == pytest.approx(large.voltage, abs=1e-5)
    np.testing.assert_allclose(
        infinite.current_density, large.current_density, rtol=1e-4
    )
    # One potential node per element across each electrode
    assert infinite.cell_state.fuel_electrode_potentials.shape == (1, 4)
    assert infinite.cell_state.air_electrode_potentials.shape == (1, 4)
    assert infinite.cell_state.to_vector().size < large.cell_state.to_vector().size


def test_lumped_style_layers(lumped_style_cell, make_boundary):
    """Electrodes defined as for the lumped model (gamma, no conductivity, no
    tpb_density, no capacitance) are solved directly."""
    boundary = make_boundary()
    ocv = _ocv(lumped_style_cell, boundary)
    boundary.V = ocv - 0.1
    result = SteadyStateSolver().solve(lumped_style_cell, boundary, "voltage")

    assert result.residual <= 1e-4
    assert np.all(result.current_density > 0)
    assert result.cell_state.fuel_electrode_potentials.shape == (1, 4)


def test_warm_start_needs_fewer_iterations(resolved_cell, make_boundary):
    solver = SteadyStateSolver()
    boundary = make_boundary()
    boundary.V = _ocv(resolved_cell, boundary) - 0.1
    cold = solver.solve(resolved_cell, boundary, "voltage")
    warm = solver.solve(
        resolved_cell, boundary, "voltage", initial_state=cold.cell_state
    )

    assert warm.iterations < cold.iterations
    assert warm.iterations <= 1


def test_degradation_changes_the_resistance(make_boundary):
    cell = make_resolved_cell(with_oxide=True)
    boundary = make_boundary()
    boundary.V = _ocv(cell, boundary) - 0.1
    solver = SteadyStateSolver()

    fresh = solver.solve(cell, boundary, "voltage")
    beginning = solver.solve(
        cell, boundary, "voltage", degradation=cell.initial_degradation()
    )
    # A 2 um oxide layer in every element
    aged_y = cell.initial_degradation()
    aged_y[: cell.elements] = 2e-6
    aged = solver.solve(cell, boundary, "voltage", degradation=aged_y)

    np.testing.assert_allclose(beginning.current_density, fresh.current_density)
    assert np.all(aged.current_density < fresh.current_density)


def test_invalid_mode_raises(resolved_cell, make_boundary):
    with pytest.raises(ValueError, match="mode"):
        SteadyStateSolver().solve(resolved_cell, make_boundary(), "power")


def test_missing_channels_raise(resolved_cell, make_boundary):
    cell = Cell(
        area=resolved_cell.area,
        electrode_fuel=resolved_cell.electrode_fuel,
        electrolyte=resolved_cell.electrolyte,
        electrode_air=resolved_cell.electrode_air,
    )
    with pytest.raises(ValueError, match="channel"):
        SteadyStateSolver().solve(cell, make_boundary(), "voltage")


def test_max_step_keeps_positive_unknowns_positive():
    z = np.array([1.0, 0.5, -2.0])
    step = np.array([-2.0, 0.1, -10.0])
    positive = np.array([True, True, False])

    alpha = SteadyStateSolver._max_step(z, step, positive)

    assert alpha == pytest.approx(0.99 * 0.5)
    assert np.all((z + alpha * step)[positive] > 0)
    assert SteadyStateSolver._max_step(z, step, None) == 1.0
    assert SteadyStateSolver._max_step(z, -step * 0 + 1.0, positive) == 1.0


def test_newton_solves_a_nonlinear_system():
    def residual(z):
        return np.array([z[0] ** 2 - 4.0, z[0] * z[1] - 6.0])

    z, max_residual, iterations = SteadyStateSolver(tol=1e-10)._newton(
        residual, np.array([1.0, 1.0])
    )

    np.testing.assert_allclose(z, [2.0, 3.0], rtol=1e-8)
    assert max_residual <= 1e-10
    assert iterations < 20

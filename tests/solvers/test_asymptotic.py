"""Tests for the quasi-steady degradation solver (AsymptoticSolver)."""

import numpy as np
import pytest
from conftest import OXIDE_RATE, OXIDE_SIGMA, make_resolved_cell

from nest.solvers.time_integrator import AsymptoticSolver

TIMES = np.linspace(0.0, 1000.0, 5)  # h


def test_without_degradation_the_voltage_is_constant(resolved_cell, make_boundary):
    boundary = make_boundary(j=2000.0)
    result = AsymptoticSolver().solve(resolved_cell, boundary, TIMES, "current")

    # Shapes and layout: no material variables, only the integrated power
    assert result.solution.shape == (TIMES.size, 1)
    assert result.voltage.shape == (TIMES.size,)
    assert result.current_density.shape == (TIMES.size, resolved_cell.elements)
    np.testing.assert_allclose(result.time, TIMES)

    np.testing.assert_allclose(result.voltage, result.voltage[0], rtol=1e-8)
    np.testing.assert_allclose(result.current_density.mean(axis=1), 2000.0, rtol=1e-6)
    # Energy [Wh/m^2] grows linearly: power density times time
    np.testing.assert_allclose(
        result.solution[:, -1], 2000.0 * result.voltage[0] * TIMES, rtol=1e-6
    )


def test_constant_oxide_growth(make_boundary):
    """An oxide layer growing at a constant rate: the material variable grows
    linearly, and the voltage drops by the added ohmic loss j * delta / sigma."""
    cell = make_resolved_cell(with_oxide=True, elements=2)  # coarse grid: fast
    boundary = make_boundary(j=2000.0)
    result = AsymptoticSolver().solve(cell, boundary, TIMES, "current")

    thickness = result.solution[:, : cell.elements]
    np.testing.assert_allclose(
        thickness, np.outer(TIMES, np.ones(cell.elements)) * OXIDE_RATE, rtol=1e-8
    )

    assert np.all(np.diff(result.voltage) < 0)
    expected_drop = 2000.0 * OXIDE_RATE * TIMES[-1] / OXIDE_SIGMA
    actual_drop = result.voltage[0] - result.voltage[-1]
    assert actual_drop == pytest.approx(expected_drop, rel=0.02)


def test_terminal_event_ends_the_result(make_boundary):
    """A terminal event stops the integration; the result holds only the output
    times reached, with every array the same length."""
    cell = make_resolved_cell(with_oxide=True, elements=2)
    threshold = OXIDE_RATE * 300.0  # oxide thickness reached at 300 h

    def thick_oxide(t, y):
        return np.mean(cell.degradation_by_layer(y)["electrolyte"][1]) - threshold

    thick_oxide.terminal = True  # ty: ignore[unresolved-attribute]
    result = AsymptoticSolver().solve(
        cell, make_boundary(j=2000.0), TIMES, "current", options={"events": thick_oxide}
    )

    np.testing.assert_allclose(result.time, TIMES[TIMES < 300.0])
    assert result.solution.shape[0] == result.time.size
    assert result.voltage.shape == result.time.shape
    assert result.current_density.shape == (result.time.size, cell.elements)
    assert np.all(np.isfinite(result.voltage))


def test_initial_degradation_layout():
    cell = make_resolved_cell(with_oxide=True)
    y0 = cell.initial_degradation()
    by_layer = cell.degradation_by_layer(y0)

    assert y0.shape == (cell.elements + 1,)  # one oxide value per element, then power
    assert by_layer["fuel"] is None and by_layer["air"] is None
    assert by_layer["electrolyte"][0] is None
    np.testing.assert_allclose(by_layer["electrolyte"][1], np.zeros(cell.elements))


def test_invalid_mode_raises(resolved_cell, make_boundary):
    with pytest.raises(ValueError, match="mode"):
        AsymptoticSolver().solve(resolved_cell, make_boundary(), TIMES, "power")

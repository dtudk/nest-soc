"""Tests for the transient solver (TransientSolver) and the time-dependent boundary."""

import numpy as np
import pytest
from conftest import make_resolved_cell

from nest.boundary import BoundaryData
from nest.solvers.frequency import ImpendanceSolver
from nest.solvers.steadystate import SteadyStateSolver
from nest.circuit import ExternalCircuit
from nest.solvers.time_integrator import AsymptoticSolver, TimeResult, TransientSolver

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


def test_linear_voltage_ramp(resolved_cell, make_boundary):
    """A linearly interpolated voltage is followed between its time points."""
    boundary = make_boundary()
    boundary.time = np.array([0.0, STEP_AT])
    boundary.V = np.array([0.85, 0.80])
    times = np.array([0.0, STEP_AT / 4, STEP_AT / 2, STEP_AT, T_END])
    result = TransientSolver().solve(resolved_cell, boundary, times)

    expected = SteadyStateSolver().solve(resolved_cell, make_boundary(V=0.80))
    np.testing.assert_allclose(result.voltage, [0.85, 0.8375, 0.825, 0.80, 0.80])
    # The current follows the falling voltage (fuel-cell current grows)
    assert np.all(np.diff(result.mean_current_density[:4]) > 0)
    np.testing.assert_allclose(
        result.current_density[-1], expected.current_density, rtol=1e-4
    )


def test_small_step_matches_dc_impedance(resolved_cell, make_boundary):
    """The settled current change of a small voltage step is the DC admittance."""
    dV = -1e-4
    boundary = _step_boundary(make_boundary, "V", 0.8, 0.8 + dV)
    result = TransientSolver().solve(resolved_cell, boundary, np.array([0.0, T_END]))
    dj = np.diff(result.current_density.mean(axis=1))[0]

    impedance = ImpendanceSolver().solve(resolved_cell, make_boundary(V=0.8), 1e-6)
    # Fuel-cell current is positive, so dj/dV = -1/Z (see ImpendanceSolver.solve)
    assert dj / dV == pytest.approx(-1 / impedance.real[0], rel=2e-3)


def test_frequency_solver_uses_frozen_degradation(make_boundary):
    cell = make_resolved_cell(with_oxide=True, elements=2)
    boundary = make_boundary(V=0.7)
    degradation = cell.initial_degradation()
    degradation[: cell.elements] = 2e-6
    solver = ImpendanceSolver()

    fresh = solver.solve(cell, boundary, 1.0)
    degraded = solver.solve(cell, boundary, 1.0, degradation=degradation)
    degraded_steady = SteadyStateSolver().solve(
        cell, boundary, degradation=degradation
    )

    np.testing.assert_allclose(degraded.current_density, degraded_steady.current_density)
    assert np.all(degraded.current_density < fresh.current_density)
    assert degraded.impedance[0].real > fresh.impedance[0].real


def test_small_interrupt_matches_impedance_spectrum(resolved_cell, make_boundary):
    """
    The impedance of a small current interrupt to open circuit is the small-signal
    impedance at open circuit, over the whole spectrum (3_eis.ipynb, section 6).
    """
    eps = 1e-3  # V above open circuit before the interrupt
    solver = SteadyStateSolver()
    ocv = solver._open_circuit_voltage(
        solver.initial_state(resolved_cell, make_boundary())
    )
    frequency = np.geomspace(1e-2, 1e5, 40)
    reference = (
        ImpendanceSolver()
        .solve(resolved_cell, make_boundary(V=ocv), frequency)
        .impedance
    )

    start = solver.solve(resolved_cell, make_boundary(V=ocv + eps), "voltage")
    # Dense output: the Fourier transform is of the piecewise-linear record
    times = np.r_[0.0, np.geomspace(1e-9, T_END, 3000)]
    result = TransientSolver(rtol=1e-9, atol=1e-11).solve(
        resolved_cell,
        make_boundary(j=0.0),
        times,
        "current",
        initial_state=start.cell_state,
    )
    Z = result.impedance(
        frequency,
        voltage_before=ocv + eps,
        current_before=float(start.current_density.mean()),
    )

    assert np.max(np.abs(Z - reference)) < 5e-4 * np.max(np.abs(reference))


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


# --- External circuit ---------------------------------------------------------------

CIRCUIT = ExternalCircuit(
    inductance=1e-7, wiring_resistance=5e-4, shunt_resistance=1.0, capacitance=1e-5
)


def test_circuit_interrupt_relaxes_to_open_circuit(resolved_cell, make_boundary):
    """The open switch charges until no current flows: the cell ends at j = 0."""
    j_before = 1000.0
    boundary = make_boundary(j=j_before)
    times = np.r_[0.0, np.geomspace(1e-9, T_END, 200)]
    result = TransientSolver().solve(
        resolved_cell, boundary, times, "current", circuit=CIRCUIT
    )
    steady = SteadyStateSolver().solve(resolved_cell, boundary, "current")
    open_circuit = SteadyStateSolver().solve(
        resolved_cell, make_boundary(j=0.0), "current"
    )
    circuit = result.circuit
    assert circuit is not None and result.capacitor_voltage is not None

    # Balanced at the start: no current change while the capacitor is uncharged
    assert circuit.source_voltage == pytest.approx(
        steady.voltage - CIRCUIT.resistance * j_before * resolved_cell.area
    )
    assert result.voltage[0] == pytest.approx(steady.voltage, abs=1e-6)
    assert result.mean_current_density[0] == pytest.approx(j_before)
    # At the end the current is zero and the capacitor holds the voltage difference
    assert result.mean_current_density[-1] == pytest.approx(0.0, abs=1e-3)
    assert result.voltage[-1] == pytest.approx(open_circuit.voltage, abs=1e-5)
    assert result.capacitor_voltage[-1] == pytest.approx(
        result.voltage[-1] - circuit.source_voltage, abs=1e-5
    )


def test_circuit_requires_current_mode(resolved_cell, make_boundary):
    with pytest.raises(ValueError, match="circuit"):
        TransientSolver().solve(
            resolved_cell, make_boundary(), np.array([0, 1.0]), circuit=CIRCUIT
        )


# --- TimeResult.impedance -----------------------------------------------------------


def _rc_interrupt(time, R0=0.1, R1=0.2, tau=1e-3, j_before=100.0):
    """
    Interrupt of a series R0 and parallel R1-C (time constant tau) at time 0.

    Returns
    -------
    TimeResult
        Voltage and current density of the interrupt, one channel element.
    """
    after = time >= 0
    current = np.where(after, 0.0, j_before)
    voltage = np.where(
        after, j_before * (R0 + R1 * -np.expm1(-np.maximum(time, 0) / tau)), 0.0
    )
    return TimeResult(
        voltage=voltage,
        current_density=current[:, None],
        cell_state=None,  # ty: ignore[invalid-argument-type]
        time=time,
        solution=np.empty((time.size, 0)),
    )


def test_impedance_of_an_rc_interrupt():
    R0, R1, tau = 0.1, 0.2, 1e-3
    time = np.r_[-1.0, 0.0, np.geomspace(1e-8, 1.0, 2000)]
    result = _rc_interrupt(time, R0, R1, tau)
    frequency = np.geomspace(1.0, 1e5, 30)
    expected = R0 + R1 / (1 + 2j * np.pi * frequency * tau)

    # The value before is the last output before the interrupt
    np.testing.assert_allclose(
        result.impedance(frequency, start=0.0), expected, rtol=1e-3
    )
    # Or given explicitly, with the record starting at the interrupt
    after = _rc_interrupt(time[1:], R0, R1, tau)
    Z = after.impedance(frequency, voltage_before=0.0, current_before=100.0)
    np.testing.assert_allclose(Z, expected, rtol=1e-3)
    assert result.impedance(10.0, start=0.0).shape == ()


def test_impedance_of_an_rc_voltage_step():
    """A voltage step gives the same impedance from the current relaxation."""
    R0, R1, tau, step = 0.1, 0.2, 1e-3, 0.01
    time = np.r_[0.0, np.geomspace(1e-9, 1.0, 4000)]
    effective_tau = tau * R0 / (R0 + R1)
    current = -step / (R0 + R1) * (1 + R1 / R0 * np.exp(-time / effective_tau))
    result = TimeResult(
        voltage=np.full(time.size, step),
        current_density=current[:, None],
        cell_state=None,  # ty: ignore[invalid-argument-type]
        time=time,
        solution=np.empty((time.size, 0)),
    )
    frequency = np.geomspace(1.0, 1e5, 30)

    Z = result.impedance(frequency, voltage_before=0.0, current_before=0.0)
    np.testing.assert_allclose(
        Z, R0 + R1 / (1 + 2j * np.pi * frequency * tau), rtol=1e-3
    )


def test_impedance_without_excitation_is_nan():
    time = np.linspace(0.0, 1.0, 5)
    result = _rc_interrupt(time, j_before=0.0)
    assert np.isnan(result.impedance(np.array([1.0, 10.0]))).all()

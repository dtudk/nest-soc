"""Validate the linearised impedance against independent model calculations."""

import numpy as np
import pytest

from nest.eis import (
    get_impedance,
    impedance,
    solve_steady,
    solve_transient,
    voltage_ramp,
)


@pytest.fixture
def operating_point(model):
    """Steady state 10 mV above the initial open-circuit estimate.

    Returns
    -------
    state, voltage : tuple of ndarray and float
        Steady state vector and its voltage [V].

    """
    voltage = model.voltage_for_current(model.initial_state()) + 0.01
    steady = solve_steady(model, voltage)
    return steady.x, voltage


def test_high_frequency_limit_is_ohmic(model, operating_point):
    # The states cannot follow, so only the ohmic path remains.
    state, voltage = operating_point
    z = get_impedance([1e12], model, state, initial_voltage=voltage)
    np.testing.assert_allclose(z.real, model.resistance, rtol=1e-6)
    assert abs(z.imag[0]) < 1e-6 * model.resistance


def test_zero_frequency_limit_is_steady_slope(model, operating_point):
    # Z(0) = -dV/dj from two neighbouring steady states.
    state, voltage = operating_point
    dv = 1e-4
    currents = [
        model.current_density(solve_steady(model, v, initial_state=state).x, v).mean()
        for v in (voltage - dv, voltage + dv)
    ]
    slope = -2 * dv / (currents[1] - currents[0])
    z = get_impedance([0.0], model, state, initial_voltage=voltage)
    np.testing.assert_allclose(z.real, slope, rtol=1e-6)
    assert abs(z.imag[0]) < 1e-9 * slope


def test_matches_small_voltage_step_transient(model, operating_point):
    # A 1 mV step is small enough for the transient spectrum to be linear.
    state, voltage = operating_point
    step = voltage_ramp(voltage, voltage - 1e-3, tau=1e-9)
    times = np.concatenate(([0.0], np.geomspace(1e-10, 10.0, 2000)))
    result = solve_transient(
        model,
        step,
        (0.0, times[-1]),
        initial_state=state,
        t_eval=times,
        rtol=1e-8,
        atol=1e-10,
    )
    applied = np.array([step(t) for t in result.t])
    current = np.array(
        [model.current_density(y, v).mean() for y, v in zip(result.y.T, applied)]
    )
    current_before = model.current_density(state, voltage).mean()

    frequencies = np.geomspace(1.0, 1e5, 30)
    with pytest.warns(DeprecationWarning):
        z_transient = impedance(
            result.t,
            applied,
            current,
            frequencies,
            voltage_before=voltage,
            current_before=current_before,
        )
    z = get_impedance(frequencies, model, state, initial_voltage=voltage)
    np.testing.assert_allclose(z, z_transient, rtol=1e-3)


def test_operating_point_from_current_density(model, operating_point):
    # initial_current_density gives the same operating voltage as initial_voltage.
    state, voltage = operating_point
    current = model.current_density(state, voltage).mean()
    frequencies = np.geomspace(0.1, 1e5, 5)
    np.testing.assert_allclose(
        get_impedance(frequencies, model, state, initial_current_density=current),
        get_impedance(frequencies, model, state, initial_voltage=voltage),
        rtol=1e-8,
    )


def test_scalar_frequency(model, operating_point):
    state, voltage = operating_point
    z = get_impedance(10.0, model, state, initial_voltage=voltage)
    assert z.shape == (1,)
    assert np.iscomplexobj(z)

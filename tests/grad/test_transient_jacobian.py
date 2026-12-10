"""Analytic Jacobian of the TransientSolver right-hand side (nest.grad.solvers)."""

import dataclasses

import numpy as np
import pytest
from test_cell_jacobian import boundary, degraded_cell, resolved_cell

from nest.circuit import ExternalCircuit
from nest.solvers import time_integrator
from nest.grad.solvers import SteadyStateSolver, TransientSolver

CIRCUIT = ExternalCircuit(
    inductance=1e-7, wiring_resistance=5e-4, shunt_resistance=1.0, capacitance=1e-5
)

CASES = {
    "resolved": lambda: resolved_cell(),
    "support": lambda: resolved_cell(support="coarse"),
    "degraded_support": lambda: degraded_cell(support="coarse"),
}


def _degradation(model):
    if model.count_pol_deg() + model.count_ohm_deg() == 0:
        return None
    y = model.initial_degradation()
    y[2 * model.elements : 3 * model.elements] = 2e-6  # oxide
    return y


def _rhs_arguments(model, mode, circuit):
    # rhs keyword arguments as TransientSolver.solve builds them, at a moved state
    y = _degradation(model)
    point = boundary(V=0.8, j=2000.0)
    steady = SteadyStateSolver(tol=1e-9)
    state = steady.solve(model, point, mode, degradation=y).cell_state
    y_scale, _ = steady._scales(model, point, state)
    x = state.to_vector()
    if circuit is not None:
        circuit = dataclasses.replace(circuit, source_voltage=0.5)
        x = np.r_[x, 2000.0 * model.area, 0.01]
        y_scale = np.r_[y_scale, 2000.0 * model.area, 0.1]
    rng = np.random.default_rng(4)
    z = x / y_scale * (1 + 0.01 * rng.standard_normal(x.size))
    kwargs = dict(
        cell=model,
        boundary=point,
        mode=mode,
        template=state,
        y_scale=y_scale,
        degradation=y,
        terms=model.frozen_terms(float(point.T), y),
        segment=(0.0, 10.0),
        circuit=circuit,
    )
    return z, kwargs


@pytest.mark.parametrize(
    ("mode", "circuit"),
    [("voltage", None), ("current", None), ("current", CIRCUIT)],
    ids=["voltage", "current", "circuit"],
)
@pytest.mark.parametrize("name", list(CASES))
def test_rhs_jacobian_matches_finite_differences(name, mode, circuit):
    model = CASES[name]()
    z, kwargs = _rhs_arguments(model, mode, circuit)
    solver = TransientSolver()
    analytic = solver.rhs_jacobian(1.0, z, **kwargs).toarray()
    columns = []
    for k in range(z.size):
        h = 1e-6 * max(abs(z[k]), 1e-3)
        e = np.zeros_like(z)
        e[k] = h
        columns.append(
            (solver.rhs(1.0, z + e, **kwargs) - solver.rhs(1.0, z - e, **kwargs))
            / (2 * h)
        )
    numerical = np.stack(columns, axis=1)
    row_scale = np.maximum(np.max(np.abs(numerical), axis=1, keepdims=True), 1e-300)
    error = np.abs(analytic - numerical) / row_scale
    error[np.max(np.abs(numerical), axis=1) < 1e-9 * np.max(np.abs(numerical))] = 0
    assert np.max(error) < 1e-6, f"max row-relative error {np.max(error):.2e}"


def _step(name, before, after, at=1.0):
    point = boundary(V=0.8, j=2000.0)
    point.time = np.array([0.0, at])
    point.interpolation = "previous"
    setattr(point, name, np.array([before, after]))
    return point


@pytest.mark.parametrize(
    ("mode", "name", "before", "after"),
    [("voltage", "V", 0.8, 0.75), ("current", "j", 2000.0, 1500.0)],
)
def test_step_response_matches_finite_difference_run(mode, name, before, after):
    model = resolved_cell(support="coarse")
    point = _step(name, before, after)
    times = np.r_[0.0, 1.0 + np.geomspace(1e-6, 10.0, 30)]
    analytic = TransientSolver(rtol=1e-8, atol=1e-11).solve(model, point, times, mode)
    numerical = TransientSolver(
        rtol=1e-8, atol=1e-11, jacobian="finite_difference"
    ).solve(model, point, times, mode)
    np.testing.assert_allclose(analytic.voltage, numerical.voltage, rtol=1e-6)
    np.testing.assert_allclose(
        analytic.current_density, numerical.current_density, rtol=1e-5, atol=1e-3
    )


def test_circuit_interrupt_matches_finite_difference_run():
    model = resolved_cell()
    point = boundary(j=1000.0)
    times = np.r_[0.0, np.geomspace(1e-9, 1.0, 60)]
    analytic = TransientSolver(rtol=1e-8, atol=1e-11).solve(
        model, point, times, "current", circuit=CIRCUIT
    )
    numerical = TransientSolver(
        rtol=1e-8, atol=1e-11, jacobian="finite_difference"
    ).solve(model, point, times, "current", circuit=CIRCUIT)
    np.testing.assert_allclose(analytic.voltage, numerical.voltage, rtol=1e-6)
    np.testing.assert_allclose(
        analytic.capacitor_voltage, numerical.capacitor_voltage, rtol=1e-5, atol=1e-9
    )


def test_analytic_jacobian_is_used_and_options_jac_wins():
    model = resolved_cell()
    point = _step("V", 0.8, 0.75)
    times = np.array([0.0, 1.0, 2.0])
    solver = TransientSolver()
    calls = []
    original = solver.rhs_jacobian
    solver.rhs_jacobian = lambda t, y, **kwargs: (
        calls.append(t) or original(t, y, **kwargs)
    )
    solver.solve(model, point, times)
    assert calls
    calls.clear()

    class Given(Exception):
        pass

    def jac(t, z):
        raise Given

    with pytest.raises(Given):  # the jac of options reaches solve_ivp
        solver.solve(model, point, times, options={"jac": jac})
    assert not calls


def test_base_cell_falls_back_with_warning():
    from nest.cell import Cell as BaseCell

    grad_model = resolved_cell()
    model = BaseCell(
        area=grad_model.area,
        elements=grad_model.elements,
        electrode_fuel=grad_model.electrode_fuel,
        electrolyte=grad_model.electrolyte,
        electrode_air=grad_model.electrode_air,
        fuel_channel=grad_model.fuel_channel,
        air_channel=grad_model.air_channel,
    )
    with pytest.warns(UserWarning, match="finite differences"):
        TransientSolver().solve(model, boundary(), np.array([0.0, 1.0]))


def test_invalid_jacobian_option_raises():
    with pytest.raises(ValueError):
        TransientSolver(jacobian="secant")


def test_is_a_transient_solver():
    assert isinstance(TransientSolver(), time_integrator.TransientSolver)

"""
Steady sensitivities of the resolved cell model (``nest.grad.solvers.SteadyLinearization``).

Tangent sensitivities are compared with central differences of converged re-solves,
and adjoint gradients with the tangent ones.
"""

import copy

import numpy as np
import pytest
from test_cell_jacobian import boundary, boundary_for, degraded_cell, resolved_cell

from nest.grad import boundary as grad_boundary
from nest.grad.solvers import SteadyStateSolver

# 1000 K is a breakpoint of the NASA polynomials
T = 1050.0
CASES = {
    "resolved": lambda: resolved_cell(),
    "support": lambda: resolved_cell(support="coarse"),
    "energy": lambda: _energy(resolved_cell(support="coarse")),
}


def _energy(model):
    model.energy_balance = True
    return model


def _solver():
    return SteadyStateSolver(tol=1e-11, xtol=1e-14, maxiter=100)


def _solve(model, point, mode, y=None, start=None):
    return _solver().solve(model, point, mode, initial_state=start, degradation=y)


def _outputs(result):
    return np.concatenate(
        (result.cell_state.to_vector(), [result.voltage], result.current_density)
    )


def _moved(point, name, index, step):
    moved = copy.deepcopy(point)
    value = getattr(moved, name)
    if np.ndim(value) == 0:
        setattr(moved, name, value + step)
    else:
        value = np.array(value, dtype=float)
        value[index] += step
        setattr(moved, name, value)
    return moved


def _assert_close(analytic, numerical, label, rtol=1e-4):
    # Each block (state, voltage, currents) relative to its largest entry
    scale = np.max(np.abs(numerical))
    error = np.max(np.abs(analytic - numerical)) / max(scale, 1e-300)
    assert error < rtol, f"{label}: relative error {error:.2e}"


@pytest.mark.parametrize("mode", ["voltage", "current"])
@pytest.mark.parametrize("case", list(CASES))
def test_boundary_sensitivity_matches_resolves(case, mode):
    model = CASES[case]()
    point = boundary_for(model, V=0.8, j=2000.0, T=T)
    result = _solve(model, point, mode)
    if mode == "current":
        point.V = result.voltage  # the voltage guess of the warm-started re-solves
    sensitivity = (
        SteadyStateSolver().linearize(model, point, result, mode).boundary_sensitivity()
    )
    names = grad_boundary.theta_slices(point)
    parameters = [
        ("V" if mode == "voltage" else "j", 0),
        ("n_fuel", 0),
        ("n_air", 1),
        ("T", 0),
        ("fuel_pressure", 0),
        ("air_pressure", 0),
    ]
    n_states = result.cell_state.to_vector().size
    for name, index in parameters:
        value = np.ravel(getattr(point, name))[index]
        # the currents barely move with the pressures: larger steps to clear the solver
        # tolerance; 3e-3 is the bottom of the error's V (roundoff below, truncation above)
        step = (3e-3 if name.endswith("pressure") else 1e-5) * abs(value)
        up = _solve(
            model, _moved(point, name, index, step), mode, start=result.cell_state
        )
        down = _solve(
            model, _moved(point, name, index, -step), mode, start=result.cell_state
        )
        numerical = (_outputs(up) - _outputs(down)) / (2 * step)
        column = names[name].start + index
        _assert_close(
            sensitivity.state[:, column], numerical[:n_states], f"{name} state"
        )
        if mode == "current":
            _assert_close(
                sensitivity.voltage[column], numerical[n_states], f"{name} voltage"
            )
        _assert_close(
            sensitivity.current_density[:, column],
            numerical[n_states + 1 :],
            f"{name} current",
        )
    # P does not enter the model (fuel_pressure and air_pressure do)
    assert not np.any(sensitivity["P"].state)


@pytest.mark.parametrize("mode", ["voltage", "current"])
def test_degradation_sensitivity_matches_resolves(mode):
    model = degraded_cell(support="coarse")
    y = model.initial_degradation()
    n_x = model.elements
    y[2 * n_x : 3 * n_x] = 2e-6  # oxide thickness [m]
    point = boundary(V=0.8, j=2000.0)
    result = _solve(model, point, mode, y)
    sensitivity = (
        SteadyStateSolver()
        .linearize(model, point, result, mode, y)
        .degradation_sensitivity()
    )
    n_states = result.cell_state.to_vector().size
    for column in (0, 2 * 1 + 1, 2 * n_x + 2):  # fuel pol_deg, air pol_deg, oxide
        step = 1e-5 * abs(y[column])
        e = np.zeros_like(y)
        e[column] = step
        up = _solve(model, point, mode, y + e, start=result.cell_state)
        down = _solve(model, point, mode, y - e, start=result.cell_state)
        numerical = (_outputs(up) - _outputs(down)) / (2 * step)
        _assert_close(
            sensitivity.state[:, column], numerical[:n_states], f"m[{column}] state"
        )
        _assert_close(
            sensitivity.current_density[:, column],
            numerical[n_states + 1 :],
            f"m[{column}] current",
        )
        if mode == "current":
            _assert_close(
                sensitivity.voltage[column], numerical[n_states], f"m[{column}] voltage"
            )
    assert not np.any(sensitivity.state[:, -1])  # integrated power


@pytest.mark.parametrize("energy_balance", [False, True])
@pytest.mark.parametrize("mode", ["voltage", "current"])
def test_adjoint_matches_tangent(mode, energy_balance):
    model = degraded_cell(support="coarse")
    model.energy_balance = energy_balance
    y = model.initial_degradation()
    y[2 * model.elements : 3 * model.elements] = 2e-6
    point = boundary_for(model, V=0.8, j=2000.0, T=T)
    result = _solve(model, point, mode, y)
    linear = SteadyStateSolver().linearize(model, point, result, mode, y)
    rng = np.random.default_rng(0)
    g_state = rng.standard_normal(result.cell_state.to_vector().size)
    g_current = rng.standard_normal(model.elements)
    g_voltage = 0.7

    gradients = linear.adjoint(
        state=g_state, voltage=g_voltage, current_density=g_current
    )
    for tangent, adjoint in (
        (linear.boundary_sensitivity(), gradients["theta"]),
        (linear.degradation_sensitivity(), gradients["degradation"]),
    ):
        expected = (
            g_state @ tangent.state
            + g_voltage * tangent.voltage
            + g_current @ tangent.current_density
        )
        np.testing.assert_allclose(
            adjoint, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected))
        )


def test_mean_current_gradient_voltage_mode():
    # d(mean j)/dV by adjoint equals the tangent: the polarization slope
    model = resolved_cell()
    point = boundary(V=0.8, T=T)
    result = _solve(model, point, "voltage")
    linear = SteadyStateSolver().linearize(model, point, result, "voltage")
    weights = np.full(model.elements, 1 / model.elements)
    slope = linear.adjoint(current_density=weights)["theta"][0]
    assert slope == pytest.approx(
        linear.boundary_sensitivity()["V"].mean_current_density[0], rel=1e-10
    )
    assert slope < 0  # more voltage, less fuel-cell current


def test_time_varying_load_is_rejected():
    model = resolved_cell()
    point = boundary(T=T)
    result = _solve(model, point, "voltage")
    point.time = np.array([0.0, 1.0])
    with pytest.raises(NotImplementedError):
        SteadyStateSolver().linearize(model, point, result, "voltage")

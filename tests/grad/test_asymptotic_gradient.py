"""
Adjoint gradients of the quasi-steady degradation solve (``nest.grad.solvers.AsymptoticSolver``).

The reduced Jacobians are compared with central differences of the rates, and the
adjoint gradients with central differences of whole forward runs (marked slow).
"""

import copy

import numpy as np
import pytest
from test_cell_jacobian import CHROMIUM, NI_AGGLOMERATION, boundary, resolved_cell

from nest.grad import boundary as grad_boundary
from nest.grad import degradation
from nest.grad.solvers import AsymptoticSolver, SteadyStateSolver, VoltageLimit

T = 1050.0  # away from the 1000 K breakpoint of the NASA polynomials
HOURS = 100.0
slow = pytest.mark.slow


def aged_cell(r_ed_max=500e-9):
    # Ni agglomeration, Cr poisoning and oxidation on a two-element cell
    model = resolved_cell(
        with_oxide=True,
        elements=2,
        degradation_fuel=degradation.NickelAgglomeration(
            **{**NI_AGGLOMERATION, "r_ed_max": r_ed_max}
        ),
        degradation_air=degradation.ChromiumPoison(**CHROMIUM),
    )
    # NickelAgglomeration.pol_deg is a TPB length (~3e11 1/m^2) used as an
    # exchange-current factor: start the fuel electrode at its nominal j0
    y0 = model.initial_degradation()
    model.electrode_fuel.kinetic.exchange_current_prefactor /= float(
        model.frozen_terms(T, y0).pol_factor_fuel[0]
    )
    return model


def operating_point():
    return boundary(V=0.8, j=1500.0, T=T)


def _solver(rtol=1e-8):
    return AsymptoticSolver(
        SteadyStateSolver(tol=1e-11, xtol=1e-14), method="RK45", rtol=rtol, atol=1e-16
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


@pytest.mark.parametrize("energy_balance", [False, True])
@pytest.mark.parametrize("mode", ["current", "voltage"])
def test_reduced_jacobians_match_finite_differences(mode, energy_balance):
    model = aged_cell()
    model.energy_balance = energy_balance
    point = operating_point()
    if energy_balance:
        point.n_air = 20 * np.asarray(point.n_air)  # the air carries the heat away
    if mode == "voltage":
        point.V = 0.3
    solver = _solver()
    y = model.initial_degradation()
    n_x = model.elements
    y[0 : 2 * n_x : 2] = 0.28
    y[1 : 2 * n_x : 2] = 0.85
    y[2 * n_x : 3 * n_x] = 2e-13
    y[-1] = 1e4
    f, J_y, J_theta = solver.reduced_jacobians(model, point, mode, y, 50.0)

    def rate(m, moved=point):
        return solver.rhs(50.0, m, cell=model, boundary=moved, mode=mode)

    np.testing.assert_allclose(f, rate(y), rtol=1e-8)
    for k in range(y.size):
        h = 1e-5 * max(abs(y[k]), 1e-12)
        e = np.zeros_like(y)
        e[k] = h
        numerical = (rate(y + e) - rate(y - e)) / (2 * h)
        # floor: a relative change of 1e-7 in a rate per relative change of the variable
        floor = 1e-7 * np.abs(f) / max(abs(y[k]), 1e-12)
        assert np.all(
            np.abs(J_y[:, k] - numerical) <= 1e-4 * np.abs(numerical) + floor
        ), f"y[{k}]"
    names = grad_boundary.theta_slices(point)
    for name, index in (
        ("V" if mode == "voltage" else "j", 0),
        ("n_fuel", 1),
        ("n_air", 0),
        ("T", 0),
        ("P", 0),
        ("air_pressure", 0),
    ):
        value = np.ravel(getattr(point, name))[index]
        # pressures and flows: larger steps, past the noise of the steady re-solves
        h = (1e-3 if "pressure" in name or name.startswith("n_") else 1e-5) * abs(value)
        numerical = (
            rate(y, _moved(point, name, index, h))
            - rate(y, _moved(point, name, index, -h))
        ) / (2 * h)
        column = J_theta[:, names[name].start + index]
        floor = 1e-7 * np.abs(f) / abs(value)
        assert np.all(np.abs(column - numerical) <= 1e-4 * np.abs(numerical) + floor), (
            name
        )


def _final_power(model, point, mode, hours=HOURS, rtol=1e-8):
    return (
        _solver(rtol)
        .solve(model, point, np.array([0.0, hours]), mode=mode)
        .solution[-1, -1]
    )


@slow
@pytest.mark.parametrize(
    ("mode", "energy_balance"),
    [("current", False), ("voltage", False), ("current", True)],
)
def test_power_gradient_matches_forward_runs(mode, energy_balance):
    model = aged_cell()
    model.energy_balance = energy_balance
    point = operating_point()
    if energy_balance:
        point.n_air = 20 * np.asarray(point.n_air)  # the air carries the heat away
    if mode == "voltage":
        point.V = 0.3
    gradient = _solver(rtol=1e-7).gradient(model, point, HOURS, mode=mode)
    assert gradient["event"] is None and gradient["time"] == HOURS
    parameters = [("j" if mode == "current" else "V", 0), ("T", 0)]
    if mode == "current":
        parameters += [("n_fuel", 0), ("P", 0)]
    if energy_balance:
        parameters += [("n_air", 1)]
    for name, index in parameters:
        value = np.ravel(getattr(point, name))[index]
        h = 1e-4 * abs(value)
        numerical = (
            _final_power(model, _moved(point, name, index, h), mode)
            - _final_power(model, _moved(point, name, index, -h), mode)
        ) / (2 * h)
        analytic = gradient["theta"][gradient["names"][name].start + index]
        assert analytic == pytest.approx(numerical, rel=2e-4), name


@slow
def test_saturated_agglomeration_gradient():
    # r_ed_max close to the start: the Ni radius reaches it within the run and stops
    model = aged_cell(r_ed_max=265e-9)
    point = operating_point()
    solver = _solver(rtol=1e-8)  # the kink at r_ed_max needs the tighter tolerance
    sol = solver._forward(model, point, "current", HOURS, None)
    assert solver._saturations(model, sol), "the radius should reach r_ed_max"
    gradient = solver.gradient(model, point, HOURS)
    for name in ("j",):
        value = getattr(point, name)
        h = 1e-4 * abs(value)
        # forward runs step across the kink: the reference needs a tight tolerance
        numerical = (
            _final_power(model, _moved(point, name, 0, h), "current", rtol=1e-9)
            - _final_power(model, _moved(point, name, 0, -h), "current", rtol=1e-9)
        ) / (2 * h)
        analytic = gradient["theta"][gradient["names"][name].start]
        assert analytic == pytest.approx(numerical, rel=1e-3), name


@slow
def test_lifetime_to_voltage_limit():
    # Time until the voltage falls to 0.29 V at constant current, and its gradient
    model = aged_cell()
    point = operating_point()

    def lifetime(moved):
        solver = _solver()
        event = VoltageLimit(solver, model, moved, 0.29)
        return solver._forward(model, moved, "current", HOURS, {"events": event}).t[-1]

    solver = _solver(rtol=1e-7)
    event = VoltageLimit(solver, model, point, 0.29)
    gradient = solver.gradient(
        model,
        point,
        HOURS,
        objective_grad=lambda y: np.zeros_like(y),
        objective_time_grad=1.0,
        options={"events": event},
    )
    assert gradient["event"] == 0 and gradient["time"] < HOURS
    assert gradient["time"] == pytest.approx(lifetime(point), rel=1e-6)
    for name in ("j", "T"):
        value = getattr(point, name)
        h = (1e-3 if "pressure" in name else 1e-4) * abs(value)
        numerical = (
            lifetime(_moved(point, name, 0, h)) - lifetime(_moved(point, name, 0, -h))
        ) / (2 * h)
        analytic = gradient["theta"][gradient["names"][name].start]
        assert analytic == pytest.approx(
            numerical, rel=1e-3, abs=1e-6 * gradient["time"] / abs(value)
        ), name


def test_gradient_needs_grad_steady_solver():
    from nest.solvers.steadystate import SteadyStateSolver as BaseSolver

    with pytest.raises(TypeError, match="nest.grad"):
        AsymptoticSolver(BaseSolver())

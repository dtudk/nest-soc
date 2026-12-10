"""
Analytical Jacobian of the resolved cell model (``nest.grad.cell``, ``nest.grad.solvers``).

The Jacobian of the scaled steady equations is compared with central differences of
the same residual at a point that is not a solution, and the steady solves with the
analytical and the finite-difference Jacobian are compared.
"""

import copy

import numpy as np
import pytest

from nest.boundary import BoundaryData
from nest.cell import ChannelGeometry
from nest.grad import cell, degradation, kinetics, layers, properties, transports
from nest.grad.solvers import AnalyticJacobian, SteadyStateSolver
from nest.solvers.steadystate import _VOLTAGE_SCALE, _SteadyProblem

species = properties.BasicSpecies
FUEL = properties.Mixture((species.H2, species.H2O))
AIR = properties.Mixture((species.O2, species.N2))
CHANNEL = ChannelGeometry(length=0.04, width=0.03, height=1e-3)
AREA = 0.04 * 0.03
OXIDATION = dict(k_mg=0.02361158401133492, E_ox=260_000)
CHROMIUM = dict(x_H2O=0.01, j0=4.27254e7, E_act=1.45 / 8.617333262e-5 * 8.314510)


def _electrolyte(with_oxide=False):
    electrolyte = [
        layers.Layer(delta=10e-6, conductivity=layers.Conductivity(sigma0=2.0, theta=0))
    ]
    if with_oxide:
        electrolyte.append(
            layers.Layer(
                delta=0.0,
                conductivity=layers.Conductivity(sigma0=45.8, E_act=33.3e3, theta=0),
                degradation=degradation.InterconnectOxidation(**OXIDATION),
            )
        )
    return tuple(electrolyte)


SUPPORTS = {
    # same transport law and parameters as the electrodes: one gradient across the interface
    "same": lambda: transports.DustyGas(dp=600e-9, epsilon=0.35, tau=2.0),
    # different materials: half-cell resistances in series
    "coarse": lambda: transports.DustyGas(dp=2e-6, epsilon=0.45, tau=3.0),
    "fick": lambda: transports.BinaryFick(dp=2e-6, epsilon=0.45, tau=3.0),
}


def resolved_cell(
    sigma=3.0,
    transport="DustyGas",
    with_oxide=False,
    elements=4,
    support=None,
    degradation_fuel=None,
    degradation_air=None,
):
    # TPB kinetics, finite ionic conductivity (sigma = inf: one potential node)

    def electrode(gas, nu, n_e, model):
        extra = {} if model is None else {"degradation": model}
        return layers.Layer(
            **extra,
            delta=20e-6,
            elements=2,
            transport=getattr(transports, transport)(dp=600e-9, epsilon=0.35, tau=2.0),
            kinetic=kinetics.ButlerVolmer(
                gas=gas,
                nu=np.array(nu),
                n_e=n_e,
                alpha=0.5,
                beta=0.5,
                theta=0,
                exchange_current_prefactor=1e-2,
            ),
            conductivity=layers.Conductivity(sigma0=sigma, theta=0),
            tpb_density=1e8,
            capacitance_volumetric=1e6,
        )

    return cell.Cell(
        area=AREA,
        elements=elements,
        electrode_fuel=electrode(FUEL, [-1, 1], 2, degradation_fuel),
        electrolyte=_electrolyte(with_oxide),
        electrode_air=electrode(AIR, [-1, 0], 4, degradation_air),
        fuel_channel=CHANNEL,
        air_channel=CHANNEL,
        fuel_support=None
        if support is None
        else layers.Layer(delta=200e-6, elements=2, transport=SUPPORTS[support]()),
    )


def degraded_cell(support=None):
    # pol_deg on both electrodes, ohm_deg in the electrolyte. (NickelAgglomeration gives
    # an exchange-current factor of ~1e11, which leaves central differences no digits.)
    return resolved_cell(
        with_oxide=True,
        support=support,
        degradation_fuel=degradation.ChromiumPoison(**CHROMIUM),
        degradation_air=degradation.ChromiumPoison(**CHROMIUM),
    )


def lumped_style_cell():
    # Area-based kinetics, infinite conductivity, binary Fick transport

    def electrode(gas, nu, n_e):
        return layers.Layer(
            delta=20e-6,
            elements=2,
            transport=transports.BinaryFick(dp=600e-9, epsilon=0.35, tau=2.0),
            kinetic=kinetics.ButlerVolmer(
                gas=gas,
                nu=np.array(nu),
                n_e=n_e,
                alpha=0.5,
                beta=0.5,
                theta=0,
                gamma=2e3,
            ),
        )

    return cell.Cell(
        area=AREA,
        elements=4,
        electrode_fuel=electrode(FUEL, [-1, 1], 2),
        electrolyte=_electrolyte(),
        electrode_air=electrode(AIR, [-1, 0], 4),
        fuel_channel=CHANNEL,
        air_channel=CHANNEL,
    )


def boundary(V=0.8, j=2000.0, T=1000.0, air_scale=1.0):
    n_air = [1e-5 * air_scale, 4e-5 * air_scale]
    return BoundaryData(V=V, j=j, n_fuel=[2e-5, 3e-5], n_air=n_air, T=T, P=1e5)


def boundary_for(model, **kwargs):
    # With the energy balance, 20 times the air carries the heat away (else a few
    # hundred kelvin of temperature rise, past the NASA polynomial range)
    return boundary(air_scale=20.0 if model.energy_balance else 1.0, **kwargs)


CELLS = {
    "resolved": resolved_cell,
    "stefan_maxwell": lambda: resolved_cell(transport="StefanMaxwell"),
    "binary_fick": lambda: resolved_cell(transport="BinaryFick"),
    "infinite_sigma": lambda: resolved_cell(sigma=np.inf),
    "lumped_style": lumped_style_cell,
    "oxide": lambda: resolved_cell(with_oxide=True),
    "support_same": lambda: resolved_cell(support="same"),
    "support_coarse": lambda: resolved_cell(support="coarse"),
    "support_fick": lambda: resolved_cell(support="fick"),
    "degraded_support": lambda: degraded_cell(support="coarse"),
    "energy": lambda: _with_energy_balance(resolved_cell()),
    "energy_degraded_support": lambda: _with_energy_balance(
        degraded_cell(support="coarse")
    ),
    "energy_lumped_style": lambda: _with_energy_balance(lumped_style_cell()),
}


def _with_energy_balance(model):
    model.energy_balance = True
    return model


def _degradation(model):
    # Beginning-of-life values moved a little, so no variable sits at a special value
    if model.count_pol_deg() + model.count_ohm_deg() == 0:
        return None
    y = model.initial_degradation()
    n = model.elements * (model.count_pol_deg() + model.count_ohm_deg())
    rng = np.random.default_rng(2)
    y[:n] = np.where(y[:n] == 0, 1e-6, y[:n] * (1 + 0.05 * rng.random(n)))
    return y


def _problem(model, mode, degradation_y=None):
    # Scaled steady equations at the solver's starting state, as SteadyStateSolver.solve
    solver = SteadyStateSolver()
    point = boundary_for(model)
    template = solver.initial_state(model, point, current_density=float(point.j))
    if model.energy_balance:
        # Near a solution: from the starting guess the profile runs into the 3000 K clip
        result = solver.solve(model, point, "current", degradation=degradation_y)
        template, point.V = result.cell_state, result.voltage
    y_scale, residual_scale = solver._scales(model, point, template)
    problem = _SteadyProblem(
        cell=model,
        boundary=point,
        mode=mode,
        degradation=degradation_y,
        template=template,
        y_scale=y_scale,
        residual_scale=residual_scale,
        terms=model.frozen_terms(float(point.T), degradation_y),
    )
    z = template.to_vector() / y_scale
    if mode == "current":
        z = np.append(z, point.V / _VOLTAGE_SCALE)
    # away from the starting guess, so no term is at a special value
    rng = np.random.default_rng(1)
    z = z * (
        1 + (0.002 if model.energy_balance else 0.02) * rng.standard_normal(z.size)
    )
    return problem, z


def _central_jacobian(residual, z):
    columns = []
    for i in range(z.size):
        h = 1e-6 * max(1.0, abs(z[i]))
        step = np.zeros_like(z)
        step[i] = h
        columns.append((residual(z + step) - residual(z - step)) / (2 * h))
    return np.stack(columns, axis=1)


@pytest.mark.parametrize("mode", ["voltage", "current"])
@pytest.mark.parametrize("name", list(CELLS))
def test_jacobian_matches_finite_differences(name, mode):
    model = CELLS[name]()
    problem, z = _problem(model, mode, _degradation(model))
    analytic = AnalyticJacobian(problem)(None, z, None).toarray()
    numerical = _central_jacobian(problem.residual, z)
    # Row-wise relative error: the scaled residuals of different balances differ in size
    row_scale = np.maximum(np.max(np.abs(numerical), axis=1, keepdims=True), 1e-12)
    error = np.max(np.abs(analytic - numerical) / row_scale)
    assert error < 1e-6, f"max row-relative error {error:.2e}"


@pytest.mark.parametrize("mode", ["voltage", "current"])
@pytest.mark.parametrize(
    "name", ["resolved", "lumped_style", "support_coarse", "energy"]
)
def test_steady_solve_matches_finite_difference_solve(name, mode):
    point = boundary_for(CELLS[name](), V=0.8, j=2000.0)
    analytic = SteadyStateSolver(tol=1e-9).solve(CELLS[name](), point, mode)
    numerical = SteadyStateSolver(tol=1e-9, jacobian="finite_difference").solve(
        CELLS[name](), point, mode
    )
    np.testing.assert_allclose(analytic.voltage, numerical.voltage, rtol=1e-8)
    np.testing.assert_allclose(
        analytic.current_density, numerical.current_density, rtol=1e-6
    )
    # both may stop at the roundoff floor (Newton step below xtol) just above tol
    assert analytic.residual <= max(10 * numerical.residual, 1e-6)


# 1000 K is a breakpoint of the NASA polynomials: temperature differences are taken at 1050 K
PARAMETER_T = 1050.0


def _state(model, point, y):
    # Starting state of the solver, moved a little away from it
    template = SteadyStateSolver().initial_state(
        model, point, current_density=float(point.j)
    )
    vector = template.to_vector()
    rng = np.random.default_rng(3)
    return template.from_vector(vector * (1 + 0.02 * rng.standard_normal(vector.size)))


def _f_and_j(model, state, point, y):
    f = model._voltage_state_derivative(state, point, y).to_vector()
    return np.concatenate((f, model.local_current(state, point, y)))


def _check_columns(analytic, function, x0, steps):
    # Central differences of function along each entry of x0, row-relative error
    numerical = np.stack(
        [
            (
                function(x0 + np.eye(x0.size)[k] * h)
                - function(x0 - np.eye(x0.size)[k] * h)
            )
            / (2 * h)
            for k, h in enumerate(steps)
        ],
        axis=1,
    )
    row_scale = np.maximum(np.max(np.abs(numerical), axis=1, keepdims=True), 1e-300)
    error = np.abs(analytic - numerical) / row_scale
    # rows that are zero up to roundoff in both
    error[np.max(np.abs(numerical), axis=1) < 1e-9 * np.max(np.abs(numerical))] = 0
    return np.max(error)


@pytest.mark.parametrize(
    "name",
    [
        "resolved",
        "infinite_sigma",
        "lumped_style",
        "support_coarse",
        "degraded_support",
        "energy",
        "energy_degraded_support",
    ],
)
def test_boundary_jacobian_matches_finite_differences(name):
    model = CELLS[name]()
    y = _degradation(model)
    point = boundary_for(model, T=PARAMETER_T)
    state = _state(model, point, y)
    partials = model.boundary_jacobian(state, point, y)
    for attribute in (
        "V",
        "n_fuel",
        "n_air",
        "T",
        "P",
        "fuel_pressure",
        "air_pressure",
    ):
        d_f, d_j = partials[attribute]
        x0 = np.atleast_1d(np.asarray(getattr(point, attribute), dtype=float))

        def perturbed(
            x, attribute=attribute, scalar=np.ndim(getattr(point, attribute)) == 0
        ):
            moved = copy.copy(point)
            setattr(moved, attribute, float(x[0]) if scalar else x)
            return _f_and_j(model, state, moved, y)

        relative = (
            1e-4 if attribute.startswith("n_") else 1e-5
        )  # flows: cancellation at smaller steps
        steps = relative * np.maximum(np.abs(x0), 1e-3 if attribute == "V" else 1e-12)
        error = _check_columns(np.vstack((d_f, d_j)), perturbed, x0, steps)
        assert error < (1e-4 if attribute.startswith("n_") else 1e-5), (
            f"{attribute}: max row-relative error {error:.2e}"
        )


@pytest.mark.parametrize("energy_balance", [False, True])
@pytest.mark.parametrize("support", [None, "same"])
def test_degradation_jacobian_matches_finite_differences(support, energy_balance):
    model = degraded_cell(support)
    model.energy_balance = energy_balance
    y = _degradation(model)
    point = boundary_for(model)
    state = _state(model, point, y)
    d_f, d_j = model.degradation_jacobian(state, point, y)
    steps = 1e-4 * np.maximum(
        np.abs(y), 1e-9
    )  # smaller steps on the oxide thickness reach roundoff
    error = _check_columns(
        np.vstack((d_f, d_j)), lambda m: _f_and_j(model, state, point, m), y, steps
    )
    assert error < 1e-5, f"max row-relative error {error:.2e}"
    assert not np.any(d_f[:, -1]) and not np.any(d_j[:, -1])  # integrated power


NI_AGGLOMERATION = dict(
    psi_ed=0.4,
    psi_el=0.6,
    r0_ed=250e-9,
    r0_el=350e-9,
    epsilon=0.3,
    alpha=3.04e8,
    r_ed_max=500e-9,
)


def aged_cell(support=None):
    # Every rate model kind: Ni agglomeration (gas, P), Cr poisoning (V), oxidation (eta_fuel, T)
    return resolved_cell(
        with_oxide=True,
        support=support,
        degradation_fuel=degradation.NickelAgglomeration(**NI_AGGLOMERATION),
        degradation_air=degradation.ChromiumPoison(**CHROMIUM),
    )


def aged_variables(model):
    # Mid-life values: Ni radius 0.3 um, Cr ratio 0.9, oxide m = (2 um)^2
    n_x = model.elements
    y = model.initial_degradation()
    rng = np.random.default_rng(4)
    y[0 : 2 * n_x : 2] = 0.3 * (1 + 0.05 * rng.random(n_x))
    y[1 : 2 * n_x : 2] = 0.9 * (1 + 0.05 * rng.random(n_x))
    y[2 * n_x : 3 * n_x] = 4e-12 * (1 + 0.2 * rng.random(n_x))
    y[-1] = 12.0
    return y


@pytest.mark.parametrize("energy_balance", [False, True])
@pytest.mark.parametrize("support", [None, "coarse"])
def test_degradation_rate_jacobian_matches_finite_differences(support, energy_balance):
    model = aged_cell(support)
    model.energy_balance = energy_balance
    y = aged_variables(model)
    point = boundary_for(model, T=PARAMETER_T)
    state = _state(model, point, y)
    partials = model.degradation_rate_jacobian(state, point, y, t=100.0)

    def rate(state_vector=None, V=None, m=None, T=None, P=None):
        moved = copy.copy(point)
        moved.V = point.V if V is None else V
        moved.T = point.T if T is None else T
        moved.P = point.P if P is None else P
        s = state if state_vector is None else state.from_vector(state_vector)
        return model.degradation_rate(s, moved, y if m is None else m, 100.0)

    x = state.to_vector()
    error = _check_columns(
        partials["state"],
        lambda v: rate(state_vector=v),
        x,
        1e-6 * np.maximum(np.abs(x), 1e-3),
    )
    assert error < 1e-5, f"state: {error:.2e}"
    error = _check_columns(partials["y"], lambda m: rate(m=m), y, 1e-5 * np.abs(y))
    assert error < 1e-5, f"y: {error:.2e}"
    for name, value, step in (
        ("voltage", point.V, 1e-6),
        ("T", point.T, 1e-3),
        ("P", point.P, 1.0),
    ):
        key = {"voltage": "V"}.get(name, name)
        error = _check_columns(
            partials[name][:, None],
            lambda v, key=key: rate(**{key: float(v[0])}),
            np.array([value]),
            [step],
        )
        assert error < 1e-5, f"{name}: {error:.2e}"


@pytest.mark.parametrize("energy_balance", [False, True])
def test_degradation_rate_jacobian_at_beginning_of_life(energy_balance):
    # A zero oxide thickness has an infinite d(sqrt m)/dm: only its own columns may show it
    model = aged_cell("coarse")
    model.energy_balance = energy_balance
    y = model.initial_degradation()
    point = boundary_for(model, T=PARAMETER_T)
    partials = model.degradation_rate_jacobian(_state(model, point, y), point, y, t=1.0)
    oxide = np.arange(2 * model.elements, 3 * model.elements)
    for name, value in partials.items():
        if name == "y":
            value = np.delete(value, oxide, axis=1)
        assert np.all(np.isfinite(value)), name


def test_unsupported_cell_falls_back_with_warning():
    from nest.cell import Cell as BaseCell

    grad_model = resolved_cell()
    model = BaseCell(
        area=AREA,
        elements=grad_model.elements,
        electrode_fuel=grad_model.electrode_fuel,
        electrolyte=grad_model.electrolyte,
        electrode_air=grad_model.electrode_air,
        fuel_channel=CHANNEL,
        air_channel=CHANNEL,
    )
    solver = SteadyStateSolver()
    with pytest.warns(UserWarning, match="analytic Jacobian not available"):
        solver.solve(model, boundary(), "voltage")


def test_invalid_jacobian_option():
    with pytest.raises(ValueError, match="jacobian"):
        SteadyStateSolver(jacobian="exact")

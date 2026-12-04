"""Tests for the grouped finite-difference Jacobian and its use in the solvers."""

import numpy as np
import pytest

from nest.solvers.jacobian import (
    FiniteDifferenceJacobian,
    LinearSolver,
    color_columns,
)
from nest.solvers.steadystate import SteadyStateSolver
from nest.solvers.time_integrator import TransientSolver


def _tridiagonal(z):
    # Nonlinear, tridiagonal Jacobian
    padded = np.concatenate(([0.0], z, [0.0]))
    return padded[:-2] * z + np.sin(z) - padded[2:] ** 2


def test_groups_share_no_row():
    sparsity = np.eye(6, dtype=bool) | np.eye(6, k=1, dtype=bool)
    sparsity[5, 0] = True
    groups = color_columns(sparsity)

    for group in np.unique(groups):
        assert np.all(sparsity[:, groups == group].sum(axis=1) <= 1)
    assert groups.max() + 1 < sparsity.shape[1]


def test_grouped_jacobian_matches_dense():
    z = np.linspace(0.3, 2.0, 12)
    jacobian = FiniteDifferenceJacobian()

    dense = jacobian(_tridiagonal, z).toarray()
    assert jacobian.last_was_dense
    assert jacobian.n_groups == 3

    grouped = jacobian(_tridiagonal, z).toarray()
    assert not jacobian.last_was_dense
    np.testing.assert_allclose(grouped, dense, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        dense[np.arange(12), np.arange(12)],
        np.concatenate(([0.0], z[:-1])) + np.cos(z),
        rtol=1e-6,
    )

    jacobian.reset()
    jacobian(_tridiagonal, z)
    assert jacobian.last_was_dense


def test_linear_solver_falls_back_on_singular_matrix():
    matrix = np.array([[1.0, 1.0], [1.0, 1.0]])
    x = LinearSolver(matrix).solve(np.array([2.0, 2.0]))

    np.testing.assert_allclose(matrix @ x, [2.0, 2.0])


@pytest.mark.parametrize("mode", ["voltage", "current"])
def test_reused_jacobian_gives_the_same_steady_state(
    resolved_cell, make_boundary, mode
):
    boundary = make_boundary(j=2000.0)
    solver = SteadyStateSolver()
    plain = SteadyStateSolver(reuse_jacobian=False)
    if mode == "voltage":
        boundary.V = plain.solve(resolved_cell, boundary, "current").voltage

    solver.solve(resolved_cell, boundary, mode)
    # A second solve at a nearby load starts from the kept Jacobian
    boundary.V, boundary.j = boundary.V + 1e-3, boundary.j * 1.01
    again = solver.solve(resolved_cell, boundary, mode)
    expected = plain.solve(resolved_cell, boundary, mode)

    np.testing.assert_allclose(
        again.current_density, expected.current_density, rtol=1e-6
    )
    assert again.voltage == pytest.approx(expected.voltage, abs=1e-8)


def test_transient_keeps_the_learned_sparsity(resolved_cell, make_boundary):
    boundary = make_boundary()
    boundary.V = SteadyStateSolver().solve(resolved_cell, boundary, "current").voltage
    solver = TransientSolver()
    time = np.array([0.0, 1e-3])

    first = solver.solve(resolved_cell, boundary, time, "voltage")
    (finite_difference,) = solver._sparsity.values()
    n_unknowns = first.solution.shape[1]
    assert finite_difference.n_groups < n_unknowns

    second = solver.solve(resolved_cell, boundary, time, "voltage")
    assert not finite_difference.last_was_dense
    np.testing.assert_allclose(second.solution, first.solution)

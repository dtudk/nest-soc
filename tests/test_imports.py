def test_import_package():
    import nest  # noqa: F401


def test_import_submodules():
    # Import key submodules to ensure packaging metadata is correct
    from nest import cell, constants, degradation, layers, properties  # noqa: F401

    assert cell is not None
    assert constants is not None
    assert degradation is not None
    assert layers is not None
    assert properties is not None


def test_import_solvers():
    from nest import boundary, circuit  # noqa: F401
    from nest.solvers import (  # noqa: F401
        frequency,
        jacobian,
        steadystate,
        time_integrator,
    )

    assert time_integrator.TransientSolver is not None
    assert frequency.ImpendanceSolver is not None

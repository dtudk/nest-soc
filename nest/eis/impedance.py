"""Impedance from voltage and mean-current-density transients."""

import warnings
from collections.abc import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .model import Model

__all__ = ["impedance", "get_impedance"]


def impedance(
    time, voltage, current_density, frequencies, voltage_before, current_before
):
    r"""Calculate impedance from transient voltage and current responses.
    Fast fourier transform

    .. deprecated::
        Use get_impedance, which linearises the model directly.

    .. math::
        Z(f) = -\frac{F\left\{\frac{dV}{dt}\right\}}{F\left\{\frac{dJ}{dt}\right\}}

    Parameters
    ----------
    time : array_like
        Sample times [s], a nondecreasing 1D array; spacing may vary.
    voltage : array_like
        Air-minus-fuel voltage [V], with the same shape as time.
    current_density : array_like
        Mean current density [A/m^2], with the same shape as time.
        Positive in fuel-cell operation.
    frequencies : float or array_like
        Frequencies [Hz], scalar or 1D array.
    voltage_before : float
        Steady voltage [V] immediately before the transient.
    current_before : float
        Steady mean current density [A/m^2] before the transient.

    Returns
    -------
    Z : ndarray
        Complex area-specific impedance [ohm m^2], one value per
        frequency. NaN where current excitation is negligible.

    Notes
    -----
    Signals are assumed constant after the record. Record through relaxation
    and resolve the fastest response. For a later jump, repeat its time with
    values immediately before and after the jump. Small perturbations give
    local impedance; a large interruption can include nonlinear effects.
    The minus sign follows from using fuel-cell-positive current.

    The Fourier transform of the time derivative of a signal X(t):

    .. math::
        F\left\{\frac{dX}{dt}\right\} = \int \frac{dX}{dt} \exp(-2\pi i f (t-t0)) dt

    The sampled signal is approximated by piecewise-linear segments.
    Within each interval [t_k, t_(k+1)], its derivative is constant:

    .. math::
        \frac{dX}{dt} = \frac{X_{k+1} - X_k}{t_{k+1} - t_k}

    The Fourier integral is then evaluated analytically over each
    segment:

    .. math::
        I_k(f) = dX_k \exp\{-2 \pi i f (t_{mid_k}- t_0)\}
                 \text{sinc}(f dt_k)

    where:

    .. math::
        dX_k    &= X_{k+1} - X_k \\
        dt_k    &= t_{k+1} - t_k \\
        t_{mid_k} &= (t_k + t_{k+1}) / 2

    and :math:`\text{sinc}(x) = \sin(\pi x)/(\pi x)`.

    The initial instantaneous change from the pre-transient steady
    state contributes X_0 - X_before. The complete transform is:

    .. math::
        F\left\{\frac{dX}{dt}\right\} = (X_0 - X_{before}) + \sum_k I_k(f)

    """

    warnings.warn(
        "impedance is deprecated; use nest.eis.get_impedance, which linearises "
        "the model directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    time = np.asarray(time, dtype=float)
    voltage = np.asarray(voltage, dtype=float)
    current = np.asarray(current_density, dtype=float)
    dt = np.diff(time)
    midpoint = (time[:-1] + time[1:]) / 2 - time[0]
    dv, dj = np.diff(voltage), np.diff(current)
    current_scale = abs(current[0] - current_before) + np.sum(np.abs(dj))
    result = []
    for f in np.atleast_1d(frequencies):
        weight = np.exp(-2j * np.pi * f * midpoint) * np.sinc(f * dt)
        v_star = voltage[0] - voltage_before + np.sum(dv * weight)
        j_star = current[0] - current_before + np.sum(dj * weight)
        result.append(
            -v_star / j_star
            if abs(j_star) > 1e-12 * current_scale
            else complex(np.nan, np.nan)
        )
    return np.asarray(result)


def _central_jacobian(
    func: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray | list[float],
    rel_step: float,
) -> np.ndarray:
    r"""Central-difference Jacobian, one column per entry of x.

    .. math:: J_{:,i} = \frac{f(x + h_i e_i) - f(x - h_i e_i)}{2 h_i}

    Returns
    -------
    J : ndarray
        Jacobian, shaped (len(func(x)), len(x)).

    """
    x = np.asarray(x, dtype=float)
    h = rel_step * np.maximum(1.0, np.abs(x))
    h = (x + h) - x  # Exactly representable step.
    columns = []
    for i in range(x.size):
        x_p, x_m = x.copy(), x.copy()
        x_p[i] += h[i]
        x_m[i] -= h[i]
        columns.append((func(x_p) - func(x_m)) / (2 * h[i]))
    return np.column_stack(columns)


def get_impedance(
    frequencies: float | np.ndarray | list[float],
    model: Model,
    initial_state: np.ndarray | list[float] | None = None,
    central_eps: float = 1e-5,
    *,
    initial_voltage: float | None = None,
    initial_current_density: float = 0.0,
) -> np.ndarray:
    r"""Calculate the small-signal impedance from the linearised model.

    .. math:: Z(f) = -\left[c^T (2\pi i f I - A)^{-1} b + d\right]^{-1}

    Parameters
    ----------
    model : Model
        Cell equations and parameters.
    frequencies : float or array_like
        Frequencies [Hz], scalar or 1D array.
    initial_state : array_like, optional
        Operating-point state, normally a steady state; defaults to
        model.initial_state().
    central_eps : float, optional
        Relative central-difference step for A and b. Default is 1e-5.
    initial_voltage : float, optional
        Operating-point voltage [V]. Default is the voltage for
        initial_current_density.
    initial_current_density : float, optional
        Operating-point mean current density [A/m^2], used when
        initial_voltage is not given. Default is 0 (open circuit).

    Returns
    -------
    Z : ndarray
        Complex area-specific impedance [ohm m^2], one value per frequency.

    Notes
    -----
    The model is linearised around the operating point:

    .. math:: \dot{\delta y} = A \delta y + b \delta V, \quad
              \delta \bar{j} = c^T \delta y + d \delta V

    A and b are central differences of model.time_derivatives. The mean
    current density is linear in the state, so c and d are exact: c is
    :math:`\mp 1/(n_x R_\Omega)` at the electrolyte-adjacent fuel and air
    potentials and d is :math:`-1/R_\Omega`. The minus sign in Z follows from
    using fuel-cell-positive current, as in impedance.

    """
    y0 = (
        model.initial_state()
        if initial_state is None
        else np.asarray(initial_state, dtype=float).copy()
    )
    voltage = (
        model.voltage_for_current(y0, initial_current_density)
        if initial_voltage is None
        else float(initial_voltage)
    )

    # Linearisation dy/dt ≈ A dy + b dV around (y0, voltage).
    A = _central_jacobian(
        lambda y: model.time_derivatives(0.0, y, voltage), y0, central_eps
    )
    b = _central_jacobian(
        lambda v: model.time_derivatives(0.0, y0, v[0]), [voltage], central_eps
    )[:, 0]

    # Output dj_mean = c dy + d dV, exact (current_density is linear).
    c = np.zeros_like(y0)
    psi_f, psi_a = model.unpack_state(c)[:2]  # Views into c.
    psi_f[-1] = -1 / (model.n_x * model.resistance)
    psi_a[0] = 1 / (model.n_x * model.resistance)
    d = -1 / model.resistance

    # A is ~97 % zeros: sparse LU per frequency is ~100x faster than dense.
    A = sparse.csc_array(A)
    identity = sparse.identity(y0.size, dtype=complex, format="csc")
    b = b.astype(complex)
    admittance = np.array(
        [
            c @ spsolve(2j * np.pi * f * identity - A, b) + d
            for f in np.atleast_1d(frequencies)
        ]
    )
    return -1 / admittance

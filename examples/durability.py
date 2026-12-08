"""
Package usage example for predicting the voltage drop due to degradation.
"""

from time import process_time
import numpy as np
import pandas as pd
from pathlib import Path

from nest import boundary, cell, degradation, layers, properties
from nest.constants import R
from nest.solvers.steadystate import SteadyStateSolver
from nest.solvers.time_integrator import AsymptoticSolver

import matplotlib.pyplot as plt


def voltage_losses(cellModel, state, conditions, current_density, y):
    """
    Mean ohmic, fuel- and air-electrode activation losses of a steady state [V].

    Parameters
    ----------
    cellModel : Cell
        Cell model.
    state : CellState
        Steady state.
    conditions : BoundaryData
        Operating point (temperature).
    current_density : numpy.ndarray
        Current density of each element [A/m^2].
    y : numpy.ndarray
        Degradation material variables.

    Returns
    -------
    tuple of float
        Ohmic, fuel and air losses [V], averaged along the channel; the open-circuit
        voltage at the reaction sites is the cell voltage plus their sum.
    """
    T = conditions.T
    ohmic = np.mean(current_density * cellModel.resistance(T, y))
    losses = []
    for electrode, potential, c, sign in (
        (
            cellModel.electrode_fuel,
            state.fuel_electrode_potentials,
            state.fuel_pore_concentrations,
            1,
        ),
        (
            cellModel.electrode_air,
            state.air_electrode_potentials,
            state.air_pore_concentrations,
            -1,
        ),
    ):
        # Activation overpotential at every gas node across the electrode
        eta = electrode.potential_at_gas_nodes(
            potential, c.shape[1]
        ) - sign * electrode.kinetic.V_nernst_half(T, R * T * c)
        losses.append(sign * np.mean(eta))
    return ohmic, losses[0], losses[1]


def durability_test():
    """
    Example of using the package to predict the voltage drop due to degradation.

    Returns
    -------
    None
        Return value of ``matplotlib.pyplot.show`` after displaying the figure.
    """
    # Define reactants
    fuelMix = properties.Mixture(
        (properties.BasicSpecies.H2, properties.BasicSpecies.H2O)
    )
    airMix = properties.Mixture(
        (properties.BasicSpecies.O2, properties.BasicSpecies.N2)
    )

    # Define cell layers. The Ni-YSZ layer is a 10 um active electrode on a 1000 um
    # support that only transports gas; the area-based kinetics (gamma) are spread
    # over the electrode.
    # Ni-YSZ microstructure from AFL type B: https://doi.org/10.1016/j.jpowsour.2013.08.021
    Ni_YSZ = layers.Layer(
        delta=10e-6,
        kinetic=layers.ButlerVolmer(
            fuelMix,
            nu=np.array([-1, 1]),
            n_e=2,
            alpha=0.59,
            beta=1 - 0.59,
            gamma=1.82527e6 / 4.19e12,
            p=np.array([-0.1, 0.33]),
            theta=1,
            E_act=1.09 / 8.617333262e-5 * 8.314510,
        ),
        transport=layers.BinaryFick(
            dp=2 * 382e-9,
            epsilon=0.22,
            tau=2,
        ),
        degradation=degradation.NickelAgglomeration(
            psi_ed=0.285 / (0.493 + 0.285),
            psi_el=0.493 / (0.493 + 0.285),
            r0_ed=211e-9,
            r0_el=241e-9,
            epsilon=0.22,
            alpha=3.04e8,
            r_ed_max=500e-9,
        ),
    )
    Ni_YSZ_support = layers.Layer(
        delta=1000e-6, transport=layers.BinaryFick(dp=600e-9, epsilon=0.3, tau=2)
    )
    YSZ = layers.Layer(
        delta=8e-6 - 1.5e-6,
        conductivity=layers.Conductivity(
            sigma0=3.6e7,
            E_act=8e4,
        ),
    )
    YSZ_CGO = layers.Layer(
        delta=3e-6,
        conductivity=layers.Conductivity(sigma0=1715, E_act=8785 * 8.314510, theta=0),
    )
    CGO = layers.Layer(
        delta=5e-6 - 1.5e-6,
        conductivity=layers.Conductivity(
            sigma0=1.09e7,
            E_act=0.64 / 8.617333262e-5 * 8.314510,
        ),
    )
    LSCF_CGO = layers.Layer(
        delta=32e-6,
        kinetic=layers.ButlerVolmer(
            airMix,
            # Butler-Volmer acts on the air reaction current, negative (O2 reduction)
            # in fuel-cell operation: alpha and beta swapped (see 2_degradation.ipynb)
            alpha=1 - 0.65,
            beta=0.65,
            gamma=1.51556e8,
            nu=np.array([-0.5, 0.0]),
            E_act=1.45 / 8.617333262e-5 * 8.314510,
            p=np.array([0.22, 0.0]),
        ),
        transport=layers.BinaryFick(dp=6e-7, epsilon=0.3, tau=2.8),
        degradation=degradation.ChromiumPoison(
            x_H2O=0.01,
            j0=4.27254e7,
            E_act=1.45 / 8.617333262e-5 * 8.314510,
        ),
    )
    Crofer22 = layers.Layer(
        delta=1, conductivity=layers.Conductivity(sigma0=1 / (0.2e-5), theta=0)
    )
    CrScale = layers.Layer(
        delta=0,
        conductivity=layers.Conductivity(sigma0=45.8, E_act=33.3e3, theta=0),
        degradation=degradation.InterconnectOxidation(
            k_mg=0.02361158401133492, E_ox=260_000
        ),
    )

    # Define cell, with its gas channels (length, width, height [m])
    channel = cell.ChannelGeometry(length=0.04, width=0.04, height=1e-3)
    cellModel = cell.Cell(
        16e-4,
        Ni_YSZ,
        (YSZ, YSZ_CGO, CGO, Crofer22, CrScale),
        LSCF_CGO,
        elements=10,
        fuel_channel=channel,
        air_channel=channel,
        fuel_support=Ni_YSZ_support,
    )

    # Define boundary conditions
    n_fuel = 8.23e-05  # mol/s
    n_air = 0.000345476  # mol/s
    x_H2 = 0.94
    x_O2 = 0.21
    conditions = boundary.BoundaryData(
        V=0.75,  # voltage guess, the current is held
        j=0.7e4,
        n_fuel=np.array([n_fuel * x_H2, n_fuel * (1 - x_H2)]),
        n_air=np.array([n_air * x_O2, n_air * (1 - x_O2)]),
        T=700 + 273.15,
        P=1e5,
    )

    # Solve ODE problem: the degradation material variables over 5000 h
    start_time = process_time()
    solution = AsymptoticSolver().solve(
        cellModel, conditions, np.linspace(0, 5000, 51), "current"
    )
    print(f"Computation time : {process_time() - start_time} seconds")

    # Voltage losses of the steady state at each output time
    n_t = solution.time.size
    eta_fuel, eta_air, eta_ohm = np.zeros(n_t), np.zeros(n_t), np.zeros(n_t)
    solver = SteadyStateSolver()
    state = None
    for i, y in enumerate(solution.solution):
        steady = solver.solve(
            cellModel, conditions, "current", initial_state=state, degradation=y
        )
        state = steady.cell_state
        eta_ohm[i], eta_fuel[i], eta_air[i] = voltage_losses(
            cellModel, state, conditions, steady.current_density, y
        )
    ocv = solution.voltage + eta_fuel + eta_air + eta_ohm

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    t = solution.time
    ax.plot(t, ocv, label="OCV")
    ax.plot(t, ocv - eta_ohm, label="Ohmic")
    ax.fill_between(t, ocv, ocv - eta_ohm, alpha=0.5, color="C1")
    ax.plot(t, ocv - eta_ohm - eta_fuel, label="Fuel")
    ax.fill_between(t, ocv - eta_ohm, ocv - eta_ohm - eta_fuel, alpha=0.5, color="C2")
    ax.plot(t, ocv - eta_ohm - eta_fuel - eta_air, label="Air")
    ax.fill_between(
        t,
        ocv - eta_ohm - eta_fuel,
        ocv - eta_ohm - eta_fuel - eta_air,
        alpha=0.5,
        color="C3",
    )
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Voltage (V)")

    script_dir = Path(__file__).parent
    data = pd.read_csv(script_dir / "data/700C_75FU_40AIR.csv")
    ax.scatter(
        data["t"], data["V"], label="Experiment", edgecolors="b", facecolor="none"
    )

    plt.title("94%H2+6%H2O | 21%O2+79%N2 | 700 degC", fontsize=14, loc="center")
    plt.legend()

    return plt.show()


if __name__ == "__main__":
    durability_test()

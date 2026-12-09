"""
Package usage example for generating a iV curve operating with H2-H2O mixture.
"""

from time import process_time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from nest import boundary, cell, layers, properties
from nest.solvers.steadystate import SteadyStateSolver


def iv_curve():
    """
    Example of using the package for generating a iV curve operating with H2-H2O mixture.

    Returns
    -------
    None
        Return value of ``matplotlib.pyplot.show`` after displaying the figure.
    """
    # Define reactants
    fuel_mix = properties.Mixture(
        (properties.BasicSpecies.H2, properties.BasicSpecies.H2O)
    )
    air_mix = properties.Mixture((properties.BasicSpecies.O2))
    # The Ni-YSZ layer is a 10 um active electrode on a 300 um support that only
    # transports gas; the area-based kinetics (gamma) are spread over the electrode.
    Ni_YSZ = layers.Layer(
        delta=10e-6,
        kinetic=layers.ButlerVolmer(
            gas=fuel_mix,
            alpha=0.59,
            beta=1 - 0.59,
            gamma=0.56 * 1.82527e6,
            theta=1,
            nu=np.array([-1, 1]),
            E_act=1.09 / 8.617333262e-5 * 8.314510,
            p=np.array([-0.1, 0.33]),
            n_e=2,
        ),
        transport=layers.BinaryFick(dp=6e-7, epsilon=0.3, tau=3),
    )
    Ni_YSZ_support = layers.Layer(
        delta=3e-4, transport=layers.BinaryFick(dp=6e-7, epsilon=0.3, tau=3)
    )
    YSZ = layers.Layer(
        delta=12e-6 - 2e-6,
        conductivity=layers.Conductivity(
            sigma0=3.6e7,
            E_act=8e4,
        ),
    )
    YSZ_CGO = layers.Layer(
        delta=4e-6,
        conductivity=layers.Conductivity(sigma0=1715, E_act=8785 * 8.314510, theta=0),
    )
    CGO = layers.Layer(
        delta=10e-6 - 2e-6,
        conductivity=layers.Conductivity(
            sigma0=1.09e7,
            E_act=0.64 / 8.617333262e-5 * 8.314510,
        ),
    )
    LSCF_CGO = layers.Layer(
        delta=3e-5,
        kinetic=layers.ButlerVolmer(
            gas=air_mix,
            # Butler-Volmer acts on the air reaction current, negative (O2 reduction)
            # in fuel-cell operation: alpha and beta swapped (see 2_degradation.ipynb)
            alpha=1 - 0.65,
            beta=0.65,
            gamma=1.51556e8,
            nu=np.array([-0.5]),
            E_act=1.45 / 8.617333262e-5 * 8.314510,
            p=np.array([0.22]),
        ),
        transport=layers.BinaryFick(dp=6e-7, epsilon=0.3, tau=2.8),
    )

    # Define cell, with its gas channels (length, width, height [m])
    channel = cell.ChannelGeometry(length=0.04, width=0.04, height=1e-3)
    DTU_cell = cell.Cell(
        16e-4,
        Ni_YSZ,
        (YSZ, YSZ_CGO, CGO),
        LSCF_CGO,
        fuel_channel=channel,
        air_channel=channel,
        fuel_support=Ni_YSZ_support,
    )

    # Define boundary conditions
    n_fuel = (24 / 1e3 / 3600) * (1e5 / 8.314510 / 273.15)  # mol/s
    n_air = 50 / 1e3 / 3600 * (1e5 / 8.314510 / 273.15)  # mol/s
    x_H2 = 0.5
    x_O2 = 1
    conditions = boundary.BoundaryData(
        n_fuel=np.array([n_fuel * x_H2, n_fuel * (1 - x_H2)]),
        n_air=np.array([n_air * x_O2]),
        T=858 + 273.15,
        P=1e5,
    )

    # Solve 1D problem for different voltages; each solve starts from the last
    n = 10
    voltages = np.linspace(0.70, 1.25, n)
    currents = np.zeros(n)
    solver = SteadyStateSolver()
    state = None
    start_time = process_time()
    for i, V in enumerate(voltages):
        conditions.V = V
        solution = solver.solve(DTU_cell, conditions, "voltage", initial_state=state)
        state = solution.cell_state
        currents[i] = solution.current_density.mean()
    print(f"Computation time : {process_time() - start_time} seconds")

    fig, ax = plt.subplots()
    ax.plot(
        currents / 1e4, voltages, marker="o", markersize=5, label="Model", color="r"
    )
    ax.set_xlabel("Current density (A/cm^2)")
    ax.set_ylabel("Cell voltage (V)")

    # Add experimental data for comparison
    script_dir = Path(__file__).parent
    data = pd.read_csv(script_dir / "data/858C_50H2_100O2.csv")
    ax.scatter(
        data["j"], data["V"], label="Experiment", edgecolors="b", facecolor="none"
    )
    plt.title("50%H2+50%H2O | 100% O2 | 858 degC", fontsize=14, loc="center")
    plt.legend()
    return plt.show()


if __name__ == "__main__":
    iv_curve()

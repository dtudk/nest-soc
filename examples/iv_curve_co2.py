"""
Package usage example for generating a iV curve operating with CO-CO2 mixture.
"""

from time import process_time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from nest import boundary, cell, layers, properties
from nest.constants import R
from nest.solvers.steadystate import SteadyStateSolver


def iv_curve_co2():
    """
    Example of using the package for generating a iV curve operating with CO-CO2 mixture.

    Returns
    -------
    None
        Return value of ``matplotlib.pyplot.show`` after displaying the figure.
    """
    # Define reactants
    fuel_mix = properties.Mixture(
        (properties.BasicSpecies.CO, properties.BasicSpecies.CO2)
    )
    air_mix = properties.Mixture(
        (properties.BasicSpecies.O2, properties.BasicSpecies.N2)
    )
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
            nu=np.array([-0.5, 0.0]),
            E_act=1.45 / 8.617333262e-5 * 8.314510,
            p=np.array([0.22, 0.0]),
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
    n_air = 140 / 1e3 / 3600 * (1e5 / 8.314510 / 273.15)  # mol/s
    x_CO = 0.6
    x_O2 = 0.21
    conditions = boundary.BoundaryData(
        n_fuel=np.array([n_fuel * x_CO, n_fuel * (1 - x_CO)]),
        n_air=np.array([n_air * x_O2, n_air * (1 - x_O2)]),
        T=750 + 273.15,
        P=1e5,
    )

    # Solve 1D problem for different voltages; each solve starts from the last
    n = 10
    voltages = np.linspace(1.0, 1.25, n)
    currents = np.zeros(n)
    solver = SteadyStateSolver()
    state = None
    start_time = process_time()

    activity_max = np.zeros(n)
    T = conditions.T
    P_0 = 1e5
    Tapp = 0
    K_eq = np.exp(
        -(-128e3 - T * (-133)) / (R * (T - Tapp))
    )  # Duhn - https://orbit.dtu.dk/en/publications/development-of-highly-efficient-solid-oxide-electrolyzer-cell-sys/
    for i, V in enumerate(voltages):
        conditions.V = V
        solution = solver.solve(DTU_cell, conditions, "voltage", initial_state=state)
        state = solution.cell_state
        currents[i] = solution.current_density.mean()
        # Carbon formation threshold from the pore gas next to the electrolyte
        # (the reaction site), one value per element along the channel
        P_CO, P_CO2 = R * T * state.fuel_pore_concentrations[:, -1] / P_0
        activity_max[i] = np.max(K_eq * P_CO**2 / P_CO2)
    print(f"Computation time : {process_time() - start_time} seconds")

    # Plotting iv curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4 * 2, 4.8))
    ax1.plot(
        currents / 1e4, voltages, marker="o", markersize=5, label="Model", color="r"
    )
    ax1.set_xlabel("Current density (A/cm^2)")
    ax1.set_ylabel("Cell voltage (V)")
    # Add experimental data for comparison - https://doi.org/10.1016/j.jpowsour.2017.10.097
    script_dir = Path(__file__).parent
    data = pd.read_csv(script_dir / "data/750C_60CO_100AIR.csv")
    ax1.scatter(
        data["j"], data["V"], label="Experiment", edgecolors="b", facecolor="none"
    )
    ax1.set_title("Current x voltage")
    ax1.legend()

    # Plotting carbon threshold
    ax2.plot(
        currents / 1e4, activity_max, marker="o", markersize=5, label="Model", color="r"
    )
    ax2.axvline(x=-0.35, ls="--", label="Experiment limit")
    ax2.set_title("Carbon threshold [a>=1]")
    ax2.set_ylabel("Carbon deposition activity, a")
    ax2.set_xlabel("Current density (A/cm^2)")
    ax2.legend()

    plt.suptitle("60%CO+50%CO2 | 21%O2+79%N2 | 750 degC", fontsize=14)
    return plt.show()


if __name__ == "__main__":
    iv_curve_co2()

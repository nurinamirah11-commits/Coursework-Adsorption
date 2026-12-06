
# ============================================================
# COMBINED STATIC AND DYNAMIC ADSORPTION ANALYSIS
# ============================================================
# Part 1: Static adsorption isotherm fitting
# Part 2: Dynamic adsorption and breakthrough simulation
# Part 3: Combined plotting of all results
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp


# ============================================================
# PART 1: STATIC ADSORPTION ISOTHERM FITTING
# ============================================================

# ------------------------------------------------------------
# 1.1 Experimental data
# ------------------------------------------------------------
# Component A = Oxygen (O2)
# Component B = Nitrogen (N2)
# Pressure data are initially in Pa.

# -------------------------
# ROMULUS
# -------------------------

pA_exp_Ro = np.array([
    0, 8106, 20265, 247435.650, 371153.475,
    494871.300, 618690.450
], dtype=float)

nA_exp_Ro = np.array([
    0, 0.015, 0.035, 0.366, 0.521, 0.693, 0.815
])

pB_exp_Ro = np.array([
    0, 2026.5, 3039.75, 4053, 6079.5, 8106,
    61909.575, 111356.175, 173265.750,
    247435.650, 321706.875, 395978.100,
    470148, 544419.225, 618690.450
], dtype=float)

nB_exp_Ro = np.array([
    0, 0.025, 0.038, 0.053, 0.079, 0.108,
    0.562, 0.835, 1.082, 1.295, 1.482,
    1.597, 1.714, 1.795, 1.861
])


# -------------------------
# REMUS
# -------------------------

pA_exp_Re = np.array([
    0, 33200, 61300, 96100, 143200, 214800,
    355900, 548200, 747900, 859000, 931700
], dtype=float)

nA_exp_Re = np.array([
    0, 0.0372, 0.0679, 0.1022, 0.1504, 0.2138,
    0.3455, 0.5089, 0.6830, 0.7679, 0.8348
])

pB_exp_Re = np.array([
    0, 63400, 88700, 117500, 162500, 208500,
    303800, 427000, 609500, 776600, 919000
], dtype=float)

nB_exp_Re = np.array([
    0, 0.1674, 0.2300, 0.2994, 0.3934, 0.4848,
    0.6450, 0.8280, 1.0588, 1.2249, 1.3472
])


# ------------------------------------------------------------
# 1.2 Convert pressure from Pa to bar
# ------------------------------------------------------------

pA_exp_Ro = pA_exp_Ro / 1e5
pB_exp_Ro = pB_exp_Ro / 1e5

pA_exp_Re = pA_exp_Re / 1e5
pB_exp_Re = pB_exp_Re / 1e5


# ------------------------------------------------------------
# 1.3 Define isotherm models
# ------------------------------------------------------------

# Langmuir model
def langmuir_single_isotherm(p, ns, K):

    return (ns * K * p) / (1 + K * p)


# Freundlich model
def freundlich_single_isotherm(p, K, m):

    p_safe = np.maximum(p, 1e-9)

    return K * (p_safe ** (1 / m))


# Langmuir-Freundlich model
def langmuir_freundlich_single_isotherm(p, ns, K, m):

    p_safe = np.maximum(p, 1e-9)

    term = K * (p_safe ** (1 / m))

    return (ns * term) / (1 + term)


# Dual-Site Langmuir model
def dual_site_langmuir_isotherm(p, ns1, K1, ns2, K2):

    site1 = (ns1 * K1 * p) / (1 + K1 * p)
    site2 = (ns2 * K2 * p) / (1 + K2 * p)

    return site1 + site2


# ------------------------------------------------------------
# 1.4 Store models and fitting conditions
# ------------------------------------------------------------

models = {

    "Langmuir": {
        "function": langmuir_single_isotherm,
        "p0": [2.0, 0.1],
        "bounds": ([1e-6, 1e-8], [50.0, np.inf]),
        "maxfev": 20000
    },

    "Freundlich": {
        "function": freundlich_single_isotherm,
        "p0": [0.1, 1.1],
        "bounds": ([1e-8, 0.1], [50.0, 20.0]),
        "maxfev": 20000
    },

    "Langmuir-Freundlich": {
        "function": langmuir_freundlich_single_isotherm,
        "p0": [2.0, 0.1, 1.0],
        "bounds": ([1e-6, 1e-8, 0.1], [20.0, np.inf, 20.0]),
        "maxfev": 30000
    },

    "DSL": {
        "function": dual_site_langmuir_isotherm,
        "p0": [1.0, 0.2, 1.5, 0.05],
        "bounds": (
            [1e-6, 1e-8, 1e-6, 1e-8],
            [20.0, np.inf, 20.0, np.inf]
        ),
        "maxfev": 50000
    }
}


# ------------------------------------------------------------
# 1.5 Fitting accuracy
# ------------------------------------------------------------

def fitting_accuracy(y_exp, y_pred):

    residuals = y_exp - y_pred

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_exp - np.mean(y_exp)) ** 2)

    R2 = 1 - (ss_res / ss_tot)

    RMSD = np.sqrt(np.mean(residuals ** 2))

    return R2, RMSD


# ------------------------------------------------------------
# 1.6 Fit all isotherm models
# ------------------------------------------------------------

def fit_isotherm_models(p_exp, q_exp):

    fitted_results = {}

    for model_name, model_info in models.items():

        function = model_info["function"]

        popt, pcov = curve_fit(
            function,
            p_exp,
            q_exp,
            p0=model_info["p0"],
            bounds=model_info["bounds"],
            maxfev=model_info["maxfev"]
        )

        q_pred = function(p_exp, *popt)

        R2, RMSD = fitting_accuracy(q_exp, q_pred)

        fitted_results[model_name] = {
            "parameters": popt,
            "covariance": pcov,
            "R2": R2,
            "RMSD": RMSD
        }

    return fitted_results


# ------------------------------------------------------------
# 1.7 Perform fitting for both adsorbents and components
# ------------------------------------------------------------

fit_A_Ro = fit_isotherm_models(pA_exp_Ro, nA_exp_Ro)
fit_B_Ro = fit_isotherm_models(pB_exp_Ro, nB_exp_Ro)

fit_A_Re = fit_isotherm_models(pA_exp_Re, nA_exp_Re)
fit_B_Re = fit_isotherm_models(pB_exp_Re, nB_exp_Re)


# ------------------------------------------------------------
# 1.8 Print fitting accuracy
# ------------------------------------------------------------

all_fits = {
    "Romulus O2": fit_A_Ro,
    "Romulus N2": fit_B_Ro,
    "Remus O2": fit_A_Re,
    "Remus N2": fit_B_Re
}

print("\nISOTHERM FITTING ACCURACY")
print("=" * 75)

for dataset_name, results in all_fits.items():

    print(f"\n{dataset_name}")

    for model_name, result in results.items():

        print(
            f"{model_name:22s} "
            f"R2 = {result['R2']:.4f} | "
            f"RMSD = {result['RMSD']:.5f}"
        )


# ------------------------------------------------------------
# 1.9 Isotherm plot colours and line styles
# ------------------------------------------------------------

O2_colours = {
    "Langmuir": "navy",
    "Freundlich": "royalblue",
    "Langmuir-Freundlich": "cornflowerblue",
    "DSL": "lightskyblue"
}

N2_colours = {
    "Langmuir": "darkred",
    "Freundlich": "firebrick",
    "Langmuir-Freundlich": "indianred",
    "DSL": "lightcoral"
}

line_styles = {
    "Langmuir": "-",
    "Freundlich": "--",
    "Langmuir-Freundlich": "-.",
    "DSL": ":"
}


# ------------------------------------------------------------
# 1.10 Experimental error bars
# ------------------------------------------------------------
# IMPORTANT:
# Replace this assumed 5% relative error with your actual
# experimental uncertainty if available.

ERROR_FRACTION = 0.05

yerr_A_Ro = ERROR_FRACTION * nA_exp_Ro
yerr_B_Ro = ERROR_FRACTION * nB_exp_Ro

yerr_A_Re = ERROR_FRACTION * nA_exp_Re
yerr_B_Re = ERROR_FRACTION * nB_exp_Re


# ------------------------------------------------------------
# 1.11 Plot isotherm results for each adsorbent
# ------------------------------------------------------------

def plot_adsorbent(
    ax,
    adsorbent_name,
    pA_exp,
    nA_exp,
    yerr_A,
    pB_exp,
    nB_exp,
    yerr_B,
    fit_A,
    fit_B
):

    # Experimental points: O2
    ax.errorbar(
        pA_exp,
        nA_exp,
        yerr=yerr_A,
        fmt="o",
        color="blue",
        markersize=4,
        capsize=3,
        label="O2 experimental",
        zorder=5
    )

    # Experimental points: N2
    ax.errorbar(
        pB_exp,
        nB_exp,
        yerr=yerr_B,
        fmt="s",
        color="red",
        markersize=4,
        capsize=3,
        label="N2 experimental",
        zorder=5
    )

    # Smooth pressure range for fitting curves
    p_max = max(np.max(pA_exp), np.max(pB_exp))

    p_smooth = np.linspace(0, p_max * 1.05, 300)

    # O2 model curves
    for model_name, result in fit_A.items():

        function = models[model_name]["function"]
        parameters = result["parameters"]

        q_smooth = function(p_smooth, *parameters)

        ax.plot(
            p_smooth,
            q_smooth,
            color=O2_colours[model_name],
            linestyle=line_styles[model_name],
            linewidth=1.6,
            label=f"O2 {model_name}"
        )

    # N2 model curves
    for model_name, result in fit_B.items():

        function = models[model_name]["function"]
        parameters = result["parameters"]

        q_smooth = function(p_smooth, *parameters)

        ax.plot(
            p_smooth,
            q_smooth,
            color=N2_colours[model_name],
            linestyle=line_styles[model_name],
            linewidth=1.6,
            label=f"N2 {model_name}"
        )

    ax.set_title(adsorbent_name)
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Adsorption Capacity (mol/kg)")

    ax.grid(
        True,
        linestyle=":",
        alpha=0.5
    )


# ============================================================
# PART 2: DYNAMIC ADSORPTION MEASUREMENTS
# ============================================================

# ------------------------------------------------------------
# 2.1 Data and constants
# ------------------------------------------------------------

# Column dimensions
L = 0.32             # m (column length)
epsilon = 0.32       # - (column void fraction)
rho_s = 990.0        # kg/m3 (particle density)
r_p = 0.001          # m (particle radius)

# Properties and constants
tau = 3.0            # - (tortuosity)
D_m = 7.481e-5       # m2/s (molecular diffusivity)
R = 8.314            # J/(mol K) (gas constant)

# Operating conditions
T = 303.0            # K
P = 100.0 * 1e3      # Pa
u_in = 4.864e-3      # m/s (superficial inlet velocity)

# Convert total pressure to bar for isotherm calculations
P_bar = P / 1e5


# ------------------------------------------------------------
# 2.2 Adsorption term
# ------------------------------------------------------------

ads = (
    (R * T / P)
    * rho_s
    * (1.0 - epsilon)
    / epsilon
)


# ------------------------------------------------------------
# 2.3 Linear Driving Force (LDF) mass transfer coefficient
# ------------------------------------------------------------

D_e = D_m / tau

k_i = (15.0 * D_e) / (r_p ** 2)


# ------------------------------------------------------------
# 2.4 Number of grid cells
# ------------------------------------------------------------

N_cells = 50


# ------------------------------------------------------------
# 2.5 Isotherm parameters for dynamic simulation
# ------------------------------------------------------------
# Component A = Oxygen
# Component B = Nitrogen
#
# ns: mol/kg
# K: bar^-1
# m: dimensionless
#
# These are the selected parameters used in the dynamic model.

# ROMULUS: Langmuir-Freundlich

ns_A_Ro, K_A_Ro, m_A_Ro = 4.7000, 3.4173e-2, 0.9998
ns_B_Ro, K_B_Ro, m_B_Ro = 2.7714, 3.8944e-1, 1.0941


# REMUS: Langmuir
# Equivalent to Langmuir-Freundlich when m = 1.

ns_A_Re, K_A_Re, m_A_Re = 6.0977, 1.6875e-2, 1.0000
ns_B_Re, K_B_Re, m_B_Re = 2.8344, 9.8015e-2, 1.0000


# Store parameters in dictionaries

adsorbent_parameters = {

    "Romulus": {
        "ns_A": ns_A_Ro,
        "K_A": K_A_Ro,
        "m_A": m_A_Ro,

        "ns_B": ns_B_Ro,
        "K_B": K_B_Ro,
        "m_B": m_B_Ro
    },

    "Remus": {
        "ns_A": ns_A_Re,
        "K_A": K_A_Re,
        "m_A": m_A_Re,

        "ns_B": ns_B_Re,
        "K_B": K_B_Re,
        "m_B": m_B_Re
    }
}


# ------------------------------------------------------------
# 2.6 Extended Langmuir-Freundlich isotherm
# ------------------------------------------------------------

def multicomponent_Langmuir_Freundlich(P_A, P_B, a):

    # Avoid numerical issues when partial pressure approaches zero
    P_A = np.maximum(P_A, 1e-12)
    P_B = np.maximum(P_B, 1e-12)

    # Individual adsorption terms
    term_A = a["K_A"] * P_A ** (1.0 / a["m_A"])
    term_B = a["K_B"] * P_B ** (1.0 / a["m_B"])

    # Competitive adsorption denominator
    denominator = 1.0 + term_A + term_B

    # Equilibrium loading
    q_A_eq = (a["ns_A"] * term_A) / denominator
    q_B_eq = (a["ns_B"] * term_B) / denominator

    return q_A_eq, q_B_eq


# ------------------------------------------------------------
# 2.7 Breakthrough simulation using Method of Lines
# ------------------------------------------------------------

def run_breakthrough_sim(
    adsorbent_name,
    Nz=N_cells,
    t_end=1100.0,
    n_time=250,
    L_sim=L,
    u_sim=u_in
):

    a = adsorbent_parameters[adsorbent_name]

    # Spatial discretisation
    delta_z = L_sim / Nz

    # Convert superficial velocity to interstitial velocity
    v_in = u_sim / epsilon

    # Axial dispersion coefficient
    D_L = 0.7 * D_m + v_in * r_p

    # --------------------------------------------------------
    # Initial conditions
    # --------------------------------------------------------
    # Initially, the column is saturated with pure O2.
    # Therefore, y_B (N2) = 0.

    y_B_0 = np.zeros(Nz)

    # Initial partial pressures
    P_A_0 = np.ones(Nz) * P_bar
    P_B_0 = np.zeros(Nz) * P_bar

    # Initial equilibrium adsorption loadings
    q_A_0, q_B_0 = multicomponent_Langmuir_Freundlich(
        P_A_0,
        P_B_0,
        a
    )

    # Combined initial state vector
    state0 = np.concatenate([
        y_B_0,
        q_A_0,
        q_B_0
    ])

    # --------------------------------------------------------
    # Define system of ODEs
    # --------------------------------------------------------

    def ode_rhs(t, state):

        # Extract gas-phase mole fractions
        y_B = np.clip(state[0:Nz], 0.0, 1.0)

        y_A = 1.0 - y_B

        # Extract solid-phase adsorption loadings
        q_A = state[Nz:2 * Nz]
        q_B = state[2 * Nz:3 * Nz]

        # ----------------------------------------------------
        # Calculate equilibrium loadings
        # ----------------------------------------------------

        q_A_eq, q_B_eq = multicomponent_Langmuir_Freundlich(
            y_A * P_bar,
            y_B * P_bar,
            a
        )

        # ----------------------------------------------------
        # LDF mass transfer rates
        # ----------------------------------------------------

        dqA_dt = k_i * (q_A_eq - q_A)
        dqB_dt = k_i * (q_B_eq - q_B)

        # ----------------------------------------------------
        # Interstitial velocity profile
        # ----------------------------------------------------

        v_faces = np.zeros(Nz + 1)

        # Inlet boundary condition
        v_faces[0] = v_in

        # Velocity change due to adsorption/desorption
        dv_dz = -ads * (dqA_dt + dqB_dt)

        v_faces[1:] = (
            v_in
            + np.cumsum(dv_dz) * delta_z
        )

        # ----------------------------------------------------
        # Nitrogen molar flux across cell faces
        # ----------------------------------------------------

        flux_B = np.zeros(Nz + 1)

        # Inlet boundary condition:
        # Pure nitrogen feed, y_B_feed = 1.

        flux_B[0] = v_in * 1.0

        # Internal cell faces
        flux_B[1:Nz] = (
            v_faces[1:Nz] * y_B[:-1]
            - D_L * (y_B[1:] - y_B[:-1]) / delta_z
        )

        # Outlet boundary condition
        flux_B[Nz] = v_faces[Nz] * y_B[-1]

        # ----------------------------------------------------
        # Gas-phase nitrogen mass balance
        # ----------------------------------------------------

        dyB_dt = (
            -(flux_B[1:] - flux_B[:-1]) / delta_z
            - ads * dqB_dt
        )

        # Return combined derivatives
        return np.concatenate([
            dyB_dt,
            dqA_dt,
            dqB_dt
        ])

    # --------------------------------------------------------
    # Solve ODE system
    # --------------------------------------------------------

    t_eval = np.linspace(0.0, t_end, n_time)

    sol = solve_ivp(
        ode_rhs,
        (0.0, t_end),
        state0,
        method="BDF",
        t_eval=t_eval,
        rtol=1e-4,
        atol=1e-6
    )

    if not sol.success:
        raise RuntimeError(
            f"Simulation failed for {adsorbent_name}: {sol.message}"
        )

    # --------------------------------------------------------
    # Extract outlet gas composition
    # --------------------------------------------------------

    y_B_out = np.clip(
        sol.y[Nz - 1, :],
        0.0,
        1.0
    )

    y_A_out = 1.0 - y_B_out

    # --------------------------------------------------------
    # Equilibrium breakthrough time
    # --------------------------------------------------------

    # Pure N2 feed:
    # P_A = 0 and P_B = total pressure.

    q_A_feed_eq, q_B_feed_eq = (
        multicomponent_Langmuir_Freundlich(
            0.0,
            P_bar,
            a
        )
    )

    # Ideal equilibrium shock time
    # L_sim is used to remain consistent with the simulated length.

    t_b_eq = (
        L_sim / v_in
    ) * (
        1.0 + ads * q_B_feed_eq
    )

    # --------------------------------------------------------
    # 5% N2 breakthrough time
    # --------------------------------------------------------

    hit_5percent = np.where(y_B_out >= 0.05)[0]

    if len(hit_5percent) > 0:

        t_b_5percent = sol.t[hit_5percent[0]]

    else:

        t_b_5percent = np.nan

    return (
        sol.t,
        y_B_out,
        y_A_out,
        t_b_eq,
        t_b_5percent
    )


# ------------------------------------------------------------
# 2.8 Run simulations for both adsorbents
# ------------------------------------------------------------

t_Ro, yB_Ro, yA_Ro, teq_Ro, t5_Ro = run_breakthrough_sim(
    "Romulus",
    t_end=1100.0
)

t_Re, yB_Re, yA_Re, teq_Re, t5_Re = run_breakthrough_sim(
    "Remus",
    t_end=1100.0
)


# ------------------------------------------------------------
# 2.9 Print breakthrough times
# ------------------------------------------------------------

print("\nDYNAMIC BREAKTHROUGH RESULTS")
print("=" * 55)

print("Variable\t\tRemus\t\tRomulus")
print("-" * 55)

print(
    f"Equilibrium time\t{teq_Re:.1f} s\t\t{teq_Ro:.1f} s"
)

print(
    f"5% N2 breakthrough\t{t5_Re:.1f} s\t\t{t5_Ro:.1f} s"
)


# ============================================================
# PART 3: COMBINED PLOTTING
# ============================================================

# ------------------------------------------------------------
# 3.1 Create figure layout
# ------------------------------------------------------------
# Top row: two isotherm plots
# Bottom row: breakthrough plot spanning both columns

fig = plt.figure(figsize=(13, 10))

gs = fig.add_gridspec(
    2,
    2,
    height_ratios=[1, 0.85],
    hspace=0.35,
    wspace=0.15
)

# Isotherm axes
ax_Ro = fig.add_subplot(gs[0, 0])
ax_Re = fig.add_subplot(gs[0, 1], sharey=ax_Ro)

# Breakthrough axis
ax_break = fig.add_subplot(gs[1, :])


# ------------------------------------------------------------
# 3.2 Plot Romulus isotherms
# ------------------------------------------------------------

plot_adsorbent(
    ax=ax_Ro,
    adsorbent_name="Romulus",
    pA_exp=pA_exp_Ro,
    nA_exp=nA_exp_Ro,
    yerr_A=yerr_A_Ro,
    pB_exp=pB_exp_Ro,
    nB_exp=nB_exp_Ro,
    yerr_B=yerr_B_Ro,
    fit_A=fit_A_Ro,
    fit_B=fit_B_Ro
)


# ------------------------------------------------------------
# 3.3 Plot Remus isotherms
# ------------------------------------------------------------

plot_adsorbent(
    ax=ax_Re,
    adsorbent_name="Remus",
    pA_exp=pA_exp_Re,
    nA_exp=nA_exp_Re,
    yerr_A=yerr_A_Re,
    pB_exp=pB_exp_Re,
    nB_exp=nB_exp_Re,
    yerr_B=yerr_B_Re,
    fit_A=fit_A_Re,
    fit_B=fit_B_Re
)


# Keep the isotherm legend inside the Remus subplot
handles, labels = ax_Re.get_legend_handles_labels()

ax_Re.legend(
    handles,
    labels,
    loc="upper left",
    fontsize=7.5,
    frameon=True,
    framealpha=0.9,
    ncol=1
)


# ------------------------------------------------------------
# 3.4 Plot Romulus breakthrough curve
# ------------------------------------------------------------

ax_break.plot(
    t_Ro,
    yB_Ro,
    color="blue",
    linestyle="-",
    linewidth=2,
    label=f"Romulus N2 (t5% = {t5_Ro:.1f} s)"
)

ax_break.axvline(
    teq_Ro,
    color="blue",
    linestyle="--",
    linewidth=1.2,
    label=f"Romulus equilibrium ({teq_Ro:.1f} s)"
)


# ------------------------------------------------------------
# 3.5 Plot Remus breakthrough curve
# ------------------------------------------------------------

ax_break.plot(
    t_Re,
    yB_Re,
    color="red",
    linestyle="-",
    linewidth=2,
    label=f"Remus N2 (t5% = {t5_Re:.1f} s)"
)

ax_break.axvline(
    teq_Re,
    color="red",
    linestyle="--",
    linewidth=1.2,
    label=f"Remus equilibrium ({teq_Re:.1f} s)"
)


# ------------------------------------------------------------
# 3.6 Add 5% breakthrough threshold
# ------------------------------------------------------------

ax_break.axhline(
    0.05,
    color="black",
    linestyle=":",
    linewidth=1.2,
    label="5% N2 breakthrough threshold"
)


# ------------------------------------------------------------
# 3.7 Format breakthrough plot
# ------------------------------------------------------------

ax_break.set_title(
    "N2 Breakthrough Curves: Romulus vs Remus"
)

ax_break.set_xlabel("Time (s)")

ax_break.set_ylabel("Outlet N2 Mole Fraction (-)")

ax_break.set_xlim(0, 1100)

ax_break.set_ylim(0, 1.05)

ax_break.grid(
    True,
    linestyle=":",
    alpha=0.6
)

ax_break.legend(
    loc="best",
    fontsize=8,
    frameon=True
)


# ------------------------------------------------------------
# 3.8 Final figure formatting and save
# ------------------------------------------------------------
# Adjust the figure spacing manually
fig.subplots_adjust(
    left=0.08,
    right=0.98,
    top=0.96,
    bottom=0.08,
    hspace=0.35,
    wspace=0.15
)

plt.savefig(
    "Combined_Isotherm_and_Breakthrough_Results.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# COMBINED STATIC, DYNAMIC AND SENSITIVITY ANALYSIS
# ============================================================
#
# Plot a): Romulus adsorption isotherms
# Plot b): Remus adsorption isotherms
# Plot c): O2/N2 breakthrough comparison
# Plot d): Romulus sensitivity analysis ONLY
#
# Component A = Oxygen (O2)
# Component B = Nitrogen (N2)
#
# Isotherm affinity constants are temperature dependent
# (van 't Hoff), so the temperature sensitivity reflects the
# exothermic nature of adsorption.
#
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
# Pressure initially in Pa
# ------------------------------------------------------------

# ROMULUS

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


# REMUS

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

def langmuir_single_isotherm(p, ns, K):

    return (ns * K * p) / (1 + K * p)


def freundlich_single_isotherm(p, K, m):

    p_safe = np.maximum(p, 1e-9)

    return K * (p_safe ** (1 / m))


def langmuir_freundlich_single_isotherm(p, ns, K, m):

    p_safe = np.maximum(p, 1e-9)

    term = K * (p_safe ** (1 / m))

    return (ns * term) / (1 + term)


# ------------------------------------------------------------
# 1.4 Model fitting settings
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
    }
}


# ------------------------------------------------------------
# 1.5 Calculate fitting accuracy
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
# 1.7 Perform isotherm fitting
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
print("=" * 70)

for dataset_name, results in all_fits.items():

    print(f"\n{dataset_name}")

    for model_name, result in results.items():

        print(
            f"{model_name:22s} "
            f"R2 = {result['R2']:.4f} | "
            f"RMSD = {result['RMSD']:.5f}"
        )


# ------------------------------------------------------------
# 1.9 Plot colours and line styles
# ------------------------------------------------------------

O2_colours = {
    "Langmuir": "navy",
    "Freundlich": "royalblue",
    "Langmuir-Freundlich": "cornflowerblue"
}

N2_colours = {
    "Langmuir": "darkred",
    "Freundlich": "firebrick",
    "Langmuir-Freundlich": "indianred"
}

line_styles = {
    "Langmuir": "-",
    "Freundlich": "--",
    "Langmuir-Freundlich": "-."
}


# ------------------------------------------------------------
# 1.10 Experimental error bars
# ------------------------------------------------------------
# Replace 5% with actual experimental uncertainty if available.

ERROR_FRACTION = 0.05

yerr_A_Ro = ERROR_FRACTION * nA_exp_Ro
yerr_B_Ro = ERROR_FRACTION * nB_exp_Ro

yerr_A_Re = ERROR_FRACTION * nA_exp_Re
yerr_B_Re = ERROR_FRACTION * nB_exp_Re


# ------------------------------------------------------------
# 1.11 Plot isotherms
# ------------------------------------------------------------

def plot_adsorbent(
    ax,
    plot_title,
    pA_exp,
    nA_exp,
    yerr_A,
    pB_exp,
    nB_exp,
    yerr_B,
    fit_A,
    fit_B
):

    # Experimental O2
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

    # Experimental N2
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

    p_max = max(np.max(pA_exp), np.max(pB_exp))

    p_smooth = np.linspace(0, p_max * 1.05, 300)

    # O2 fitted curves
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

    # N2 fitted curves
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

    ax.set_title(plot_title)

    ax.set_xlabel("Pressure (bar)")

    ax.set_ylabel("Adsorption Capacity (mol/kg)")

    ax.grid(True, linestyle=":", alpha=0.5)


# ============================================================
# PART 2: DYNAMIC ADSORPTION MODEL
# ============================================================

# ------------------------------------------------------------
# 2.1 Baseline operating conditions
# ------------------------------------------------------------

L = 0.32                 # Column length (m)
D_column = 0.05          # Column diameter (m)
epsilon = 0.32           # Void fraction (-)
rho_s = 990.0            # Particle density (kg/m3)
r_p = 0.001              # Particle radius (m)

tau = 3.0

D_m = 7.481e-5           # Molecular diffusivity (m2/s)

R = 8.314                # Gas constant (J/mol/K)

T = 303.0                # Temperature (K)

P = 100.0e3              # Total pressure (Pa)

u_in = 4.864e-3          # Superficial inlet velocity (m/s)

N_cells = 50

N_time = 500

P_bar = P / 1e5


# ------------------------------------------------------------
# 2.2 Temperature dependence of the isotherms (van 't Hoff)
# ------------------------------------------------------------
# K(T) = K_ref * exp[(-dH / R) * (1/T - 1/T_ref)]
#
# Isotherm parameters were fitted at T_ref = 303 K.
# Adsorption is exothermic (dH < 0), so K decreases as T rises.
# Heats of adsorption below are ASSUMED typical values for
# N2 and O2 on zeolites. Replace with literature or measured
# values for Romulus and Remus if available.

T_ref = 303.0            # Reference temperature of isotherms (K)

dH_A = -15.0e3           # O2 heat of adsorption (J/mol)

dH_B = -20.0e3           # N2 heat of adsorption (J/mol)


# ------------------------------------------------------------
# 2.3 Adsorbent isotherm parameters (at T_ref)
# ------------------------------------------------------------

# ROMULUS: Langmuir-Freundlich

ns_A_Ro, K_A_Ro, m_A_Ro = 4.7000, 3.4173e-2, 0.9998

ns_B_Ro, K_B_Ro, m_B_Ro = 2.7714, 3.8944e-1, 1.0941


# REMUS: Langmuir

ns_A_Re, K_A_Re, m_A_Re = 6.0977, 1.6875e-2, 1.0000

ns_B_Re, K_B_Re, m_B_Re = 2.8344, 9.8015e-2, 1.0000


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
# 2.4 Extended Langmuir-Freundlich isotherm (temperature dependent)
# ------------------------------------------------------------

def vant_hoff_K(K_ref, dH, T_iso):

    return K_ref * np.exp((-dH / R) * (1.0 / T_iso - 1.0 / T_ref))


def multicomponent_Langmuir_Freundlich(P_A, P_B, a, T_iso=T_ref):

    P_A = np.maximum(P_A, 1e-12)

    P_B = np.maximum(P_B, 1e-12)

    K_A_T = vant_hoff_K(a["K_A"], dH_A, T_iso)

    K_B_T = vant_hoff_K(a["K_B"], dH_B, T_iso)

    term_A = K_A_T * P_A ** (1.0 / a["m_A"])

    term_B = K_B_T * P_B ** (1.0 / a["m_B"])

    denominator = 1.0 + term_A + term_B

    q_A_eq = (a["ns_A"] * term_A) / denominator

    q_B_eq = (a["ns_B"] * term_B) / denominator

    return q_A_eq, q_B_eq


# ------------------------------------------------------------
# 2.5 Interpolated crossing time on a breakthrough curve
# ------------------------------------------------------------

def crossing_time(t, y, level):

    hit = np.where(y >= level)[0]

    if len(hit) == 0:

        return np.nan

    i = hit[0]

    if i == 0:

        return t[0]

    if y[i] == y[i - 1]:

        return t[i]

    return t[i - 1] + (level - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1])


# ------------------------------------------------------------
# 2.6 Breakthrough simulation function
# ------------------------------------------------------------

def run_breakthrough_sim(
    adsorbent_name,
    T_sim=T,
    P_sim=P,
    u_sim=u_in,
    L_sim=L,
    D_sim=D_column,
    Nz=N_cells,
    t_end=None,
    n_time=N_time,
    rtol_sim=1e-4,
    atol_sim=1e-6,
    stop_at_breakthrough=False
):

    a = adsorbent_parameters[adsorbent_name]

    # Convert pressure to bar
    P_bar_sim = P_sim / 1e5

    # Spatial discretisation
    delta_z = L_sim / Nz

    # Interstitial inlet velocity
    v_in = u_sim / epsilon

    # Adsorption term
    ads_sim = (
        (R * T_sim / P_sim)
        * rho_s
        * (1.0 - epsilon)
        / epsilon
    )

    # Effective diffusivity
    D_e = D_m / tau

    # Linear driving force coefficient
    k_sim = (15.0 * D_e) / (r_p ** 2)

    # Axial dispersion coefficient
    D_L = 0.7 * D_m + v_in * r_p

    # --------------------------------------------------------
    # Equilibrium breakthrough time
    # --------------------------------------------------------

    q_A_feed_eq, q_B_feed_eq = (
        multicomponent_Langmuir_Freundlich(
            0.0,
            P_bar_sim,
            a,
            T_iso=T_sim
        )
    )

    t_b_eq = (
        L_sim / v_in
    ) * (
        1.0 + ads_sim * q_B_feed_eq
    )

    # Simulation horizon: long enough for full breakthrough at
    # any temperature or pressure (cold beds break through later)
    if t_end is None:

        t_end = max(1100.0, 1.6 * t_b_eq)

    # --------------------------------------------------------
    # Initial conditions: bed initially saturated with pure O2
    # --------------------------------------------------------

    y_B_0 = np.zeros(Nz)

    P_A_0 = np.ones(Nz) * P_bar_sim

    P_B_0 = np.zeros(Nz) * P_bar_sim

    q_A_0, q_B_0 = multicomponent_Langmuir_Freundlich(
        P_A_0,
        P_B_0,
        a,
        T_iso=T_sim
    )

    state0 = np.concatenate([
        y_B_0,
        q_A_0,
        q_B_0
    ])

    # --------------------------------------------------------
    # ODE system
    # --------------------------------------------------------

    def ode_rhs(t, state):

        y_B = np.clip(state[0:Nz], 0.0, 1.0)

        y_A = 1.0 - y_B

        q_A = state[Nz:2 * Nz]

        q_B = state[2 * Nz:3 * Nz]

        # Equilibrium adsorption loadings at the operating temperature
        q_A_eq, q_B_eq = multicomponent_Langmuir_Freundlich(
            y_A * P_bar_sim,
            y_B * P_bar_sim,
            a,
            T_iso=T_sim
        )

        # LDF mass transfer rates
        dqA_dt = k_sim * (q_A_eq - q_A)

        dqB_dt = k_sim * (q_B_eq - q_B)

        # Velocity profile at cell faces
        v_faces = np.zeros(Nz + 1)

        v_faces[0] = v_in

        dv_dz = -ads_sim * (dqA_dt + dqB_dt)

        v_faces[1:] = (
            v_in + np.cumsum(dv_dz) * delta_z
        )

        # Nitrogen molar flux
        flux_B = np.zeros(Nz + 1)

        # Inlet: pure N2 feed
        flux_B[0] = v_in

        # Internal faces
        flux_B[1:Nz] = (
            v_faces[1:Nz] * y_B[:-1]
            - D_L * (y_B[1:] - y_B[:-1]) / delta_z
        )

        # Outlet
        flux_B[Nz] = v_faces[Nz] * y_B[-1]

        # Gas-phase nitrogen mass balance
        dyB_dt = (
            -(flux_B[1:] - flux_B[:-1]) / delta_z
            - ads_sim * dqB_dt
        )

        return np.concatenate([
            dyB_dt,
            dqA_dt,
            dqB_dt
        ])

    # --------------------------------------------------------
    # Early stopping event at 5% N2
    # --------------------------------------------------------

    def breakthrough_event(t, state):

        return state[Nz - 1] - 0.05

    breakthrough_event.terminal = True

    breakthrough_event.direction = 1

    # --------------------------------------------------------
    # Solve ODE system
    # --------------------------------------------------------

    t_eval = np.linspace(0.0, t_end, n_time)

    events = breakthrough_event if stop_at_breakthrough else None

    sol = solve_ivp(
        ode_rhs,
        (0.0, t_end),
        state0,
        method="BDF",
        t_eval=t_eval,
        rtol=rtol_sim,
        atol=atol_sim,
        events=events
    )

    if not sol.success:

        raise RuntimeError(
            f"Simulation failed for {adsorbent_name}: {sol.message}"
        )

    # --------------------------------------------------------
    # Extract outlet composition
    # --------------------------------------------------------

    y_B_out = np.clip(
        sol.y[Nz - 1, :],
        0.0,
        1.0
    )

    y_A_out = 1.0 - y_B_out

    # --------------------------------------------------------
    # Calculate 5% N2 breakthrough time
    # --------------------------------------------------------

    if stop_at_breakthrough:

        if len(sol.t_events[0]) > 0:

            t_b_5percent = sol.t_events[0][0]

        else:

            t_b_5percent = np.nan

    else:

        t_b_5percent = crossing_time(sol.t, y_B_out, 0.05)

    return (
        sol.t,
        y_B_out,
        y_A_out,
        t_b_eq,
        t_b_5percent
    )


# ============================================================
# PART 3: BASELINE BREAKTHROUGH SIMULATIONS
# ============================================================

baseline_results = {}

for adsorbent_name in ["Romulus", "Remus"]:

    baseline_results[adsorbent_name] = run_breakthrough_sim(
        adsorbent_name=adsorbent_name,

        # Full-resolution baseline simulation
        Nz=50,
        n_time=500,
        t_end=1100.0,

        rtol_sim=1e-4,
        atol_sim=1e-6,

        stop_at_breakthrough=False
    )


# Extract baseline results

t_Ro, yB_Ro, yA_Ro, teq_Ro, t5_Ro = baseline_results["Romulus"]

t_Re, yB_Re, yA_Re, teq_Re, t5_Re = baseline_results["Remus"]


# 95% N2 breakthrough and mass transfer zone (MTZ) time

t95_Ro = crossing_time(t_Ro, yB_Ro, 0.95)

t95_Re = crossing_time(t_Re, yB_Re, 0.95)

MTZ_Ro = t95_Ro - t5_Ro

MTZ_Re = t95_Re - t5_Re


# ------------------------------------------------------------
# 3.1 Print baseline breakthrough results
# ------------------------------------------------------------

print("\nBASELINE BREAKTHROUGH RESULTS")
print("=" * 60)

print(f"{'Variable':<25}{'Remus':>15}{'Romulus':>15}")

print("-" * 60)

print(
    f"{'Equilibrium time (s)':<25}"
    f"{teq_Re:>15.2f}"
    f"{teq_Ro:>15.2f}"
)

print(
    f"{'5% breakthrough (s)':<25}"
    f"{t5_Re:>15.2f}"
    f"{t5_Ro:>15.2f}"
)

print(
    f"{'95% breakthrough (s)':<25}"
    f"{t95_Re:>15.2f}"
    f"{t95_Ro:>15.2f}"
)

print(
    f"{'MTZ time (s)':<25}"
    f"{MTZ_Re:>15.2f}"
    f"{MTZ_Ro:>15.2f}"
)


# ============================================================
# PART 4: SENSITIVITY ANALYSIS - ROMULUS ONLY
# ============================================================

# ------------------------------------------------------------
# 4.1 Baseline operating conditions
# ------------------------------------------------------------

baseline_values = {

    "Temperature": T,

    "Pressure": P,

    "Inlet velocity": u_in,

    "Column length": L,

    "Column diameter": D_column
}


# ------------------------------------------------------------
# 4.2 Percentage variations
# ------------------------------------------------------------

percentage_variations = np.array([
    -20, -10, 0, 10, 20
])


# ------------------------------------------------------------
# 4.3 Baseline volumetric flow rate
# ------------------------------------------------------------
# For diameter sensitivity, volumetric flow rate is held constant.
#
# Q = u_in * cross-sectional area

A_base = np.pi * D_column ** 2 / 4.0

Q_base = u_in * A_base


# ------------------------------------------------------------
# 4.4 Sensitivity analysis function
# ------------------------------------------------------------

def conduct_sensitivity_analysis_Romulus():

    results = {}

    absolute_times = {}

    adsorbent_name = "Romulus"

    # Baseline breakthrough time
    baseline_tB = baseline_results[adsorbent_name][4]

    if not np.isfinite(baseline_tB) or baseline_tB <= 0:

        raise ValueError(
            "Invalid baseline breakthrough time for Romulus."
        )

    # Loop through each operating variable
    for variable_name, baseline_value in baseline_values.items():

        tB_values = []

        # Loop through each percentage variation
        for percentage in percentage_variations:

            # Reuse baseline result for 0% variation
            if percentage == 0:

                tB_values.append(baseline_tB)

                continue

            # Apply percentage change
            varied_value = baseline_value * (
                1.0 + percentage / 100.0
            )

            # Start with baseline conditions
            T_test = T

            P_test = P

            u_test = u_in

            L_test = L

            D_test = D_column

            # Change only the selected variable
            if variable_name == "Temperature":

                T_test = varied_value

            elif variable_name == "Pressure":

                P_test = varied_value

            elif variable_name == "Inlet velocity":

                u_test = varied_value

            elif variable_name == "Column length":

                L_test = varied_value

            elif variable_name == "Column diameter":

                D_test = varied_value

                # Maintain constant volumetric flow rate
                A_test = np.pi * D_test ** 2 / 4.0

                u_test = Q_base / A_test

            # Run faster Romulus simulation
            # (t_end is chosen automatically from the equilibrium
            #  breakthrough time, so cold beds are fully covered)
            simulation = run_breakthrough_sim(

                adsorbent_name="Romulus",

                T_sim=T_test,

                P_sim=P_test,

                u_sim=u_test,

                L_sim=L_test,

                D_sim=D_test,

                # Reduced numerical resolution
                Nz=20,

                n_time=120,

                # Relaxed solver tolerances
                rtol_sim=1e-3,

                atol_sim=1e-5,

                # Stop at 5% N2 breakthrough
                stop_at_breakthrough=True
            )

            tB_test = simulation[4]

            if not np.isfinite(tB_test):

                print(
                    f"WARNING: no 5% breakthrough found for "
                    f"{variable_name} {percentage:+d}%"
                )

            tB_values.append(tB_test)

        # Convert results into NumPy array
        tB_values = np.array(tB_values, dtype=float)

        # Calculate percentage change from baseline
        percentage_change_tB = (
            (tB_values - baseline_tB)
            / baseline_tB
        ) * 100.0

        results[variable_name] = percentage_change_tB

        absolute_times[variable_name] = tB_values

    return results, absolute_times


# ------------------------------------------------------------
# 4.5 Run Romulus sensitivity analysis
# ------------------------------------------------------------

print("\nRUNNING ROMULUS SENSITIVITY ANALYSIS...")

sensitivity_Ro, sensitivity_times_Ro = conduct_sensitivity_analysis_Romulus()

print("\nRomulus sensitivity analysis completed.")


# ------------------------------------------------------------
# 4.6 Print sensitivity analysis results
# ------------------------------------------------------------

print("\nROMULUS SENSITIVITY ANALYSIS RESULTS")

print("=" * 70)

for variable_name in baseline_values:

    print(f"\n{variable_name}")

    print(
        f"{'Variation (%)':<18}"
        f"{'Breakthrough time (s)':>24}"
        f"{'Breakthrough change (%)':>26}"
    )

    for i, percentage in enumerate(percentage_variations):

        print(
            f"{percentage:<18.1f}"
            f"{sensitivity_times_Ro[variable_name][i]:>24.2f}"
            f"{sensitivity_Ro[variable_name][i]:>26.2f}"
        )


# ============================================================
# PART 5: COMBINED PLOTTING
# ============================================================

# ------------------------------------------------------------
# 5.1 Create four-plot layout
# ------------------------------------------------------------

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 6,
    "figure.titlesize": 11,
})

fig = plt.figure(figsize=(7, 5))

gs = fig.add_gridspec(
    2,
    2,
    height_ratios=[1.0, 1.0],
    width_ratios=[1.0, 1.0],
    hspace=0.35,
    wspace=0.25
)

ax_Ro = fig.add_subplot(gs[0, 0])

ax_Re = fig.add_subplot(
    gs[0, 1],
    sharey=ax_Ro
)

ax_break = fig.add_subplot(gs[1, 0])

ax_sensitivity = fig.add_subplot(gs[1, 1])


# ------------------------------------------------------------
# 5.2 Plot a): Romulus isotherms
# ------------------------------------------------------------

plot_adsorbent(
    ax=ax_Ro,
    plot_title="a) Romulus Model Fitting",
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
# 5.3 Plot b): Remus isotherms
# ------------------------------------------------------------

plot_adsorbent(
    ax=ax_Re,
    plot_title="b) Remus Model Fitting",
    pA_exp=pA_exp_Re,
    nA_exp=nA_exp_Re,
    yerr_A=yerr_A_Re,
    pB_exp=pB_exp_Re,
    nB_exp=nB_exp_Re,
    yerr_B=yerr_B_Re,
    fit_A=fit_A_Re,
    fit_B=fit_B_Re
)


# Isotherm legend inside Remus subplot

handles, labels = ax_Re.get_legend_handles_labels()

ax_Re.legend(
    handles,
    labels,
    loc="best",
    frameon=True,
    framealpha=0.9
)


# ------------------------------------------------------------
# 5.4 Plot c): Breakthrough curves
# ------------------------------------------------------------

# Romulus

ax_break.plot(
    t_Ro,
    yB_Ro,
    color="blue",
    linewidth=2,
    label=f"Romulus (t5% = {t5_Ro:.1f} s)"
)

ax_break.axvline(
    teq_Ro,
    color="blue",
    linestyle="--",
    linewidth=1.2,
    label=f"Romulus equilibrium ({teq_Ro:.1f} s)"
)


# Remus

ax_break.plot(
    t_Re,
    yB_Re,
    color="red",
    linewidth=2,
    label=f"Remus (t5% = {t5_Re:.1f} s)"
)

ax_break.axvline(
    teq_Re,
    color="red",
    linestyle="--",
    linewidth=1.2,
    label=f"Remus equilibrium ({teq_Re:.1f} s)"
)


# 5% breakthrough threshold

ax_break.axhline(
    0.05,
    color="black",
    linestyle=":",
    linewidth=1.2,
    label="5% N2 threshold"
)


ax_break.set_title("c) N2 Breakthrough Curves")

ax_break.set_xlabel("Time (s)")

ax_break.set_ylabel("Outlet N2 Mole Fraction (-)")

ax_break.set_xlim(left=0)

ax_break.set_ylim(0, 1.05)

ax_break.grid(
    True,
    linestyle=":",
    alpha=0.6
)

ax_break.legend(
    loc="best"
)


# ------------------------------------------------------------
# 5.5 Plot d): Romulus sensitivity analysis ONLY
# ------------------------------------------------------------

sensitivity_colours = {

    "Temperature": "tab:blue",

    "Pressure": "tab:orange",

    "Inlet velocity": "tab:green",

    "Column length": "tab:red",

    "Column diameter": "tab:purple"
}


for variable_name in baseline_values:

    colour = sensitivity_colours[variable_name]

    ax_sensitivity.plot(
        percentage_variations,
        sensitivity_Ro[variable_name],
        color=colour,
        linestyle="-",
        marker="o",
        linewidth=1.8,
        markersize=5,
        label=variable_name
    )


# Reference lines

ax_sensitivity.axhline(
    0,
    color="black",
    linestyle="-",
    linewidth=0.8
)

ax_sensitivity.axvline(
    0,
    color="grey",
    linestyle=":",
    linewidth=1
)


# Formatting

ax_sensitivity.set_title(
    "d) Sensitivity Analysis for Romulus Adsorbent"
)

ax_sensitivity.set_xlabel(
    "Change in Operating Variable (%)"
)

ax_sensitivity.set_ylabel(
    "Change in N2 Breakthrough Time (%)"
)

ax_sensitivity.set_xticks(percentage_variations)

ax_sensitivity.grid(
    True,
    linestyle=":",
    alpha=0.6
)

ax_sensitivity.legend(
    loc="best"
)


# ------------------------------------------------------------
# 5.6 Final figure formatting
# ------------------------------------------------------------

fig.subplots_adjust(
    left=0.08,
    right=0.98,
    top=0.96,
    bottom=0.08,
    hspace=0.35,
    wspace=0.25
)


# Save figure

plt.savefig(
    "Combined_Isotherm_Breakthrough_Romulus_Sensitivity_V2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
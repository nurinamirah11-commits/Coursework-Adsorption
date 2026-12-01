
# Separation Coursework 2026/2027
# Group 2
# Static Adsorption Measurements
# Comparison of Romulus and Remus Adsorbents at 303 K


############################################
# 1. IMPORT LIBRARIES
############################################

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


############################################
# 2. EXPERIMENTAL DATA
############################################

# ------------------------------------------
# ROMULUS ADSORBENT
# ------------------------------------------

pA_exp_Ro = np.array([
    0.0000, 8106.000, 20265.000, 247435.650,
    371153.475, 494871.300, 618690.450
]) # Pa

pB_exp_Ro = np.array([
    0.000, 2026.500, 3039.750, 4053.000,
    6079.500, 8106.000, 61909.575, 111356.175,
    173265.750, 247435.650, 321706.875,
    395978.100, 470148.000, 544419.225,
    618690.450
]) # Pa

nA_exp_Ro = np.array([
    0.000, 0.015, 0.035, 0.366,
    0.521, 0.693, 0.815
]) # mol/kg

nB_exp_Ro = np.array([
    0.000, 0.025, 0.038, 0.053, 0.079,
    0.108, 0.562, 0.835, 1.082, 1.295,
    1.482, 1.597, 1.714, 1.795, 1.861
]) # mol/kg


# Convert pressure from Pa to bar

pA_exp_Ro = pA_exp_Ro / 1e5
pB_exp_Ro = pB_exp_Ro / 1e5


# ------------------------------------------
# REMUS ADSORBENT
# ------------------------------------------

pA_exp_Re = np.array([
    0.0000, 33200, 61300, 96100, 143200,
    214800, 355900, 548200, 747900, 859000,
    931700
]) # Pa

pB_exp_Re = np.array([
    0.0000, 63400, 88700, 117500, 162500,
    208500, 303800, 427000, 609500, 776600,
    919000
]) # Pa

nA_exp_Re = np.array([
    0.000, 0.0372, 0.0679, 0.1022, 0.1504,
    0.2138, 0.3455, 0.5089, 0.6830, 0.7679,
    0.8348
]) # mol/kg

nB_exp_Re = np.array([
    0.000, 0.1674, 0.2300, 0.2994, 0.3934,
    0.4848, 0.6450, 0.8280, 1.0588, 1.2249,
    1.3472
]) # mol/kg


# Convert pressure from Pa to bar

pA_exp_Re = pA_exp_Re / 1e5
pB_exp_Re = pB_exp_Re / 1e5


############################################
# 3. DEFINE ISOTHERM MODELS
############################################

# Model 1: Langmuir

def langmuir_single_isotherm(p, ns, K):

    return (ns * K * p) / (1.0 + K * p)


# Model 2: Freundlich

def freundlich_single_isotherm(p, K, m):

    p_safe = np.maximum(p, 1e-9)

    return K * (p_safe ** (1.0/m))


# Model 3: Langmuir-Freundlich

def langmuir_freundlich_single_isotherm(p, ns, K, m):

    p_safe = np.maximum(p, 1e-9)

    return (
        ns * K * (p_safe ** (1.0/m))
    ) / (
        1.0 + K * (p_safe ** (1.0/m))
    )


# Model 4: Dual-Site Langmuir (DSL)

def dual_site_langmuir_isotherm(p, ns1, K1, ns2, K2):

    site1 = (ns1 * K1 * p) / (1.0 + K1 * p)

    site2 = (ns2 * K2 * p) / (1.0 + K2 * p)

    return site1 + site2


############################################
# 4. FITTING ACCURACY FUNCTION
############################################

def fitting_accuracy(n_exp, n_model):

    n_average = np.average(n_exp)

    residuals = n_exp - n_model

    residuals_sq = np.sum(residuals ** 2)

    sum_sq = np.sum((n_exp - n_average) ** 2)

    r_squared = 1.0 - residuals_sq / sum_sq

    RMSD = np.sqrt(residuals_sq / n_exp.size)

    return r_squared, RMSD


############################################
# 5. DEFINE FITTING PROCEDURE
############################################

def fit_isotherm_models(p_exp, n_exp):

    # Dictionary containing fitting functions,
    # initial guesses and parameter bounds.

    model_settings = {

        "Langmuir": {
            "function": langmuir_single_isotherm,
            "p0": [2.0, 0.1],
            "bounds": (
                [1e-6, 1e-8],
                [50.0, np.inf]
            ),
            "maxfev": 20000
        },

        "Freundlich": {
            "function": freundlich_single_isotherm,
            "p0": [0.1, 1.1],
            "bounds": (
                [1e-8, 0.1],
                [50.0, 20.0]
            ),
            "maxfev": 20000
        },

        "Langmuir-Freundlich": {
            "function": langmuir_freundlich_single_isotherm,
            "p0": [2.0, 0.1, 1.0],
            "bounds": (
                [1e-6, 1e-8, 0.1],
                [20.0, np.inf, 20.0]
            ),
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


    # Store fitting results

    results = {}


    # Fit each isotherm model independently

    for model_name, settings in model_settings.items():

        popt, pcov = curve_fit(
            settings["function"],
            p_exp,
            n_exp,
            p0=settings["p0"],
            bounds=settings["bounds"],
            maxfev=settings["maxfev"]
        )

        # Predicted adsorption capacity at experimental pressures

        n_predicted = settings["function"](
            p_exp, *popt
        )

        # Calculate fitting accuracy

        r_squared, RMSD = fitting_accuracy(
            n_exp, n_predicted
        )

        results[model_name] = {

            "parameters": popt,

            "covariance": pcov,

            "R2": r_squared,

            "RMSD": RMSD,

            "function": settings["function"]
        }


    return results


############################################
# 6. FIT BOTH ADSORBENTS
############################################

# ROMULUS

results_Ro_A = fit_isotherm_models(
    pA_exp_Ro, nA_exp_Ro
)

results_Ro_B = fit_isotherm_models(
    pB_exp_Ro, nB_exp_Ro
)


# REMUS

results_Re_A = fit_isotherm_models(
    pA_exp_Re, nA_exp_Re
)

results_Re_B = fit_isotherm_models(
    pB_exp_Re, nB_exp_Re
)


############################################
# 7. PRINT FITTING RESULTS
############################################

def print_fitting_results(adsorbent, results_A, results_B):

    print("\n========================================")
    print(f" {adsorbent.upper()} ADSORBENT")
    print("========================================")


    for model_name in results_A:

        print(f"\n{model_name} Model")

        print(
            f"O2 Parameters: "
            f"{np.array2string(results_A[model_name]['parameters'], precision=5)}"
        )

        print(
            f"N2 Parameters: "
            f"{np.array2string(results_B[model_name]['parameters'], precision=5)}"
        )

        print(
            f"O2 R2 = {results_A[model_name]['R2']:.5f} "
            f"| RMSD = {results_A[model_name]['RMSD']:.5f} mol/kg"
        )

        print(
            f"N2 R2 = {results_B[model_name]['R2']:.5f} "
            f"| RMSD = {results_B[model_name]['RMSD']:.5f} mol/kg"
        )


# Print Romulus results

print_fitting_results(
    "Romulus",
    results_Ro_A,
    results_Ro_B
)


# Print Remus results

print_fitting_results(
    "Remus",
    results_Re_A,
    results_Re_B
)


############################################
# 8. STORE BEST LANGMUIR PARAMETERS
############################################

# Romulus

ns_A_Ro, K_A_Ro = results_Ro_A["Langmuir"]["parameters"]

ns_B_Ro, K_B_Ro = results_Ro_B["Langmuir"]["parameters"]


# Remus

ns_A_Re, K_A_Re = results_Re_A["Langmuir"]["parameters"]

ns_B_Re, K_B_Re = results_Re_B["Langmuir"]["parameters"]


print("\n========================================")
print("BEST MODEL PARAMETERS: LANGMUIR")
print("========================================")

print("\nROMULUS")

print(f"O2: ns = {ns_A_Ro:.4f}, K = {K_A_Ro:.5f} bar-1")

print(f"N2: ns = {ns_B_Ro:.4f}, K = {K_B_Ro:.5f} bar-1")


print("\nREMUS")

print(f"O2: ns = {ns_A_Re:.4f}, K = {K_A_Re:.5f} bar-1")

print(f"N2: ns = {ns_B_Re:.4f}, K = {K_B_Re:.5f} bar-1")


############################################
# 9. PLOTTING ALL ISOTHERM MODELS
############################################

# Experimental uncertainty
# Illustrative assumption: 5% relative uncertainty.
# Replace with actual experimental uncertainties
# if available.

yerr_A_Ro = 0.05 * nA_exp_Ro
yerr_B_Ro = 0.05 * nB_exp_Ro

yerr_A_Re = 0.05 * nA_exp_Re
yerr_B_Re = 0.05 * nB_exp_Re


# Define colours for each component

# Oxygen: Blue colour family

O2_colours = {

    "Langmuir": "#08306B",

    "Freundlich": "#2171B5",

    "Langmuir-Freundlich": "#4292C6",

    "DSL": "#9ECAE1"
}


# Nitrogen: Red colour family

N2_colours = {

    "Langmuir": "#67000D",

    "Freundlich": "#CB181D",

    "Langmuir-Freundlich": "#EF3B2C",

    "DSL": "#FC9272"
}


# Different line styles for each model

model_styles = {

    "Langmuir": "-",

    "Freundlich": "--",

    "Langmuir-Freundlich": "-.",

    "DSL": ":"
}


############################################
# 10. CREATE SMOOTH PRESSURE RANGES
############################################

# Romulus

p_smooth_A_Ro = np.linspace(
    0, max(pA_exp_Ro), 300
)

p_smooth_B_Ro = np.linspace(
    0, max(pB_exp_Ro), 300
)


# Remus

p_smooth_A_Re = np.linspace(
    0, max(pA_exp_Re), 300
)

p_smooth_B_Re = np.linspace(
    0, max(pB_exp_Re), 300
)


############################################
# 11. CREATE SIDE-BY-SIDE PLOTS
############################################

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5.5),
    sharey=True
)


############################################
# LEFT PLOT: ROMULUS
############################################

ax = axes[0]


# Plot O2 models

for model_name, result in results_Ro_A.items():

    fitted_values = result["function"](
        p_smooth_A_Ro,
        *result["parameters"]
    )

    ax.plot(
        p_smooth_A_Ro,
        fitted_values,
        color=O2_colours[model_name],
        linestyle=model_styles[model_name],
        linewidth=2.0,
        label=f'O2 {model_name}',
        zorder=2
    )


# Plot N2 models

for model_name, result in results_Ro_B.items():

    fitted_values = result["function"](
        p_smooth_B_Ro,
        *result["parameters"]
    )

    ax.plot(
        p_smooth_B_Ro,
        fitted_values,
        color=N2_colours[model_name],
        linestyle=model_styles[model_name],
        linewidth=2.0,
        label=f'N2 {model_name}',
        zorder=2
    )


# O2 experimental points

ax.errorbar(
    pA_exp_Ro,
    nA_exp_Ro,
    yerr=yerr_A_Ro,
    fmt='o',
    color='#08306B',
    ecolor='#08306B',
    markersize=5.5,
    markeredgecolor='black',
    markeredgewidth=0.7,
    capsize=5,
    capthick=1.5,
    elinewidth=1.5,
    linestyle='none',
    label='O2 experimental',
    zorder=10
)


# N2 experimental points

ax.errorbar(
    pB_exp_Ro,
    nB_exp_Ro,
    yerr=yerr_B_Ro,
    fmt='s',
    color='#67000D',
    ecolor='#67000D',
    markersize=5.5,
    markeredgecolor='black',
    markeredgewidth=0.7,
    capsize=5,
    capthick=1.5,
    elinewidth=1.5,
    linestyle='none',
    label='N2 experimental',
    zorder=10
)


ax.set_title("Romulus Adsorbent", fontsize=12)

ax.set_xlabel("Pressure [bar]", fontsize=11)

ax.set_ylabel(
    "Equilibrium capacity [mol/kg]",
    fontsize=11
)

ax.set_xlim(left=0)

ax.set_ylim(bottom=0)

ax.grid(
    True,
    linestyle=':',
    alpha=0.5
)


############################################
# RIGHT PLOT: REMUS
############################################

ax = axes[1]


# Plot O2 models

for model_name, result in results_Re_A.items():

    fitted_values = result["function"](
        p_smooth_A_Re,
        *result["parameters"]
    )

    ax.plot(
        p_smooth_A_Re,
        fitted_values,
        color=O2_colours[model_name],
        linestyle=model_styles[model_name],
        linewidth=2.0,
        label=f'O2 {model_name}',
        zorder=2
    )


# Plot N2 models

for model_name, result in results_Re_B.items():

    fitted_values = result["function"](
        p_smooth_B_Re,
        *result["parameters"]
    )

    ax.plot(
        p_smooth_B_Re,
        fitted_values,
        color=N2_colours[model_name],
        linestyle=model_styles[model_name],
        linewidth=2.0,
        label=f'N2 {model_name}',
        zorder=2
    )


# O2 experimental points

ax.errorbar(
    pA_exp_Re,
    nA_exp_Re,
    yerr=yerr_A_Re,
    fmt='o',
    color='#08306B',
    ecolor='#08306B',
    markersize=5.5,
    markeredgecolor='black',
    markeredgewidth=0.7,
    capsize=5,
    capthick=1.5,
    elinewidth=1.5,
    linestyle='none',
    label='O2 experimental',
    zorder=10
)


# N2 experimental points

ax.errorbar(
    pB_exp_Re,
    nB_exp_Re,
    yerr=yerr_B_Re,
    fmt='s',
    color='#67000D',
    ecolor='#67000D',
    markersize=5.5,
    markeredgecolor='black',
    markeredgewidth=0.7,
    capsize=5,
    capthick=1.5,
    elinewidth=1.5,
    linestyle='none',
    label='N2 experimental',
    zorder=10
)


ax.set_title("Remus Adsorbent", fontsize=12)

ax.set_xlabel("Pressure [bar]", fontsize=11)

ax.set_xlim(left=0)

ax.grid(
    True,
    linestyle=':',
    alpha=0.5
)


############################################
# 12. COMMON LEGEND AND FINAL FORMATTING
############################################

# Use one common legend for both plots

handles, labels = axes[0].get_legend_handles_labels()

# Place the legend inside the Remus plot (upper left)
axes[1].legend(
    handles,
    labels,
    loc="upper left",
    fontsize=8,
    frameon=True
)

plt.tight_layout()



plt.tight_layout()

# Save high-resolution figure

plt.savefig(
    "Romulus_vs_Remus_Isotherm_Comparison.pdf",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# Separation Coursework 2026/2027
# Group 2 members:
# Muhammad Daniel Bin Surali (Student ID: 11429231)
# Nurin Amirah Binti Azmi (Student ID: 14539377)
#
# Main objectives: 
# Selecting the optimal adsorbent for oxygen concentrators based on the static measurements and dynamic measurements

# Library required for the codes
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


####################################### Static measurements code ##################################################
# Part 1: Determining the appropriate isotherm model and estimating the isotherm parameters for both adsorbents (ROMULUS and REMUS).
# Experimental Data for Remus Adsorbent at 303K
# Oxygen (A) and Nitrogen (B)

pA_exp_Re = np.array([0.0000, 8106.000, 20265.000, 247435.650, 371153.475, 494871.300, 618690.450]) # Pa
pB_exp_Re = np.array([0.000, 2026.500, 3039.750, 4053.000, 6079.500, 8106.000, 61909.575, 111356.175,
                     173265.750, 247435.650, 321706.875, 395978.100, 470148.000, 544419.225, 618690.450]) # Pa
nA_exp_Re = np.array([0.000, 0.015, 0.035, 0.366, 0.521, 0.693, 0.815]) # mol/kg
nB_exp_Re = np.array([0.000, 0.025, 0.038, 0.053, 0.079, 0.108, 0.562, 0.835, 1.082, 1.295, 1.482, 1.597, 1.714, 1.795, 1.861]) # mol/kg

# Convert pressure from Pa to bar for fitting purposes
pA_exp_Re = pA_exp_Re / 1e5 # Convert to bar
pB_exp_Re = pB_exp_Re / 1e5 # Convert to bar

# Define Single-Component Isotherm Models
# Model 1 : Langmuir Single Isotherm Model
def langmuir_single_isotherm(p, ns, K):
    return (ns * K * p) / (1.0 + K * p)

# Model 2 : Freundlich Single Isotherm Model
def freundlich_single_isotherm(p, K, m):
    p_safe = np.maximum(p, 1e-9)   # avoids problems at p = 0 because without this, the output gives WARNING
    return K * (p_safe ** (1.0/m))

# Model 3 : Langmuir-Freundlich Single Isotherm Model    
def langmuir_freundlich_single_isotherm(p, ns, K, m):
    p_safe = np.maximum(p, 1e-9)   # avoids problems at p = 0 because without this, the output gives WARNING
    return (ns * K * (p_safe ** (1.0/m))) / (1.0 + K * (p_safe ** (1.0/m)))

# Model 4 : Dual-Site Langmuir Isotherm Model (DSL)
def dual_site_langmuir_isotherm(p, ns1, K1, ns2, K2):
    site1 = (ns1 * K1 * p) / (1.0 + K1 * p)
    site2 = (ns2 * K2 * p) / (1.0 + K2 * p)
    return site1 + site2

# Fit the Experimental Data to the Isotherm Models for Remus Adsorbent
# Initial guess for parameters : q_sat is the value a bit higher than experimental data, K usually small value (1e-1) in bar-1, m usually greater than 1
# Adding bounds avoid the absurd values for LF (to be safe)

# Langmuir model fit
popt_A_Langmuir, pcov_A_Langmuir = curve_fit(langmuir_single_isotherm, pA_exp_Re, nA_exp_Re,
    p0=[2.0, 0.1], bounds=([1e-6, 1e-8], [50.0, np.inf]), maxfev=20000)
popt_B_Langmuir, pcov_B_Langmuir = curve_fit(langmuir_single_isotherm, pB_exp_Re, nB_exp_Re,
    p0=[3.0, 0.1], bounds=([1e-6, 1e-8], [50.0, np.inf]), maxfev=20000)

# Freundlich model fit
popt_A_Freundlich, pcov_A_Freundlich = curve_fit(freundlich_single_isotherm, pA_exp_Re, nA_exp_Re,
    p0=[0.1, 1.1], bounds=([1e-8, 0.1], [50.0, 20.0]), maxfev=20000)
popt_B_Freundlich, pcov_B_Freundlich = curve_fit(freundlich_single_isotherm, pB_exp_Re, nB_exp_Re,
    p0=[0.2, 1.2], bounds=([1e-8, 0.1], [50.0, 20.0]), maxfev=20000)

# Langmuir-Freundlich model fit
popt_A_Langmuir_Freundlich, pcov_A_Langmuir_Freundlich = curve_fit(langmuir_freundlich_single_isotherm, pA_exp_Re, nA_exp_Re,
    p0=[2.0, 0.1, 1.0], bounds=([1e-6, 1e-8, 0.1], [20.0, np.inf, 20.0]), maxfev=30000)
popt_B_Langmuir_Freundlich, pcov_B_Langmuir_Freundlich = curve_fit(langmuir_freundlich_single_isotherm, pB_exp_Re, nB_exp_Re,
    p0=[3.0, 0.1, 1.2], bounds=([1e-6, 1e-8, 0.1], [20.0, np.inf, 20.0]), maxfev=30000)

# Dual-Site Langmuir model fit
popt_A_DSL, pcov_A_DSL = curve_fit(dual_site_langmuir_isotherm, pA_exp_Re, nA_exp_Re,
    p0=[1.0, 0.2, 1.5, 0.05], bounds=([1e-6, 1e-8, 1e-6, 1e-8], [20.0, np.inf, 20.0, np.inf]), maxfev=50000)
popt_B_DSL, pcov_B_DSL = curve_fit(dual_site_langmuir_isotherm, pB_exp_Re, nB_exp_Re,
    p0=[1.5, 0.3, 2.0, 0.08], bounds=([1e-6, 1e-8, 1e-6, 1e-8], [20.0, np.inf, 20.0, np.inf]), maxfev=50000)

# Metrics used to determine the fitting accuracy between all models:
def fitting_accuracy(n_exp, n_model):
    n_average = np.average(n_exp)
    residuals = n_exp - n_model
    residuals_sq = np.sum(residuals ** 2)
    sum_sq = np.sum((n_exp - n_average) ** 2)
    r_squared = 1.0 - residuals_sq / sum_sq
    RMSD = np.sqrt(residuals_sq/n_exp.size)
    return (r_squared, RMSD)

# Calculate the adsorption quantities predicted by each model
n_model_A_langmuir = langmuir_single_isotherm(pA_exp_Re, *popt_A_Langmuir)
n_model_B_langmuir = langmuir_single_isotherm(pB_exp_Re, *popt_B_Langmuir)

n_model_A_freundlich = freundlich_single_isotherm(pA_exp_Re, *popt_A_Freundlich)
n_model_B_freundlich = freundlich_single_isotherm(pB_exp_Re, *popt_B_Freundlich)

n_model_A_langmuir_freundlich = langmuir_freundlich_single_isotherm(pA_exp_Re, *popt_A_Langmuir_Freundlich)
n_model_B_langmuir_freundlich = langmuir_freundlich_single_isotherm(pB_exp_Re, *popt_B_Langmuir_Freundlich)

n_model_A_DSL = dual_site_langmuir_isotherm(pA_exp_Re, *popt_A_DSL)
n_model_B_DSL = dual_site_langmuir_isotherm(pB_exp_Re, *popt_B_DSL)

# Calculate the fitting accuracy for each model fit
r_squared_A_langmuir, RMSD_A_langmuir = fitting_accuracy(nA_exp_Re, n_model_A_langmuir)
r_squared_A_freundlich, RMSD_A_freundlich = fitting_accuracy(nA_exp_Re, n_model_A_freundlich)
r_squared_A_langmuir_freundlich, RMSD_A_langmuir_freundlich = fitting_accuracy(nA_exp_Re, n_model_A_langmuir_freundlich)
r_squared_A_DSL, RMSD_A_DSL = fitting_accuracy(nA_exp_Re, n_model_A_DSL)

r_squared_B_langmuir, RMSD_B_langmuir = fitting_accuracy(nB_exp_Re, n_model_B_langmuir)
r_squared_B_freundlich, RMSD_B_freundlich = fitting_accuracy(nB_exp_Re, n_model_B_freundlich)
r_squared_B_langmuir_freundlich, RMSD_B_langmuir_freundlich = fitting_accuracy(nB_exp_Re, n_model_B_langmuir_freundlich)
r_squared_B_DSL, RMSD_B_DSL = fitting_accuracy(nB_exp_Re, n_model_B_DSL)

# Print the fitted parameters and R-squared values (+RMSD) for each model
print("====== REMUS ADSORBENT : STATIC MEASUREMENTS ======")

print("\nLangmuir Model Parameters")
print(f"O2 (A) -> ns: {popt_A_Langmuir[0]:.4f} mol/kg, K: {popt_A_Langmuir[1]:.4e} bar-1")
print(f"N2 (B) -> ns: {popt_B_Langmuir[0]:.4f} mol/kg, K: {popt_B_Langmuir[1]:.4e} bar-1")

print("\nFreundlich Model Parameters")
print(f"O2 (A) -> K: {popt_A_Freundlich[0]:.4e} bar-1, m: {popt_A_Freundlich[1]:.4f}")
print(f"N2 (B) -> K: {popt_B_Freundlich[0]:.4e} bar-1, m: {popt_B_Freundlich[1]:.4f}")

print("\nLangmuir-Freundlich Model Parameters")
print(f"O2 (A) -> ns: {popt_A_Langmuir_Freundlich[0]:.4f} mol/kg, K: {popt_A_Langmuir_Freundlich[1]:.4e} bar-1, m: {popt_A_Langmuir_Freundlich[2]:.4f}")
print(f"N2 (B) -> ns: {popt_B_Langmuir_Freundlich[0]:.4f} mol/kg, K: {popt_B_Langmuir_Freundlich[1]:.4e} bar-1, m: {popt_B_Langmuir_Freundlich[2]:.4f}")

print("\nDual-Site Langmuir Model Parameters")
print(f"O2 (A) -> ns1: {popt_A_DSL[0]:.4f} mol/kg, K1: {popt_A_DSL[1]:.4e} bar-1, "
      f"ns2: {popt_A_DSL[2]:.4f} mol/kg, K2: {popt_A_DSL[3]:.4e} bar-1")
print(f"N2 (B) -> ns1: {popt_B_DSL[0]:.4f} mol/kg, K1: {popt_B_DSL[1]:.4e} bar-1, "
      f"ns2: {popt_B_DSL[2]:.4f} mol/kg, K2: {popt_B_DSL[3]:.4e} bar-1")

# R-Squared Comparison (Goodness of Fit)
print("\nModel Comparison: R2")
print(f"Langmuir Model            : {r_squared_A_langmuir:.5f} (O2), {r_squared_B_langmuir:.5f} (N2)")
print(f"Freundlich Model          : {r_squared_A_freundlich:.5f} (O2), {r_squared_B_freundlich:.5f} (N2)")
print(f"Langmuir-Freundlich Model : {r_squared_A_langmuir_freundlich:.5f} (O2), {r_squared_B_langmuir_freundlich:.5f} (N2)")
print(f"Dual-Site Langmuir Model  : {r_squared_A_DSL:.5f} (O2), {r_squared_B_DSL:.5f} (N2)")

# RMSD Comparison (Error Magnitude)
print("\nModel Comparison: RMSD (mol/kg)")
print(f"Langmuir Model            : {RMSD_A_langmuir:.4f} mol/kg (O2), {RMSD_B_langmuir:.4f} mol/kg (N2)")
print(f"Freundlich Model          : {RMSD_A_freundlich:.4f} mol/kg (O2), {RMSD_B_freundlich:.4f} mol/kg (N2)")
print(f"Langmuir-Freundlich Model : {RMSD_A_langmuir_freundlich:.4f} mol/kg (O2), {RMSD_B_langmuir_freundlich:.4f} mol/kg (N2)")
print(f"Dual-Site Langmuir Model  : {RMSD_A_DSL:.4f} mol/kg (O2), {RMSD_B_DSL:.4f} mol/kg (N2)")

# Best model for Remus: Langmuir (2 parameters, R2 > 0.999 for both gases, saturates, extends to competitive form)
# Store directly the parameters determined in variables to be used in Part 2
ns_A_Re, K_A_Re = popt_A_Langmuir
ns_B_Re, K_B_Re = popt_B_Langmuir

print("\n====== BEST MODEL FOR REMUS: LANGMUIR ======")
print("Parameters value +/- standard error:")
print(f"Oxygen (A)   -> ns = {ns_A_Re:.3f} mol/kg, "
      f"K = {K_A_Re:.4f} bar-1")
print(f"Nitrogen (B) -> ns = {ns_B_Re:.3f} mol/kg, "
      f"K = {K_B_Re:.4f} bar-1")

# Evaluate the static performance of an adsorbent using its Langmuir parameters (can be used for Romulus too)
def evaluate_adsorbent(adsorbent, ns_A, K_A, ns_B, K_B, P_process = 1.0):
    # P_process = operating pressure in bar (100 kPa = 1 bar)

    # Henry constants (initial slope, for low pressure) and selectivity (also at low pressure)
    H_A = ns_A * K_A   # mol/kg/bar for O2
    H_B = ns_B * K_B   # mol/kg/bar for N2
    alpha_low = H_B / H_A

    # Capacity at the operating pressure (1 bar)
    nA_process = langmuir_single_isotherm(P_process, ns_A, K_A)   # mol/kg of O2
    nB_process = langmuir_single_isotherm(P_process, ns_B, K_B)   # mol/kg of N2

    # Selectivity N2/O2 at the operating pressure
    alpha = nB_process / nA_process

    print(f"\n====== STATIC PERFORMANCE: {adsorbent} ======")
    print(f"Henry constant O2 : {H_A:.4f} mol/kg/bar")
    print(f"Henry constant N2 : {H_B:.4f} mol/kg/bar")
    print(f"Selectivity N2/O2 at low pressure : {alpha_low:.2f}")
    print(f"\nO2 capacity at {P_process} bar : {nA_process:.4f} mol/kg")
    print(f"N2 capacity at {P_process} bar : {nB_process:.4f} mol/kg")
    print(f"Selectivity N2/O2 at {P_process} bar   : {alpha:.2f}")

    return {"H_A": H_A, "H_B": H_B, "Selecivity (low P)": alpha_low,
            "nA_op": nA_process, "nB_op": nB_process, "Selectivity (process P)": alpha}


###############################################
# PLOTTING ALL ISOTHERM MODELS FOR O2 AND N2
###############################################

# 1. Experimental uncertainty (mol/kg)
# Replace these zeros with your actual experimental standard
# deviations or measurement uncertainties.
#
# O2 has 7 experimental measurements.
# N2 has 15 experimental measurements.

yerr_A = np.zeros_like(nA_exp_Re)
yerr_B = np.zeros_like(nB_exp_Re)

# Example structure when actual uncertainties are available:
# yerr_A = np.array([0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.03])
# yerr_B = np.array([0.01, 0.01, 0.01, 0.02, 0.02,
#                    0.02, 0.03, 0.03, 0.04, 0.04,
#                    0.04, 0.05, 0.05, 0.05, 0.05])


# 2. Define the pressure range for smooth fitting curves

p_smooth_A = np.linspace(0, max(pA_exp_Re), 300)
p_smooth_B = np.linspace(0, max(pB_exp_Re), 300)


# 3. Define the colours for each component and model

# Oxygen: blue colour family
O2_colours = {
    "Langmuir": "#08306B",
    "Freundlich": "#2171B5",
    "Langmuir-Freundlich": "#4292C6",
    "DSL": "#9ECAE1"
}

# Nitrogen: red colour family
N2_colours = {
    "Langmuir": "#67000D",
    "Freundlich": "#CB181D",
    "Langmuir-Freundlich": "#EF3B2C",
    "DSL": "#FC9272"
}


# 4. Calculate the fitted curves for all models

models_A = {
    "Langmuir": langmuir_single_isotherm(
        p_smooth_A, *popt_A_Langmuir),

    "Freundlich": freundlich_single_isotherm(
        p_smooth_A, *popt_A_Freundlich),

    "Langmuir-Freundlich": langmuir_freundlich_single_isotherm(
        p_smooth_A, *popt_A_Langmuir_Freundlich),

    "DSL": dual_site_langmuir_isotherm(
        p_smooth_A, *popt_A_DSL)
}


models_B = {
    "Langmuir": langmuir_single_isotherm(
        p_smooth_B, *popt_B_Langmuir),

    "Freundlich": freundlich_single_isotherm(
        p_smooth_B, *popt_B_Freundlich),

    "Langmuir-Freundlich": langmuir_freundlich_single_isotherm(
        p_smooth_B, *popt_B_Langmuir_Freundlich),

    "DSL": dual_site_langmuir_isotherm(
        p_smooth_B, *popt_B_DSL)
}


# 5. Create the plot

fig, ax = plt.subplots(figsize=(7, 5))


# OXYGEN EXPERIMENTAL DATA
ax.errorbar(
    pA_exp_Re,
    nA_exp_Re,
    yerr=yerr_A,
    fmt='o',
    color='#08306B',
    markersize=5,
    capsize=3,
    elinewidth=1,
    markeredgecolor='black',
    markeredgewidth=0.5,
    label='O2 experimental',
    zorder=5
)


# NITROGEN EXPERIMENTAL DATA
ax.errorbar(
    pB_exp_Re,
    nB_exp_Re,
    yerr=yerr_B,
    fmt='s',
    color='#67000D',
    markersize=5,
    capsize=3,
    elinewidth=1,
    markeredgecolor='black',
    markeredgewidth=0.5,
    label='N2 experimental',
    zorder=5
)


# 6. Plot all OXYGEN isotherm models

for model_name, fitted_values in models_A.items():

    ax.plot(
        p_smooth_A,
        fitted_values,
        color=O2_colours[model_name],
        linewidth=1.8,
        linestyle='-',
        label=f'O2 {model_name}'
    )


# 7. Plot all NITROGEN isotherm models

for model_name, fitted_values in models_B.items():

    ax.plot(
        p_smooth_B,
        fitted_values,
        color=N2_colours[model_name],
        linewidth=1.8,
        linestyle='--',
        label=f'N2 {model_name}'
    )


# 8. Graph formatting

ax.set_xlabel('Pressure [bar]', fontsize=11)
ax.set_ylabel('Adsorption capacity [mol/kg]', fontsize=11)

ax.set_title(
    'Remus: Comparison of O2 and N2 Isotherm Models at 303 K',
    fontsize=11
)

ax.set_xlim(left=0)
ax.set_ylim(bottom=0)

ax.grid(
    True,
    linestyle=':',
    alpha=0.5
)

ax.legend(
    fontsize=8,
    loc='best',
    frameon=True,
    ncol=2
)

fig.tight_layout()

# Save high-quality figure
fig.savefig(
    'Remus_All_Isotherm_Models.pdf',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

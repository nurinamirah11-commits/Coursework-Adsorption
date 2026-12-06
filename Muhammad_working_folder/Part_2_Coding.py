import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp

# Retrieved informations from coursework briefing:
# Column dimensions
L=0.32                      # m
epsilon=0.32                # (-)
rho=990.0                   # kg/m3
r_p=0.001                   # m

# Properties and constants
tortuosity=3.0          # (-)
D_m=7.481e-5            # m2/s
R=8.314e-5              # m3 bar/mol K

# Operating conditions
T=303.0                     # K
P=(100.0)/100.0             # bar
u_in=4.864e-3               # m/s

# Informations obtained from static measurement:
# Langmuir-Freundlich for Romulus, ns in mol/kg, m no unity and K in bar^-1
ns_A_Ro, K_A_Ro, m_A_Ro = 4.7000, 3.4173e-2, 0.9998 # oxygen
ns_B_Ro, K_B_Ro, m_B_Ro = 2.7714, 3.8944e-1, 1.0941 # nitrogen

# Langmuir for Remus, ns in mol/kg and K in bar^-1 (we can put m=1 if we want to use the same equations for multi-component)
ns_A_Re, K_A_Re, m_A_Re = 6.0977, 1.6875e-2, 1.0000 # oxygen
ns_B_Re, K_B_Re, m_B_Re = 2.8344, 9.8015e-2, 1.0000 # nitrogen

# Reminder : as the values for K are in bar-1, the pressure here is in bar too
def multicomponent_Langmuir_Freundlich(PA, PB, KA, KB, ns,m): # m=1 will reduce to extended Langmuir
    numerator=ns*KB*PB**(1/m)
    denominator=1+KA*PA**(1/m)+KB*PB**(1/m)

    return numerator/denominator

# Discretization
Nz=201
z=np.linspace(0,L,Nz)
dz=z[2]-z[1]


# Constants needed for the numerical model
D_L=0.7*D_m+u_in*r_p                    # Axial diffusion term
u=u_in/epsilon                          # Constant interstitial velocity
beta=(R*T/P)*(rho*(1-epsilon)/epsilon)  # Coefficient for the adsorption term
# Constant in equation Glueckauf (LDF : Linear Driving Force) = 15De/rp^2
D_e = D_m / tortuosity          # m^2/s (effective pore diffusivity)
k_i = (15.0 * D_e) / (r_p ** 2) # 1/s


# Initial and boundary conditions
Nz = len(z)
y_initial = np.ones(Nz)         # All nitrogen before breakthrough
qA_initial = np.zeros(Nz)
qB_initial = np.zeros(Nz)
state0 = np.concatenate((y_initial, qA_initial, qB_initial))


def numerical_model_Ro(t, state):
    y = state[:Nz]
    qA = state[Nz:2*Nz]
    qB = state[2*Nz:]

    dydt = np.zeros(Nz)
    dqAdt = np.zeros(Nz)
    dqBdt = np.zeros(Nz)

    for i in range(Nz):
        PA = P * (1.0 - y[i])
        PB = P * y[i]

        denominator = (1.0
                       + K_A_Ro * PA**(1.0/m_A_Ro)
                       + K_B_Ro * PB**(1.0/m_B_Ro))
        qA_eq = (ns_A_Ro * K_A_Ro * PA**(1.0/m_A_Ro)
                 / denominator)
        qB_eq = (ns_B_Ro * K_B_Ro * PB**(1.0/m_B_Ro)
                 / denominator)

        dqAdt[i] = k_i * (qA_eq - qA[i])
        dqBdt[i] = k_i * (qB_eq - qB[i])

    # Danckwerts-type inlet and zero-gradient outlet boundary conditions
    dydt[0] = 0.0
    dydt[-1] = 0.0

    for i in range(1, Nz - 1):
        term1 = D_L * (y[i+1] - 2.0*y[i] + y[i-1]) / dz**2
        term2 = -u * (y[i+1] - y[i-1]) / (2.0*dz)
        term3 = -beta * dqBdt[i]
        dydt[i] = term1 + term2 + term3

    # Inlet is maintained as pure nitrogen
    y[0] = 1.0

    return np.concatenate((dydt, dqAdt, dqBdt))


solution = solve_ivp(numerical_model_Ro, (0.0, 100.0), state0,
                     method='BDF', rtol=1e-6, atol=1e-8)

print(solution.y)




                    



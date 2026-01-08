import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# === Physical Constants ===
R = 8.314        # J/mol/K
sigma = 5.67e-8  # Stefan-Boltzmann constant
k = 0.4          # von Karman constant
g = 9.81         # Gravity
Pr_T = 0.85      # Turbulent Prandtl number (for Heat)
Sc_T = 0.85      # Turbulent Schmidt number (for Mass)

def vapor_pressure(T_K, A, B, C):
    """
    Calculates Vapor Pressure using Antoine Equation.
    Returns Pa.
    """
    T_C = T_K - 273.15
    if T_C + C == 0: return 0
    Pv_mmHg = 10 ** (A - B / (C + T_C))
    return Pv_mmHg * 133.322  # Convert mmHg to Pa

def air_density(T_K):
    return 353.0 / T_K 

def calculate_aerodynamic_transport(U, z, z0, stability_class, Dp, molecular_val, type='mass'):
    """
    Unified function for Brighton Aerodynamic Model.
    """
    nu = 1.5e-5  # Kinematic viscosity of air (m²/s)
    
    n_values = {'A': 0.108, 'B': 0.112, 'C': 0.120, 'D': 0.142, 'E': 0.203, 'F': 0.253}
    n = n_values.get(stability_class, 0.142)
    U_star = 0.03 * U * (10 / z) ** n
    
    if type == 'mass':
        Transport_Num = nu / molecular_val 
        Turbulent_Num = Sc_T
    else:
        Transport_Num = 0.71 
        Turbulent_Num = Pr_T

    Re0 = U_star * z0 / nu
    
    if Re0 < 0.13:
        f_val = (3.85 * Transport_Num**(1/3) - 1.3)**2 + (Turbulent_Num / k) * np.log(0.13 * Transport_Num)
    elif Re0 > 2:
        f_val = 7.3 * Re0**(0.25) * np.sqrt(Transport_Num) - 5 * Turbulent_Num
    else:
        f_min = (3.85 * Transport_Num**(1/3) - 1.3)**2 + (Turbulent_Num / k) * np.log(0.13 * Transport_Num)
        f_max = 7.3 * 2**(0.25) * np.sqrt(Transport_Num) - 5 * Turbulent_Num
        f_val = f_min + (f_max - f_min) * (Re0 - 0.13) / (1.87)

    gamma_e = 0.5772
    Lambda = (1 / n) + 1 + 2 * np.log(1 + n) - 2 * gamma_e + (k / Turbulent_Num) * (1 + n) * f_val
    X1_val = (n * k**2 * Dp) / (Turbulent_Num * z0 * np.exp(1 / n))

    ln_term = np.log(np.exp(Lambda) * X1_val)
    denom = ln_term**2 + np.pi**2
    
    jbar = (k / Turbulent_Num) * (1 + n) * (
        0.5 - (1 / np.pi) * np.arctan(ln_term / np.pi) + 
        (1 - gamma_e) / denom + 
        (1 + (1 - gamma_e)**2 + (np.pi**2) / 6) * ln_term / denom**2
    )
    
    return jbar * U_star

def heat_fluxes(params, T_puddle, current_time_sec):
    """
    Calculates all heat fluxes for a given time step.
    """
    Ta = params['air_temp_K']
    U = params['U']
    z = params['z']
    z0 = params['z0']
    Dp = params['Dp']
    Pa = params['Pa']
    
    Fs = params.get('Current_Solar_Fs', 0.0) 
    epsilon_air = 0.9 
    F_long_down = epsilon_air * sigma * Ta**4
    emissivity_chem = 0.95
    F_long_up = -emissivity_chem * sigma * T_puddle**4

    Cp_air = 1004 
    rho_air = air_density(Ta)
    Wt_heat = calculate_aerodynamic_transport(U, z, z0, 'D', Dp, 0, type='heat')
    F_sensible = rho_air * Cp_air * Wt_heat * (Ta - T_puddle)

    M_chem = params['chem_MW'] / 1000.0 
    A, B, C = params['antoine_A'], params['antoine_B'], params['antoine_C']
    
    Pv = vapor_pressure(T_puddle, A, B, C)
    if Pv >= Pa: Pv = Pa * 0.999 
    
    Kw = 2.39e-5 
    Kc = Kw * np.sqrt(18.0 / params['chem_MW'])
    Wt_mass = calculate_aerodynamic_transport(U, z, z0, 'D', Dp, Kc, type='mass')
    
    correction = (Pa / Pv) * np.log(1 / (1 - Pv/Pa)) if Pv < Pa else 10.0
    Cs = (M_chem * Pv) / (R * T_puddle)
    Evap_Mass_Flux = Cs * Wt_mass * correction 
    F_evap = -Evap_Mass_Flux * params['chem_Lv'] 

    k_g = 1.5 
    alpha_g = 5e-7 
    t = current_time_sec if current_time_sec > 1 else 1
    F_sub = (k_g * (params['T_ground'] - T_puddle)) / np.sqrt(np.pi * alpha_g * t)
    
    return {
        'Fs': Fs, 'F_long_down': F_long_down, 'F_long_up': F_long_up,
        'F_sensible': F_sensible, 'F_evap': F_evap, 'F_sub': F_sub,
        'Mass_Flux': Evap_Mass_Flux
    }

# --- ALIAS FOR COMPATIBILITY ---
# Ye line zaroori hai kyunke aapki doosri files 'get_energy_fluxes' dhoond rahi hain
get_energy_fluxes = heat_fluxes
vapor_pressure_toluene = vapor_pressure

# === Main Simulation Loop (Testing) ===
# Ye tab chalega jab aap direct is file ko run karein ge
if __name__ == "__main__":
    
    params = {
        'chem_MW': 92.14,      
        'chem_Lv': 351000,     
        'antoine_A': 6.95464,  
        'antoine_B': 1344.8,   
        'antoine_C': 219.48,   
        'rho_liq': 867,        
        'Cp_liq': 1700,        
        'T_boiling': 110.6 + 273.15,
        'air_temp_K': 298.0,
        'T_ground': 298.0,
        'Pa': 101325,
        'U': 5.0,
        'z': 10, 'z0': 0.01,
        'Dp': 10.0, 
        'Current_Solar_Fs': 500.0 
    }

    T_puddle = 298.0 
    depth = 0.05     
    dt = 60          
    duration = 3600  
    
    history_T = []
    history_Depth = []
    times = []

    print("Running Energy Flux Test Simulation...")
    for t in range(0, duration, dt):
        fluxes = heat_fluxes(params, T_puddle, t)
        F_net = sum([fluxes[k] for k in ['Fs', 'F_long_down', 'F_long_up', 'F_sensible', 'F_evap', 'F_sub']])
        
        if depth > 0:
            delta_T = (F_net * dt) / (params['rho_liq'] * params['Cp_liq'] * depth)
            T_puddle += delta_T
        
        if T_puddle > params['T_boiling']:
            T_puddle = params['T_boiling']
        
        evap_depth_loss = (fluxes['Mass_Flux'] * dt) / params['rho_liq']
        depth -= evap_depth_loss
        if depth < 0: depth = 0 

        history_T.append(T_puddle)
        history_Depth.append(depth)
        times.append(t/60)

    fig, ax1 = plt.subplots()
    ax1.set_xlabel('Time (min)')
    ax1.set_ylabel('Pool Temp (K)', color='tab:red')
    ax1.plot(times, history_T, color='tab:red')
    ax2 = ax1.twinx()
    ax2.set_ylabel('Pool Depth (m)', color='tab:blue')
    ax2.plot(times, history_Depth, color='tab:blue', linestyle='--')
    plt.title('Test Run: Toluene Pool Evaporation')
    plt.show()
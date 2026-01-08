import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# --- PACKAGE IMPORT FIX ---
try:
    from .energy_flux_v2 import get_energy_fluxes, vapor_pressure_toluene
except ImportError:
    # Backup for direct execution
    from energy_flux_v2 import get_energy_fluxes, vapor_pressure_toluene

# ==============================================================================
#  MAIN SIMULATION BLOCK
# ==============================================================================
if __name__ == "__main__":
    
    print("Running Tank 2-Phase Leakage Simulation...")

    params = {
        'datetime_obj': datetime(1984, 9, 17, 13, 0),
        'latitude_deg': 40.0,
        'longitude_deg': -75.0,
        'cloudiness_index_day': 0,
        'timezone_offset_hrs': -5,
        'air_temp_K': 21.3 + 273.15,
        'humidity': 0.5,
        'U': 3.9,
        'z': 3,
        'z0': 0.0004,
        'Puddle_area': 0.657,
        'Dp': np.sqrt(0.657),
        'toluene_MW': 92.14,
        'toluene_Lv': 351000,
        'Pa': 101325,
        'surface_type': 'land',
        'solid_type': 'default_soil',
        'T_substrate': 21.3 + 273.15,
        'T_boiling': 110.6 + 273.15,
        'Initial_T_puddle': 21.3 + 273.15,
        'rho': 867,
        'Cp': 1700,
        'depth': 0.023,
        'time_step': 0.5,
        'simulation_duration': 3600,
        'puddle_radius': None,
        'ri_list': [],
        'tau_list': [],
    }

    T_puddle = params['Initial_T_puddle']
    Fs_list, F_long_down_list, F_long_up_list, F_sensible_list = [], [], [], []
    F_evap_list, F_substrate_list, F_net_list, F_total_list, evap_rate_list = [], [], [], [], []

    QT_list, Qe_list, Ul_list, delta_T_list, aerosol_mass_list = [], [], [], [], []
    rpi_list, delta_Tp_list, Dp_list, Ap_list = [], [], [], []

    QT_list, Qe_list, Tt_list, Mliq_list = [], [], [], []

    Ul, Tp, rp, Mp = 0.0, 300, 0.1, 0.0

    C_dis = 0.6
    zeta_h = 0.06
    Ah = 0.25 * np.pi * zeta_h**2
    rho_l, rho_v = 867, 3.0
    alpha_w, delta_w, Ta, Tt = 20, 0.02, 300, 400
    T_boil = 383.15
    Pa, cpl = 101325, 1700
    toluene_Lv, rho_p, cpl_p, dp = 351000, rho_l, cpl, 0.01
    Vl, Vt, rt = 10, 20, 2.5
    Atank = np.pi * rt**2
    hl = Vl / Atank
    Atw = 2 * np.pi * rt * hl
    M_liq = rho_l * Vl

    rp_list = [rp]
    tau_list = []
    Ap_max, Ap_current = 1000, 1

    g = 9.81
    pi = np.pi
    times = np.arange(0, params['simulation_duration'], params['time_step'])
    dt = params['time_step']

    discharge_model = 'simple_hole'  # Options: 'simple_hole', 'short_pipe', 'long_pipe'
    lp = 0.05  # effective pipe length (m), adjust if needed

    ecs = vapor_pressure_toluene(Tt)
    v_g, v_l = 1 / rho_v, 1 / rho_l
    Ph = ecs + hl * rho_l * g if ecs > Pa else Pa + hl * rho_l * g
    X_max = Ph * cpl * Tt * (v_g - v_l) / toluene_Lv
    X_max = np.clip(X_max, 0, 1.0)

    for t in times:
        ecs = vapor_pressure_toluene(Tt)
        v_g, v_l = 1 / rho_v, 1 / rho_l
        chi_0 = (cpl * (Tt - T_boil)) / toluene_Lv
        chi_0 = np.clip(chi_0, 0, 1.0)
        v_eff = chi_0 * (v_g - v_l) + v_l
        rho_eff = 1 / v_eff
        Vl = v_eff * M_liq
        Vl = max(Vl, 1e-3) 
        hl = Vl / Atank

        Ph = ecs + hl * rho_l * g if ecs > Pa else Pa + hl * rho_l * g

        # === Compute QT based on model selection
        if discharge_model == 'simple_hole':
            QT = Ah * C_dis * np.sqrt(2 * (Ph - Pa) * rho_eff)

        elif discharge_model == 'short_pipe' and lp <= 0.1:
            le = 0.1  # effective pipe length (m), you may adjust
            NF = (v_l * toluene_Lv**2) / (2 * (Ph - Pa) * C_dis**2 * (v_g - v_l)**2 * Tt * cpl) + lp / le
            QT = (Ah * toluene_Lv / (v_g - v_l)) * np.sqrt(1 / (NF * Tt * cpl))

        elif discharge_model == 'long_pipe' and lp > 0.1:
            F = 0.9  # empirical correction factor (typical range 0.8–1.2)
            QT = (Ah * F * toluene_Lv) / ((v_g - v_l) * np.sqrt(Tt * cpl))

        else:
            raise ValueError(f"Incorrect discharge model: {discharge_model} for pipe length {lp}")

        Qe = QT * chi_0
        FHw = (alpha_w * Vl * (Ta - Tt)) / (delta_w * Vt)
        dUldt = Qe * toluene_Lv + FHw * (2 * np.pi * rt * hl)
        Ul += dUldt * dt
        delta_T = (dUldt / (rho_l * cpl * Vl)) * dt
        
        # print(Qe * toluene_Lv, FHw * (2 * np.pi * rt * hl), delta_T)
        
        Tt = max(Tt + delta_T, T_boil)

        if chi_0 < 1.0 and Tt >= T_boil:
            vapor_mass = QT * dt * chi_0
            aerosol_mass = QT * dt * (1 - chi_0)
            M_liq -= (vapor_mass + aerosol_mass)

        elif chi_0 >= 1.0 and Tt >= T_boil:
            vapor_mass = QT * dt
            aerosol_mass = 0.0
            M_liq -= (vapor_mass + aerosol_mass)
        
        M_liq = max(M_liq, 1e-3) 

        # Store results
        QT_list.append(QT)
        Qe_list.append(Qe)
        Tt_list.append(Tt)
        Mliq_list.append(M_liq)


    # Plotting the results
    plt.figure(figsize=(12, 8))
    plt.subplot(3, 1, 1)
    plt.plot(times / 3600, QT_list, label='QT (kg/s)', color='blue')
    plt.plot(times / 3600, Qe_list, label='Qe (kg/s)', color='orange')
    plt.xlabel('Time (hours)')  
    plt.ylabel('Values')
    plt.title('Leakage Simulation Results')
    plt.legend()
    plt.grid()

    plt.subplot(3, 1, 2)
    plt.plot(times / 3600, [Tt for Tt in Tt_list], label='Tt (°C)', color='green')
    plt.xlabel('Time (hours)')
    plt.ylabel('Temperature (°C)')  
    plt.title('Temperature of Toluene Over Time')
    plt.legend()
    plt.grid()
    plt.subplot(3, 1, 3)
    plt.plot(times / 3600, Mliq_list, label='M_liq (kg)', color='red')
    plt.xlabel('Time (hours)')  
    plt.ylabel('Mass of Liquid Toluene (kg)')
    plt.title('Mass of Liquid Toluene Over Time')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
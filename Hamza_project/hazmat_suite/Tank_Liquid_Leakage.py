import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
#  MAIN SIMULATION BLOCK
# ==============================================================================
if __name__ == "__main__":
    
    print("Running Tank Liquid Leakage Simulation...")

    # --- Constants ---
    g = 9.81  # m/s²
    pi = np.pi

    # --- Time parameters ---
    dt = 1  # s
    total_time = 3600  # 1 hour
    times = np.arange(0, total_time + dt, dt)

    # --- Initial values and tank parameters ---
    QT_list = []
    Qe_list = []
    Ul_list = []
    delta_T_list = []
    rp_list = []
    delta_Tp_list = []

    # Initial Conditions
    Ul = 0.0  # Initial internal energy (J)
    Tp = 300  # Initial puddle temperature (K)
    rp = 0.5  # Initial puddle radius (m)
    Mp = 5.0  # Puddle mass (kg)

    # Tank and fluid properties
    C_dis = 0.6
    Ah = 0.01
    zeta_h = 0.3
    hl = 1.5
    rho_l = 867
    rho_v = 3.0
    ecs = 101325
    Pa = 101325
    Lc = 225000
    alpha_w = 20
    delta_w = 0.01
    Atw = 4.0 # Wall area (m²)
    Ta = 294.15
    Tt = 310.15
    cpl = 1700
    toluene_Lv = 351000  # J/kg
    rho_p = rho_l
    cpl_p = cpl
    dp = 0.01  # puddle depth
    Vl = 7 # Initial liquid volume (m³)
    Vt = 8.0 # Tank volume (m³)
    rp = 2  # Initial puddle radius (m)
    Atank = (rp**2)  # Cross-sectional area of the tank

    for t in times:
        # Effective hole area and head pressure
        Af = Ah if hl >= zeta_h else Ah * (hl / zeta_h)
        Ph = ecs + hl * rho_l * g if ecs > Pa else Pa + hl * rho_l * g

        # Update discharge
        QT = C_dis * Af * np.sqrt(2 * (Ph - Pa) * rho_l)
        Qe = QT * rho_v / (rho_l - rho_v)

        # Wall heat flux
        FHw = (alpha_w * Vl * (Ta - Tt)) / (delta_w * Vt)

        # Energy and temperature updates
        dUldt = Qe * Lc + FHw * Atw
        Ul += dUldt * dt
        delta_T = (dUldt / (rho_l * cpl * Vl)) * dt

        # Update liquid height and pressure
        mass_loss = QT * dt
        Vl -= mass_loss / rho_l
        Vl = max(Vl, 0)
        hl = Vl / Atank

        # Δrp (Equation 2.52)
        delta_rp = (1 / rp) * np.sqrt((2 * g * Mp) / (pi * rho_l)) * dt
        rp += delta_rp

        # ΔTp (corrected Equation 2.54)
        fluxes_sum = FHw  # Assuming only FHw for now, others like FG can be added
        delta_Tp = ((1 / (rho_p * cpl_p * dp)) * (fluxes_sum + (QT * (Tt - Tp) / Mp))) * dt
        Tp += delta_Tp

        # Store results
        QT_list.append(QT)
        Qe_list.append(Qe)
        Ul_list.append(Ul)
        delta_T_list.append(delta_T)
        rp_list.append(rp)
        delta_Tp_list.append(delta_Tp)

    # --- Plot results ---
    plt.figure(figsize=(12, 6))
    plt.plot(times / 60, QT_list, label="QT (kg/s)")
    plt.plot(times / 60, Qe_list, label="Qe (kg/s)")
    plt.plot(times / 60, delta_T_list, label="ΔT liquid (K)")
    plt.plot(times / 60, rp_list, label="Puddle radius (m)")
    plt.plot(times / 60, delta_Tp_list, label="ΔTp (K)")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Values")
    plt.title("Tank Liquid Leak Simulation (ALOHA-based, 1 hour)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
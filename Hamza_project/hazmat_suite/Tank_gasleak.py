import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
#  HELPER FUNCTIONS (Reusable)
# ==============================================================================

def compute_Z(Tt, V_m, A_prime, B_prime, R):
    """
    Computes compressibility factor Z using Redlich-Kwong-like equation.
    """
    term1 = 1 / (1 - (B_prime / V_m))
    term2 = A_prime / (R * Tt**1.5 * V_m * (1 + (B_prime / V_m)))
    Z = term1 - term2
    return Z

# ==============================================================================
#  MAIN SIMULATION BLOCK
# ==============================================================================
if __name__ == "__main__":
    
    print("Running Tank Gas Leak Simulation...")

    # --- Constants and Gas Properties (Methane as example) ---
    R = 8.314  # J/mol/K
    Tc = 190.6  # K
    Pc = 4599000  # Pa
    Tt = 300.0  # K, initial tank temp
    M_gas = 16.04  # g/mol
    V_tank = 5.0  # m³
    m_gas = 50.0  # kg initial gas mass
    Pa = 101325  # Atmospheric pressure
    gamma = 1.31
    C_dis = 0.6
    r_h = 0.01  # m
    r_t = 1.0   # m
    A_h = np.pi * r_h**2

    # --- A' and B' Constants ---
    A_prime = 0.4278 * (R**2 * Tc**2.5 / Pc)
    B_prime = 0.0867 * R * Tc / Pc

    # --- Compute beta_c and Rc ---
    L_h = 2 * r_h
    L_t = 2 * r_t
    beta_c = L_h / L_t

    # Determine critical pressure ratio Rc
    if beta_c > 0.2:
        Rc = (2 / (gamma + 1)) ** (gamma / (gamma - 1))
    else:
        from scipy.optimize import fsolve
        def Rc_small(Rc):
            lhs = Rc ** ((1 - gamma) / gamma) + (gamma - 1) / 2 * beta_c**4 * Rc**(2 / gamma)
            rhs = (gamma + 1) / 2
            return lhs - rhs
        
        Rc = fsolve(Rc_small, 0.5)[0]

    # --- Time setup ---
    dt = 1.0  # seconds
    duration = 300  # seconds
    time_steps = int(duration / dt)

    # --- Lists for plotting ---
    flowrate_list = []
    mass_list = []
    temp_list = []
    pressure_list = []
    time_list = []

    # --- Time Simulation ---
    for t in range(time_steps):

        # Calculate molar volume
        n_mol = (m_gas * 1000) / M_gas  # mol
        V_m = V_tank / n_mol            # m³/mol

        # Calculate Pressure using Z factor
        Z = compute_Z(Tt, V_m, A_prime, B_prime, R)
        Pt = (Z * R * Tt) / V_m
        Rp = Pa / Pt
        rho_g = Pt * M_gas / (Z * R * Tt * 1000)

        # Flow condition (Choked vs Unchoked)
        if Rp < Rc:  # Choked
            QT = C_dis * A_h * np.sqrt(rho_g * Pt * gamma * (2 / (gamma + 1)) ** ((gamma + 1) / (gamma - 1)))
        else:  # Unchoked
            argument = 2 * rho_g * Pt * gamma / (gamma - 1) * ((Rp) ** (2 / gamma) - (Rp) ** ((gamma + 1) / gamma))
            if argument > 0:
                QT = C_dis * A_h * np.sqrt(argument)
            else:
                QT = 0  # No flow or backflow

        # Update Mass
        m_gas -= QT * dt
        m_gas = max(m_gas, 1e-3)

        # Update Temp using adiabatic expansion assumption for next step
        n_mol_next = (m_gas * 1000) / M_gas
        V_m_next = V_tank / n_mol_next
        Z_next = compute_Z(Tt, V_m_next, A_prime, B_prime, R)
        Pt_next = (Z_next * R * Tt) / V_m_next

        Tt = Tt * (Pt / Pt_next) ** ((1 - gamma) / gamma)

        # Store for plotting
        flowrate_list.append(QT)
        mass_list.append(m_gas)
        temp_list.append(Tt)
        pressure_list.append(Pt)
        time_list.append(t * dt)

    # --- Plot ---
    plt.figure(figsize=(12, 8))
    plt.subplot(4, 1, 1)
    plt.plot(time_list, flowrate_list, label="Mass Flow Rate Q(t) [kg/s]", color='blue')
    plt.ylabel("Flow rate")
    plt.legend()
    plt.grid()

    plt.subplot(4, 1, 2)
    plt.plot(time_list, mass_list, label="Mass of Gas [kg]", color='red')
    plt.ylabel("Mass [kg]")
    plt.legend()
    plt.grid()

    plt.subplot(4, 1, 3)
    plt.plot(time_list, np.array(pressure_list)/101325, label="Tank Pressure [Pa]", color='orange')
    plt.xlabel("Time [s]")
    plt.ylabel("Pressure")
    plt.legend()
    plt.grid()

    plt.subplot(4, 1, 4)
    plt.plot(time_list, temp_list, label="Tank Temperature [K]", color='green')
    plt.xlabel("Time [s]")
    plt.ylabel("Temperature")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
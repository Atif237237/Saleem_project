import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# ==============================================================================
#  HELPER FUNCTIONS (Reusable)
# ==============================================================================

def friction_factor(epsilon, d_p):
    """Calculates friction factor using a simplified approximation."""
    return 0.25 / (0.75 - np.log10(epsilon / d_p))**2

def compute_beta(Kf, Kh, tau_p, Gamma):
    """Computes beta factor for Wilson model."""
    term = (1 + (Kh**2) / (Kf * Gamma))**1.5 - 1
    beta = (2 / 3) * tau_p * Kf * Gamma**1.5 * Kh**-3 * term
    return beta

def v_ir_residual(v_ir, Kf, c, gamma, v_ia):
    """Residual function for fsolve to find interface velocity."""
    term1 = (c**2 - gamma * v_ir**2) / (gamma * v_ir**2)
    term2 = (c**2 - gamma * v_ia**2) / (gamma * v_ia**2)
    term3 = 2 * np.log(v_ir / v_ia)
    return 1 / Kf - (term1 - term2 + term3)

# ==============================================================================
#  MAIN SIMULATION BLOCK
# ==============================================================================
if __name__ == "__main__":
    
    print("Running Pipe Gas Leak Simulation...")

    # --- Constants and Pipe Properties ---
    R = 8314.5  # J/kmol/K, universal gas constant
    MW = 16.04  # kg/kmol for Methane
    Rj = R / MW  # specific gas constant for methane (J/kg/K)
    gamma = 1.31  # specific heat ratio for methane
    Tg = 320.0  # initial gas temperature (K)
    Ta = 298.15  # ambient temperature (K)
    Po = 5e6  # initial pipe pressure (Pa)
    Pa = 1.013e5  # atmospheric pressure (Pa)
    rho_r = Po / (Rj * Tg)  # initial gas density (ideal gas assumption)
    P_r = 5e6  # reference pressure (Pa)

    # --- Pipe and Hole Geometry ---
    r_p = 0.05  # pipe radius (m)
    d_p = 2 * r_p  # pipe diameter (m)
    Lp = 200.0  # pipe length (m)
    A_p = np.pi * r_p**2
    r_h = 0.003  # hole radius (m)
    A_h = np.pi * r_h**2

    # --- Pipe Roughness and Friction Factor ---
    epsilon = 0.0001  # roughness (m), typical smooth pipe
    
    # Calculate derived parameters
    mu = friction_factor(epsilon, d_p)
    Gamma = ((gamma + 1) / 2) ** ((gamma + 1) / (gamma - 1))

    # Initial mass flow rate Q0
    Q0 = Po * A_h * np.sqrt((gamma * MW) / (Gamma * R * Tg))

    M0 = (Po * A_p * Lp) / (Rj * Tg)  # kg
    mass_leaked = 0

    Mt = M0  # initial mass in the pipe

    # --- Time Simulation Parameters ---
    v_ir_guess = 1.0  # initial guess for v_ir
    dt = 60
    times = np.arange(0, 3600, dt)  # simulate for 1 hour with 60s steps

    Q_T = []
    q_t = []
    T_g = []
    Pia = []
    vi = []
    M_remaining = []

    for t in times:
        # Speed of sound and coefficients
        c = np.sqrt(gamma * Rj * Tg)
        Kf = d_p / (gamma * mu * Lp)
        Kh = A_h / A_p
        tau_p = Lp / c
        beta = compute_beta(Kf, Kh, tau_p, Gamma)

        # Mass conservation factor
        alpha = Mt / (beta * Q0)

        # Time-dependent flow rate Qt (Wilson exponential decay)
        Qt = (Q0 / (1 + alpha)) * (np.exp(-t / (alpha**2 * beta)) + alpha * np.exp(-t / beta))
        mass_leaked += Qt * dt
        
        # Interface velocities and pressures
        v_ia = c / gamma
        v_ir = fsolve(v_ir_residual, v_ir_guess, args=(Kf, c, gamma, v_ia))[0]

        P_ia = (v_ir / v_ia) * (P_r - 0.5 * rho_r * v_ir**2)  # Pa
        Tf = Tg * (Pa / P_ia) ** ((gamma - 1) / gamma)
        rho_ia = rho_r * (P_ia / P_r)  # kg/m³
        Q_t = A_p * rho_ia * v_ia  # kg/s

        Mt = M0 - mass_leaked
        
        # Update state for next iteration
        Po = Mt * Rj * Tf / (A_p * Lp)  # update pressure in the pipe
        P_r = Po
        rho_r = P_r / (Rj * Tf)  # update gas density
        Tg = Tf  # Update gas temperature
        v_ir_guess = v_ir
        
        # Store values
        M_remaining.append(Mt)
        Q_T.append(Qt)
        T_g.append(Tg)
        q_t.append(Q_t)
        Pia.append(P_ia)
        vi.append(v_ir)

    # --- Plotting ---
    plt.figure(figsize=(12, 10))

    # Top-left: Qt
    plt.subplot(3, 2, 1)
    plt.plot(times / 60, Q_T, label='Wilson Qt (kg/s)', color='blue')
    plt.xlabel('Time (minutes)')
    plt.ylabel('Qt')
    plt.title('Wilson Model Flow Rate Q(t)')
    plt.grid(True)
    plt.legend()

    # Top-right: q_t
    plt.subplot(3, 2, 2)
    plt.plot(times / 60, q_t, label='Interface Q (kg/s)', color='green')
    plt.xlabel('Time (minutes)')
    plt.ylabel('q_t')
    plt.title('Interface Mass Flow Rate Q (Ap·ρ·v)')
    plt.grid(True)
    plt.legend()

    # Bottom-left: Temperature
    plt.subplot(3, 2, 3)
    plt.plot(times / 60, T_g, label='Exit Gas Temperature (K)', color='purple')
    plt.xlabel('Time (minutes)')
    plt.ylabel('Temperature (K)')
    plt.title('Gas Exit Temperature Tf Over Time')
    plt.grid(True)
    plt.legend()

    # Bottom-right: Remaining Mass
    plt.subplot(3, 2, 4)
    plt.plot(times / 60, M_remaining, label='Remaining Gas Mass (kg)', color='orange')
    plt.xlabel('Time (minutes)')
    plt.ylabel('Mass')
    plt.title('Remaining Gas in Pipe')
    plt.grid(True)
    plt.legend()

    # Middle-right: Interface Pressure
    plt.subplot(3, 2, 5)
    plt.plot(times / 60, Pia, label='Interface Pressure (Pa)', color='red')
    plt.xlabel('Time (minutes)')
    plt.ylabel('Pressure (Pa)')
    plt.title('Interface Pressure Pia Over Time')
    plt.grid(True)
    plt.legend()

    # Bottom-right: Remaining Mass
    plt.subplot(3, 2, 6)
    plt.plot(times / 60, vi, label='Interface Velocity (m/s)', color='brown')
    plt.xlabel('Time (minutes)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Interface Velocity Over Time')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()
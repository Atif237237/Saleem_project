import numpy as np
import matplotlib.pyplot as plt

# von Kármán constant
k = 0.4

# ==============================================================================
#  HELPER FUNCTIONS (Reusable)
# ==============================================================================

def obukhov_length(z0, stability_class):
    stability_class = stability_class.upper()
    if stability_class == 'A':
        return -11.4 * z0**0.10
    elif stability_class == 'B':
        return -26.0 * z0**0.17
    elif stability_class == 'C':
        return -123.0 * z0**0.30
    elif stability_class == 'D':
        return float('inf')
    elif stability_class == 'E':
        return 123.0 * z0**0.30
    elif stability_class == 'F':
        return 26.0 * z0**0.17
    else:
        raise ValueError(f"Invalid stability class: {stability_class}")

def psi_zeta(zeta): 
    # Applies stability correction to the log-law wind equation.
    if zeta < 0:
        a = (1 - 15 * zeta) ** 0.25
        return 2 * np.log((1 + a) / 2) + np.log((1 + a**2) / 2) - 2 * np.arctan(a) + (np.pi / a)
    elif zeta == 0:
        return 0
    else:
        return -4.7 * zeta

def stability_exponent(stability_class):
    # Assigns power-law exponents (n) for each class
    n_values = {
        'A': 0.108,
        'B': 0.112,
        'C': 0.120,
        'D': 0.142,
        'E': 0.203,
        'F': 0.253
    }
    stability_class = stability_class.upper()
    if stability_class not in n_values:
        raise ValueError(f"Invalid stability class: {stability_class}")
    return n_values[stability_class]

def friction_velocity(U_user, z_user, stability_class):
    n = stability_exponent(stability_class)
    return 0.03 * U_user * (10 / z_user)**n

def wind_speed_profile(z_user, z0, U_user, stability_class, gas_type="neutrally_buoyant"):
    """
    Computes wind speed profile U(z) for Gaussian (log-law) or Dense (power-law) gas.
    """
    stability_class = stability_class.upper()
    U_profile = []

    if gas_type.lower() == "neutrally_buoyant":
        L = obukhov_length(z0, stability_class)
        u_star = friction_velocity(U_user, z_user, stability_class)

        for z in [z_user]:
            zeta = z / L if not np.isinf(L) else 0
            psi = psi_zeta(zeta)
            Uz = (u_star / k) * (np.log((z + z0) / z0) + psi)
            U_profile.append(Uz)

    elif gas_type.lower() == "dense":
        n = stability_exponent(stability_class)
        for z in [z_user]:
            Uz = U_user * (z / z0) ** n
            U_profile.append(Uz)

    else:
        raise ValueError("Invalid gas_type. Choose 'neutrally_buoyant' or 'dense'.")

    return np.array(U_profile)


# ==============================================================================
#  MAIN EXECUTION BLOCK
# ==============================================================================
if __name__ == "__main__":
    
    print("Running Wind Profile Test...")

    # Parameters
    z0 = 0.03             # Surface roughness (m)
    U_user = 3.0           # Wind speed at reference height
    z_user = 10           # Reference height (m)
    stability_class = 'D'  # Pasquill class

    U_values = wind_speed_profile(z_user, z0, U_user, stability_class)

    # Plotting
    plt.figure(figsize=(8, 5))
    plt.plot(U_values, [z_user], marker='o', label=f"Class {stability_class}")
    plt.xlabel("Wind Speed U(z) [m/s]")
    plt.ylabel("Height z [m]")
    plt.title("Wind Speed Profile with Stability Correction (ALOHA)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"Calculated U values: {U_values}")
# Imports
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
from datetime import datetime

# --- PACKAGE IMPORT FIX ---
# Pura code same hai, bas ye dot (.) lagaya hai taake package ke andar file mil jaye
try:
    from .stability_class import get_stability_class
except ImportError:
    # Agar aap is file ko folder ke bahar nikal kar chalayen to ye backup hai
    from stability_class import get_stability_class


# --- Dispersion Coefficients (SAME AS BEFORE) ---
DISPERSION_COEFFICIENTS = {
    'A': {
        'BOTH': {"sx1": 0.02, "sx2": 1.22, "sy1": 0.22, "sy2": 0.0001},
        'RURAL': {"sz1": 0.2, "sz2": 0, "sz3": 0},
        'URBAN': {"sz1": 0.24, "sz2": 0.001, "sz3": 0.5}
    },
    'B': {
        'BOTH': {"sx1": 0.02, "sx2": 1.22, "sy1": 0.16, "sy2": 0.0001},
        'RURAL': {"sz1": 0.12, "sz2": 0, "sz3": 0},
        'URBAN': {"sz1": 0.24, "sz2": 0.001, "sz3": 0.5}
    },
    'C': {
        'BOTH': {"sx1": 0.02, "sx2": 1.22, "sy1": 0.11, "sy2": 0.0001},
        'RURAL': {"sz1": 0.08, "sz2": 0.0002, "sz3": -0.5},
        'URBAN': {"sz1": 0.2, "sz2": 0, "sz3": 0}
    },
    'D': {
        'BOTH': {"sx1": 0.04, "sx2": 1.14, "sy1": 0.08, "sy2": 0.0001},
        'RURAL': {"sz1": 0.06, "sz2": 0.0015, "sz3": -0.5},
        'URBAN': {"sz1": 0.14, "sz2": 0.0003, "sz3": -0.5}
    },
    'E': {
        'BOTH': {"sx1": 0.17, "sx2": 0.97, "sy1": 0.06, "sy2": 0.0001},
        'RURAL': {"sz1": 0.03, "sz2": 0.0003, "sz3": -1},
        'URBAN': {"sz1": 0.08, "sz2": 0.0015, "sz3": -0.5}
    },
    'F': {
        'BOTH': {"sx1": 0.17, "sx2": 0.97, "sy1": 0.04, "sy2": 0.0001},
        'RURAL': {"sz1": 0.016, "sz2": 0.0003, "sz3": -1},
        'URBAN': {"sz1": 0.08, "sz2": 0.0015, "sz3": -0.5}
    }
}

# --- Wind Profile ---
def wind_profile(U_ref, z, z_ref, stability_class):
    exponents = {'A': 0.108, 'B': 0.112, 'C': 0.120, 'D': 0.142, 'E': 0.203, 'F': 0.253}
    n = exponents[stability_class.upper()]
    return U_ref * (z / z_ref) ** n

# --- Sigma Functions ---
def sigma_x(x, sx1, sx2): return sx1 * (x ** sx2)
def sigma_y(x, sy1, sy2): return (sy1 * x) / np.sqrt(1 + sy2 * x)
def sigma_z(x, sz1, sz2, sz3): return sz1 * x * (1 + sz2 * x) ** sz3

def get_sigmas(x, stability_class, roughness):
    stability_class = stability_class.upper()
    roughness = roughness.upper()
    both = DISPERSION_COEFFICIENTS[stability_class]['BOTH']
    sz = DISPERSION_COEFFICIENTS[stability_class][roughness]
    return (
        sigma_x(x, both['sx1'], both['sx2']),
        sigma_y(x, both['sy1'], both['sy2']),
        sigma_z(x, sz['sz1'], sz['sz2'], sz['sz3'])
    )

# --- Vertical and Lateral Gaussian Terms ---
def gy(y, sigma_y):
    return (1 / (np.sqrt(2 * np.pi) * sigma_y)) * np.exp(-y**2 / (2 * sigma_y**2))

def gz(z, sigma_z, h_s):
    return (1 / (np.sqrt(2 * np.pi) * sigma_z)) * (
        np.exp(-((z - h_s)**2) / (2 * sigma_z**2)) + 
        np.exp(-((z + h_s)**2) / (2 * sigma_z**2))   
    )

# --- chi term ---
def chi(Q, U, y, z, sigma_y, sigma_z, h_s):
    return (Q / U) * gy(y, sigma_y) * gz(z, sigma_z, h_s)

# --- Plume Models ---
def concentration(x, y, z, t, t_r, Q, U, sigma_x, sigma_y, sigma_z, h_s, mode='puff'):
    chi_val = chi(Q, U, y, z, sigma_y, sigma_z, h_s)

    if mode == 'continuous':
        return chi_val

    elif mode == 'puff':
        denom = sigma_x * np.sqrt(2)
        if t <= t_r:
            return (chi_val / 2) * (erf(x / denom) - erf((x - U * t) / denom))
        else:
            return (chi_val / 2) * (erf((x - U * (t - t_r)) / denom) - erf((x - U * t) / denom))

    elif mode == 'instantaneous':
        sigma_i = np.sqrt(2) * sigma_x  # simplistic assumption
        factor = Q / ((2 * np.pi)**(3/2) * sigma_i**2 * sigma_z)
        return factor * np.exp(-x**2 / (2 * sigma_i**2)) * gy(y, sigma_i) * gz(z, sigma_z, h_s)

    else:
        raise ValueError("Invalid mode. Use 'continuous', 'puff', or 'instantaneous'.")

def molar_volume(T_K, P_atm=1):
    R = 0.08206  # L·atm/mol·K
    return R * T_K / P_atm

# === MAIN EXECUTION BLOCK ===
# Is code ko 'if' ke andar dala hai taake package import karne par ye khud run na ho.
# Lekin logic 100% same hai.
if __name__ == "__main__":
    
    T_C = 35
    T_K = T_C + 273.15
    Vm = molar_volume(T_K)

    # --- Constants ---
    MW = 17.03       # Molecular weight of ammonia (g/mol)

    # Environmental input parameters
    now = datetime(2025, 6, 25, 15, 00)  # Local datetime
    latitude = 28.0
    longitude = 70.1
    cloudiness_index = 0
    timezone_offset_hrs = 5  # Pakistan Standard Time

    # --- Setup Parameters ---
    U = 5 # Wind speed (m/s)
    z0 = 1.5
    z = 3 # Reference height for wind profile 
    h_s = 3 # Source height (m)
    n = 1
    Q = 1000 # g/s
    Q_total = 1000 * 600      # g (10 minutes)
    roughness = 'RURAL'
    t_r = 60 * n # Release duration (s)
    t = 60 * n  # Time after release (s)


    # Compute stability class dynamically
    stability_class = get_stability_class(
        wind_speed=U,
        datetime_obj=now,
        latitude=latitude,
        longitude=longitude,
        cloudiness_index=cloudiness_index,
        timezone_offset_hrs=timezone_offset_hrs
    )

    print(f"Computed Pasquill Stability Class: {stability_class}")


    stability_class = stability_class
    U_local = wind_profile(U, z=h_s, z_ref=z, stability_class=stability_class)

    x_vals = np.linspace(10, 2000, 200)
    y_vals = np.linspace(-400, 400, 200)
    X, Y = np.meshgrid(x_vals, y_vals)

    Cmax = np.zeros_like(X)
    # --- Loop over time to find M(x,y) ---
    for i in range(len(y_vals)):
        for j in range(len(x_vals)):
            x = X[i, j]
            y = Y[i, j]
            sig_x, sig_y, sig_z = get_sigmas(x, stability_class, roughness)
            
            Cmax[i, j] = max([
                concentration(x, y, z0, t, t_r, Q, U_local, sig_x, sig_y, sig_z, h_s, 
                              mode='continuous'),
            ])

    # --- Plot ---
    plt.figure(figsize=(9, 6))
    C_ppm = Cmax * (Vm / MW) * 1000
    cp = plt.contourf(X, Y, C_ppm, levels=[30, 160, 1100, 10000], colors=['yellow', 'orange', 'red'], extend='max')
    # cp = plt.contourf(X, Y, C_ppm, cmap='jet')

    plt.contour(X, Y, C_ppm, levels=[30], colors='black')
    plt.xlabel("Downwind Distance x (m)")
    plt.ylabel("Crosswind Distance y (m)")
    plt.colorbar(cp, label='Concentration (ppm)')
    plt.grid(True)
    plt.tight_layout()
    plt.ylim(-750, 750)
    plt.xlim(0, 2000)
    plt.show()

    centerline_ppm = C_ppm[C_ppm.shape[0] // 2, :]  # centerline (y = 0)
    x_vals = np.linspace(10, 2000, 200)  # downwind distances

    AEGL_THRESHOLDS = {
        "AEGL-1 (30 ppm)": 30,
        "AEGL-2 (160 ppm)": 160,
        "AEGL-3 (1100 ppm)": 1100,
    }

    # Store results
    aegl_distances = {}

    # For each AEGL threshold, find farthest x where centerline concentration ≥ threshold
    for label, threshold in AEGL_THRESHOLDS.items():
        indices = np.where(centerline_ppm >= threshold)[0]
        if len(indices) > 0:
            distance = x_vals[indices[-1]]  # farthest downstream point
            aegl_distances[label] = round(distance, 2)
        else:
            aegl_distances[label] = "Not exceeded"

    for label, dist in reversed(aegl_distances.items()):
        print(f"{label}: {dist} meters")
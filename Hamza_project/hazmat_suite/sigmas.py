import math

# --- Dispersion Coefficients Data ---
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

def sigma_x(x, sx1, sx2):
    return sx1 * (x ** sx2)

def sigma_y(x, sy1, sy2):
    if 1 + sy2 * x <= 0:
        raise ValueError("Invalid value: 1 + sy2 * x must be > 0")
    return (sy1 * x) / math.sqrt(1 + sy2 * x)

def sigma_z(x, sz1, sz2, sz3):
    return sz1 * x * (1 + sz2 * x) ** sz3

def get_sigmas(x, stability_class, roughness):
    """
    Computes sigma_x, sigma_y, and sigma_z for a given distance and atmospheric conditions.
    """
    stability_class = stability_class.upper()
    roughness = roughness.upper()

    if stability_class not in DISPERSION_COEFFICIENTS:
        raise ValueError(f"Invalid stability class '{stability_class}'")
    if roughness not in ['RURAL', 'URBAN']:
        raise ValueError(f"Invalid roughness type '{roughness}'")

    both = DISPERSION_COEFFICIENTS[stability_class]['BOTH']
    sz = DISPERSION_COEFFICIENTS[stability_class][roughness]

    sx1, sx2 = both['sx1'], both['sx2']
    sy1, sy2 = both['sy1'], both['sy2']
    sz1, sz2, sz3 = sz['sz1'], sz['sz2'], sz['sz3']

    return (
        sigma_x(x, sx1, sx2),
        sigma_y(x, sy1, sy2),
        sigma_z(x, sz1, sz2, sz3)
    )

# === TEST BLOCK ===
# Isay 'if' mein dala hai taake import karne par print na ho
if __name__ == "__main__":
    x = 500  # meters
    stability_class = 'C'
    roughness = 'urban'

    sig_x, sig_y, sig_z = get_sigmas(x, stability_class, roughness)

    print(f"Test Run for Stability {stability_class}, Roughness {roughness} at {x}m:")
    print(f"sigma_x: {sig_x:.2f} m")
    print(f"sigma_y: {sig_y:.2f} m")
    print(f"sigma_z: {sig_z:.2f} m")
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt


def solar_insolation(datetime_obj, latitude_deg, longitude_deg, cloudiness_index, timezone_offset_hrs):
    """
    Calculates solar insolation(Fs: the amount of solar radiation reaching the ground in W/m²), using Local Solar Time (LST) and cloudiness index.

    Parameters:
    - datetime_obj: datetime object (local time)
    - latitude_deg: latitude in degrees
    - longitude_deg: local longitude in degrees (East positive)
    - cloudiness_index: from 0 (clear) to 10 (fully overcast)
    - timezone_offset_hrs: local timezone offset from UTC (e.g. 5 for Pakistan)

    Returns:
    - Fs: solar insolation (W/m²)
    """
    # Convert angles to radians (since trigonometric functions in Python use radians) 
    # and get the day of the year (J).
    deg2rad = 2 * np.pi / 360
    phi = latitude_deg * deg2rad #phi → latitude in radians
    J = datetime_obj.timetuple().tm_yday

    # 1. Decimal time (local clock time)
    #Convert current local time into decimal hours (e.g., 12:30 → 12.5 hours).
    Z_local = datetime_obj.hour + datetime_obj.minute / 60 + datetime_obj.second / 3600

    # 2. Standard meridian for local time zone
    standard_meridian = timezone_offset_hrs * 15  # degrees

    # 3. Local Solar Time(LST)
    #Corrects your clock time to the actual solar time, based on your longitude.
    lst = Z_local + (4 * (standard_meridian - longitude_deg)) / 60  # in hours

    # 4. Solar declination(the Sun’s tilt relative to Earth’s equator)
    delta = 23.45 * deg2rad * np.sin(deg2rad * 0.986 * (J - 80))

    # 5. Hour angle(how far the Sun is from local noon) using LST
    H = deg2rad * 15 * (lst - 12)

    # 6. sin(φ_s): Solar altitude angle(height of the Sun above the horizon)
    sin_phi_s = np.sin(delta) * np.sin(phi) + np.cos(delta) * np.cos(phi) * np.cos(H)

    # 7. Solar insolation
    if sin_phi_s > 0.1:
        Fs = 1111 * (1 - 0.0071 * cloudiness_index ** 2) * (sin_phi_s - 0.1)
    else:
        Fs = 0

    return Fs, sin_phi_s
#On a clear midday in summer → sin(φₛ) ≈ 0.9 → Fs ≈ 800–1000 W/m².

def classify_insolation(Fs):
    """Classify solar insolation level based on ALOHA thresholds (Watts/m²)."""
    if Fs > 851:
        return 'strong'
    elif 851 >= Fs > 520:
        return 'moderate'
    elif 521 >= Fs > 176:
        return 'slight'
    else:
        return None  # Night

def get_stability_class(wind_speed, datetime_obj, latitude, longitude, cloudiness_index, timezone_offset_hrs=5):
    # Table 10 classification
    stability_table = {
        'day': {
            'strong':   ['A', 'B', 'B', 'C', 'C'],
            'moderate': ['B', 'B', 'C', 'D', 'D'],
            'slight':   ['B', 'C', 'C', 'D', 'D']
        },
        'night': {
            '>50%':     ['E', 'E', 'D', 'D', 'D'],
            '<50%':     ['F', 'F', 'E', 'D', 'D']
        }
    }

    # Wind speed category
    if wind_speed < 2:
        idx = 0
    elif wind_speed < 3:
        idx = 1
    elif wind_speed < 5:
        idx = 2
    elif wind_speed < 6:
        idx = 3
    else:
        idx = 4

    # Compute solar insolation
    Fs, sin_phi_s = solar_insolation(datetime_obj, latitude, longitude, cloudiness_index, timezone_offset_hrs)
    insolation_category = classify_insolation(Fs)
    
    # NOTE: Commenting out print to keep package silent during import, 
    # unless you want logs.
    # print(f"Solar Insolation: {Fs} W/m², Category: {insolation_category}")

    if insolation_category:  # Daytime
        return stability_table['day'][insolation_category][idx]
    else:  # Nighttime
        cloud_cat = '>50%' if cloudiness_index >= 5 else '<50%'
        return stability_table['night'][cloud_cat][idx]


# ==============================================================================
#  MAIN EXECUTION BLOCK (Run only when file is executed directly)
# ==============================================================================
if __name__ == "__main__":
    
    # --- TEST 1: Stability Classification ---
    now = datetime(2025, 6, 23, 12, 10)  # 12:10 PM local
    lat = 35
    lon = 70.3
    cloudiness_index = 0
    wind_speed = 5  # m/s

    print("Running Stability Class Test...")
    stability_class = get_stability_class(
        wind_speed=wind_speed,
        datetime_obj=now,
        latitude=lat,
        longitude=lon,
        cloudiness_index=cloudiness_index, 
        timezone_offset_hrs=5  # Pakistan Standard Time
    )

    print(f"Pasquill Stability Class: {stability_class}")


    # --- TEST 2: Visualization (Plotting) ---
    print("Generating Solar Insolation Plot...")
    
    # Inputs
    latitude = 35.0
    longitude = 70.1
    cloudiness_index = 0  # Clear sky
    date = datetime(2025, 6, 23)

    # Time loop for 24 hours
    times = [datetime(2025, 6, 23, h, 0) for h in range(24)]
    results = [solar_insolation(t, latitude, longitude, cloudiness_index, 5) for t in times]
    Fs_values = [res[0] for res in results]
    sin_phi_s_values = [res[1] for res in results] 

    # Plotting
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # sin(phi_s) on left y-axis
    color1 = 'tab:orange'
    ax1.set_xlabel("Hour (Local Time)")
    ax1.set_ylabel("sin(φₛ)", color=color1)
    ax1.plot(range(24), sin_phi_s_values, marker='o', color=color1, label="sin(φₛ)")
    ax1.axhline(0.1, color='gray', linestyle='--', linewidth=1, label="Threshold (0.1)")
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_xticks(range(0, 24))
    ax1.grid(True)

    # Solar Insolation on right y-axis
    ax2 = ax1.twinx()
    color2 = 'tab:blue'
    ax2.set_ylabel("Solar Insolation Fs (W/m²)", color=color2)
    ax2.plot(range(24), Fs_values, marker='s', linestyle='--', color=color2, label="Solar Insolation")
    ax2.tick_params(axis='y', labelcolor=color2)

    # Legends
    fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.85))
    plt.title("sin(φₛ) and Solar Insolation vs Hour\n(23 June 2025, Lat 35°, Lon 70.1°, Clear Sky)")
    plt.tight_layout()
    plt.show()
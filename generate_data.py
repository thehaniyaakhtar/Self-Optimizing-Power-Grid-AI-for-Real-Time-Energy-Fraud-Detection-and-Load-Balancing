"""Creates both synthetic datasets. Nothing here is real Mumbai utility data.

    python generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(__file__).resolve().parent / "data"
ZONES = {
    "BEST Central": {"lat": 18.965, "lng": 72.827, "peak": 1.20, "renewable": 0.8, "evening": 0.9},
    "Adani West": {"lat": 19.120, "lng": 72.847, "peak": 1.22, "renewable": 1.1, "evening": 1.1},
    "Tata South": {"lat": 19.050, "lng": 72.900, "peak": 1.19, "renewable": 1.4, "evening": 1.0},
    "MSEDCL Suburbs": {"lat": 19.190, "lng": 72.975, "peak": 1.26, "renewable": 0.6, "evening": 1.15},
}
THEFT_BY_ZONE = {"BEST Central": 0.05, "Adani West": 0.07, "Tata South": 0.06, "MSEDCL Suburbs": 0.12}


def gaussian_copula(rng, rows, correlation):
    """Uniform values that move together as the correlation matrix says.

    Draw correlated normal values, then turn each into its percentile. Any
    distribution can then be applied to each column, keeping the relationships.
    """
    normal = rng.multivariate_normal(np.zeros(len(correlation)), correlation, rows)
    return stats.norm.cdf(normal)


def households(rows=8000, theft_rate=0.12, seed=42):
    """Smart-meter readings, in which some homes bypass part of their meter."""
    rng = np.random.default_rng(seed)
    #                      people  appliances  use   power factor
    correlation = np.array([[1.00, 0.25, 0.55, 0.00],
                            [0.25, 1.00, 0.60, -0.25],
                            [0.55, 0.60, 1.00, -0.10],
                            [0.00, -0.25, -0.10, 1.00]])
    people_u, appliance_u, use_u, factor_u = gaussian_copula(rng, rows, correlation).T

    people = stats.binom.ppf(people_u, 7, 0.4).astype(int) + 1
    appliances = np.array(["Low", "Medium", "High"])[np.digitize(appliance_u, [0.35, 0.75])]
    true_kwh = stats.lognorm.ppf(use_u, 0.45, scale=8.5)          # per day
    power_factor = 0.75 + 0.24 * stats.beta.ppf(factor_u, 5, 2)
    home = rng.choice(["Apartment", "Independent house", "Chawl"], rows, p=[0.62, 0.18, 0.20])
    true_kwh = true_kwh * np.select([home == "Independent house", home == "Chawl"], [1.35, 0.7], 1.0)

    voltage = rng.normal(230, 5, rows)
    # Peak draw depends on daily use, but homes spread their use differently.
    peak_kw = true_kwh / 24 * rng.lognormal(np.log(3.2), 0.28, rows)
    current = peak_kw * 1000 / (voltage * power_factor)

    # Theft hides part of the energy from the meter. The current in the line is
    # still real, and so is what the neighbours use.
    theft = rng.random(rows) < theft_rate
    hidden = np.where(theft, 0.15 + 0.8 * rng.beta(2, 1.8, rows), 0.0)
    metered = true_kwh * (1 - hidden) * rng.normal(1, 0.02, rows)

    frame = pd.DataFrame({
        "voltage_v": voltage, "current_a": current, "active_power_kw": peak_kw,
        "reactive_power_kvar": peak_kw * np.tan(np.arccos(power_factor)),
        "load_demand_kwh": metered.clip(min=0.02), "occupancy_level": people,
        "household_type": home, "appliance_usage_category": appliances,
    })
    similar = frame.groupby(["household_type", "appliance_usage_category"])["load_demand_kwh"].transform("median")
    frame["deviation_neighborhood_ratio"] = frame["load_demand_kwh"] / (similar * rng.lognormal(0, 0.15, rows))
    frame["load_spike_flag"] = (rng.random(rows) < 0.06).astype(int)
    # Some honest homes are empty for a while, so near-zero use isn't proof.
    away = rng.random(rows) < 0.02
    frame.loc[away, ["load_demand_kwh", "deviation_neighborhood_ratio"]] *= 0.1
    frame["zero_consumption_flag"] = (frame["load_demand_kwh"] < 1).astype(int)
    frame["fraudulent"] = theft.astype(int)
    return frame.round(3)


def zone_loads(days=240, seed=7):
    """Hourly load on one transformer in each zone, as a share of its capacity."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    hour, day = times.hour.to_numpy(), times.day_of_year.to_numpy()
    # Hottest in late April and May, cooler once the monsoon arrives in June.
    season = 27 + 4.5 * np.exp(-((day - 125) / 40.0) ** 2) - 1.5 * np.exp(-((day - 15) / 30.0) ** 2)
    daily_weather = np.repeat(rng.normal(0, 1.2, days), 24)
    temperature = season + daily_weather + 3.2 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.4, len(times))
    monsoon = ((day >= 160) & (day <= 270)).astype(float)
    humidity = (62 + 20 * monsoon + rng.normal(0, 5, len(times))).clip(35, 98)
    sun = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * (1 - 0.55 * monsoon)

    def bump(centre, width):
        return np.exp(-((hour - centre) / width) ** 2)

    parts = []
    for zone, info in ZONES.items():
        shape = 0.42 + 0.16 * bump(9, 2.5) + 0.12 * bump(14, 3.5) + 0.27 * info["evening"] * bump(20.5, 2.6)
        weekend = np.where(times.day_of_week >= 5, 0.95, 1.0)
        cooling = 0.026 * np.clip(temperature - 26, 0, None)
        daily = np.repeat(rng.normal(1, 0.04, days), 24)
        load = (shape + cooling) * info["peak"] * weekend * daily * rng.normal(1, 0.02, len(times))
        theft = np.repeat(np.clip(rng.normal(THEFT_BY_ZONE[zone], 0.015, days), 0.01, 0.25), 24)
        parts.append(pd.DataFrame({
            "timestamp": times, "zone": zone, "hour_of_day": hour,
            "temperature_c": temperature, "humidity_percent": humidity,
            "renewable_contribution_percent": (22 * sun * info["renewable"] + rng.normal(4, 1, len(times))).clip(0, 60),
            "actual_load": load, "metered_load": load * (1 - theft), "fraud_share": theft,
        }))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    homes, loads = households(), zone_loads()
    homes.to_csv(DATA_DIR / "households.csv", index=False)
    loads.to_csv(DATA_DIR / "zone_loads.csv", index=False, float_format="%.4f")
    print(f"{len(homes):,} households, {homes['fraudulent'].mean():.1%} stealing power")
    over = loads.assign(over=loads["actual_load"] > 1).groupby("zone")["over"].mean()
    print("Hours over capacity:", over.map("{:.1%}".format).to_dict())

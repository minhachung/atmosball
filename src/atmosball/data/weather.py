"""Hourly historical weather from Open-Meteo, and air density."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
    "wind_speed_10m", "wind_direction_10m", "precipitation",
]
R_DRY = 287.058  # J/(kg K)
R_VAPOR = 461.495  # J/(kg K)


def air_density(temp_c, pressure_hpa, rel_humidity_pct):
    """Density of moist air in kg/m^3 from temperature, station pressure and humidity.

    Saturation vapour pressure uses the Magnus formula. Humid air is slightly less dense
    than dry air at the same temperature and pressure.
    """
    temp_c = np.asarray(temp_c, dtype=float)
    temp_k = temp_c + 273.15
    e_sat = 6.1094 * np.exp(17.625 * temp_c / (temp_c + 243.04))  # hPa
    p_vapor = np.asarray(rel_humidity_pct, dtype=float) / 100.0 * e_sat
    p_dry = np.asarray(pressure_hpa, dtype=float) - p_vapor
    return (p_dry * 100.0) / (R_DRY * temp_k) + (p_vapor * 100.0) / (R_VAPOR * temp_k)


def fetch_hourly(lat: float, lon: float, elevation_m: float | None, start: str, end: str,
                 retries: int = 7) -> pd.DataFrame:
    """Hourly weather at a point, in UTC. Pressure is adjusted to ``elevation_m``."""
    params = {
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "hourly": ",".join(HOURLY), "timezone": "UTC",
    }
    if elevation_m is not None and not np.isnan(elevation_m):
        params["elevation"] = round(float(elevation_m), 1)
    for attempt in range(retries):
        try:
            r = requests.get(ARCHIVE_URL, params=params, timeout=120)
            r.raise_for_status()
            break
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 3 * 2 ** attempt))
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def weather_for_games(games: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Attach first-pitch weather and air density to each game.

    First pitch is matched to the nearest hour of the venue's hourly series.
    """
    out = []
    venues = games.dropna(subset=["lat", "lon"]).groupby("venue_id").first()
    for venue_id, v in venues.iterrows():
        hourly = fetch_hourly(v["lat"], v["lon"], v["elevation_m"], start, end).set_index("time")
        g = games.loc[games["venue_id"] == venue_id, ["game_pk", "first_pitch_utc"]].copy()
        nearest = g["first_pitch_utc"].dt.round("h")
        matched = hourly.reindex(nearest).reset_index(drop=True)
        matched.insert(0, "game_pk", g["game_pk"].to_numpy())
        out.append(matched)
        time.sleep(1.0)
    wx = pd.concat(out, ignore_index=True)
    wx["air_density"] = air_density(
        wx["temperature_2m"], wx["surface_pressure"], wx["relative_humidity_2m"]
    )
    wx["log_density"] = np.log(wx["air_density"])
    return wx

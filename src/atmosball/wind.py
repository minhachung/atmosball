"""Wind relative to the pitch path.

Conventions. ``azimuth`` is the compass bearing from home plate to centre field (MLB Stats API
``azimuthAngle``). A pitch travels from the mound to the plate, so wind blowing out to centre
field is a headwind for the pitch. ``cross_right`` is the wind component toward the catcher's
right (first-base side), the positive direction of Statcast horizontal movement.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import requests

VENUES_URL = "https://statsapi.mlb.com/api/v1/venues"
KMH_TO_MPH = 0.621371

# Direction the wind blows toward, in degrees clockwise from the home-to-centre line,
# for the field-relative labels used in MLB's recorded game weather.
LABEL_TOWARD = {
    "out to cf": 0.0, "out to rf": 45.0, "out to lf": -45.0,
    "in from cf": 180.0, "in from rf": -135.0, "in from lf": 135.0,
    "l to r": 90.0, "r to l": -90.0,
}


def fetch_azimuths(season: int) -> pd.DataFrame:
    """Bearing from home plate to centre field for each venue."""
    r = requests.get(VENUES_URL, params={"sportId": 1, "hydrate": "location", "season": season},
                     timeout=60, headers={"User-Agent": "atmosball-research/0.1"})
    r.raise_for_status()
    rows = [{"venue_id": v["id"], "azimuth": v.get("location", {}).get("azimuthAngle")}
            for v in r.json()["venues"]]
    return pd.DataFrame(rows).dropna()


def components(speed_mph, toward_rel_deg) -> tuple[np.ndarray, np.ndarray]:
    """Headwind (for the pitch) and cross-right components.

    ``toward_rel_deg`` is the direction the wind blows toward, clockwise from the
    home-to-centre line.
    """
    a = np.deg2rad(np.asarray(toward_rel_deg, dtype=float))
    s = np.asarray(speed_mph, dtype=float)
    return s * np.cos(a), s * np.sin(a)


def from_model(speed_kmh, direction_from_deg, azimuth) -> tuple[np.ndarray, np.ndarray]:
    """Components from a weather-model wind (speed in km/h, meteorological 'from' direction)."""
    toward = np.asarray(direction_from_deg, dtype=float) + 180.0
    rel = toward - np.asarray(azimuth, dtype=float)
    return components(np.asarray(speed_kmh, dtype=float) * KMH_TO_MPH, rel)


def from_recorded(recorded: pd.Series) -> pd.DataFrame:
    """Components from MLB's recorded first-pitch wind, e.g. ``"10 mph, Out To CF"``.

    Calm is zero wind. 'Varies', 'None' and unparsed strings give missing values.
    """
    head = np.full(len(recorded), np.nan)
    cross = np.full(len(recorded), np.nan)
    for i, text in enumerate(recorded.fillna("").astype(str)):
        m = re.match(r"\s*(\d+)\s*mph\s*,\s*(.+?)\s*$", text, flags=re.I)
        if not m:
            continue
        speed, label = float(m.group(1)), m.group(2).lower()
        if label == "calm" or speed == 0:
            head[i], cross[i] = 0.0, 0.0
        elif label in LABEL_TOWARD:
            h, c = components(speed, LABEL_TOWARD[label])
            head[i], cross[i] = float(h), float(c)
    return pd.DataFrame({"rec_head": head, "rec_cross": cross}, index=recorded.index)

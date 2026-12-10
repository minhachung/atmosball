"""Game metadata from the MLB Stats API: venue, first pitch, roof and recorded weather."""

from __future__ import annotations

import pandas as pd
import requests

SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
FEET_TO_M = 0.3048


def fetch_games(start: str, end: str) -> pd.DataFrame:
    """Return one row per regular-season game between two ISO dates."""
    params = {
        "sportId": 1, "gameType": "R", "startDate": start, "endDate": end,
        "hydrate": "weather,venue(location,fieldInfo)",
    }
    r = requests.get(SCHEDULE_URL, params=params, timeout=120,
                     headers={"User-Agent": "atmosball-research/0.1"})
    r.raise_for_status()
    rows = []
    for day in r.json().get("dates", []):
        for g in day["games"]:
            if g.get("status", {}).get("codedGameState") not in ("F", "O"):
                continue
            venue = g.get("venue", {})
            loc = venue.get("location", {})
            coords = loc.get("defaultCoordinates", {})
            weather = g.get("weather", {})
            temp = weather.get("temp")
            rows.append({
                "game_pk": g["gamePk"],
                "first_pitch_utc": g["gameDate"],
                "venue_id": venue.get("id"),
                "venue_name": venue.get("name"),
                "lat": coords.get("latitude"),
                "lon": coords.get("longitude"),
                "elevation_m": (loc.get("elevation") or 0) * FEET_TO_M
                if loc.get("elevation") is not None else None,
                "roof_type": venue.get("fieldInfo", {}).get("roofType"),
                "condition": weather.get("condition"),
                "recorded_temp_f": float(temp) if temp not in (None, "") else None,
                "recorded_wind": weather.get("wind"),
                "day_night": g.get("dayNight"),
            })
    games = pd.DataFrame(rows).drop_duplicates("game_pk")
    games["first_pitch_utc"] = pd.to_datetime(games["first_pitch_utc"], utc=True)
    games["indoor"] = roof_closed(games)
    return games


def roof_closed(games: pd.DataFrame) -> pd.Series:
    """True when the game was played under a fixed dome or a closed roof."""
    cond = games["condition"].fillna("").str.lower()
    dome = games["roof_type"].fillna("").str.lower().eq("dome")
    return dome | cond.isin(["roof closed", "dome"])

"""Download and load pitch-level Statcast data from Baseball Savant."""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

SAVANT_URL = "https://baseballsavant.mlb.com/statcast_search/csv"
USER_AGENT = "atmosball-research/0.1"

# Columns kept from the raw export. Everything else is dropped at load time.
KEEP = [
    "game_pk", "game_date", "game_type", "pitcher", "player_name", "batter", "p_throws", "stand",
    "pitch_type", "description", "events", "inning", "at_bat_number", "pitch_number",
    "release_speed", "release_spin_rate", "spin_axis", "release_extension",
    "release_pos_x", "release_pos_z", "pfx_x", "pfx_z", "plate_x", "plate_z",
    "vx0", "vy0", "vz0", "ax", "ay", "az", "effective_speed",
    "home_team", "away_team", "inning_topbot", "delta_run_exp", "woba_value", "woba_denom",
]

SWINGS = {
    "swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play",
    "foul_bunt", "missed_bunt", "bunt_foul_tip",
}
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}


def fetch_day(day: date, raw_dir: Path, retries: int = 4) -> Path:
    """Download one day of regular-season pitches to ``raw_dir`` and return the file path.

    One day stays well under Savant's row cap per query. Existing files are reused.
    """
    out = raw_dir / f"statcast_{day.isoformat()}.csv"
    if out.exists():
        return out
    params = {
        "all": "true", "type": "details", "player_type": "pitcher", "hfGT": "R|",
        "hfSea": f"{day.year}|", "game_date_gt": day.isoformat(), "game_date_lt": day.isoformat(),
    }
    for attempt in range(retries):
        try:
            r = requests.get(SAVANT_URL, params=params, timeout=120,
                             headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            text = r.content.decode("utf-8-sig")
            if text.strip() and not text.lstrip().startswith(("pitch_type", '"pitch_type"')):
                raise ValueError("unexpected response body")
            out.write_text(text)
            return out
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    return out


def fetch_season(start: date, end: date, raw_dir: Path, workers: int = 3) -> list[Path]:
    """Download every day from ``start`` to ``end`` inclusive."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda d: fetch_day(d, raw_dir), days))


def load_pitches(paths: list[Path]) -> pd.DataFrame:
    """Read raw daily files into one table with swing and whiff flags."""
    frames = []
    for p in paths:
        text = p.read_text()
        if not text.strip():
            continue
        df = pd.read_csv(io.StringIO(text), usecols=lambda c: c in KEEP, low_memory=False)
        if len(df):
            frames.append(df)
    pitches = pd.concat(frames, ignore_index=True)
    pitches = pitches[pitches["game_type"] == "R"].copy()
    pitches["is_swing"] = pitches["description"].isin(SWINGS)
    pitches["is_whiff"] = pitches["description"].isin(WHIFFS)
    # Statcast reports movement in feet from the catcher's view; convert to inches.
    pitches["hb_in"] = pitches["pfx_x"] * 12.0
    pitches["ivb_in"] = pitches["pfx_z"] * 12.0
    return pitches

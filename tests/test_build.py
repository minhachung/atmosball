import numpy as np
import pandas as pd

from atmosball.data.weather import air_density
from atmosball.features import build_cells


def test_air_density_standard_atmosphere():
    # Dry air at 15 C and 1013.25 hPa is 1.225 kg/m^3.
    assert abs(air_density(15.0, 1013.25, 0.0) - 1.225) < 0.002


def test_air_density_falls_with_heat_humidity_and_altitude():
    base = air_density(15.0, 1013.25, 50.0)
    assert air_density(35.0, 1013.25, 50.0) < base
    assert air_density(15.0, 1013.25, 100.0) < base
    assert air_density(15.0, 840.0, 50.0) < base


def _pitches(game_pk, pitcher, n, ivb_ft):
    return pd.DataFrame({
        "game_pk": game_pk, "pitcher": pitcher, "player_name": f"P{pitcher}",
        "inning": 1, "inning_topbot": "Top", "at_bat_number": 1,
        "pitch_number": np.arange(1, n + 1), "pitch_type": "FF",
        "pfx_x": -0.5, "pfx_z": ivb_ft, "hb_in": -6.0, "ivb_in": ivb_ft * 12,
        "release_speed": 94.0, "release_spin_rate": 2300.0,
        "is_swing": np.arange(n) % 2 == 0, "is_whiff": np.arange(n) % 4 == 0,
        "stand": "R", "p_throws": "R", "home_team": "AAA", "away_team": "BBB",
    })


def test_build_cells_aggregates_and_splits_density():
    pitches = pd.concat([_pitches(g, 1, 80, 1.3) for g in (10, 11)], ignore_index=True)
    games = pd.DataFrame({
        "game_pk": [10, 11], "venue_id": [1, 2], "venue_name": ["A", "B"],
        "indoor": [False, False], "temperature_2m": [20.0, 30.0],
        "air_density": [1.2, 1.0], "log_density": np.log([1.2, 1.0]),
        "recorded_temp_f": [68.0, 86.0],
    })
    cells = build_cells(pitches, games)
    assert len(cells) == 2
    assert (cells["n"] == 80).all()
    assert (cells["swings"] == 40).all() and (cells["whiffs"] == 20).all()
    assert np.allclose(cells["base_ivb"], 15.6)
    # One game per park, so all density variation is between parks.
    assert np.allclose(cells["d_within"], 0.0)
    assert np.isclose(cells["d_between"].sum(), 0.0)
    # Top of the inning means the pitcher is at home and the away team bats.
    assert (cells["home"] == 1.0).all() and (cells["bat_team"] == "BBB").all()
    assert (cells["same_hand"] == 1.0).all()

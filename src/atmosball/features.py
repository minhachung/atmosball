"""Build the pitcher-game-pitch-type table used by the models."""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_PITCHES_CELL = 5  # pitches of one type in one game
MIN_PITCHES_SEASON = 150  # pitches of one type in a season for a pitcher-pitch to enter


def starters(pitches: pd.DataFrame) -> pd.DataFrame:
    """One row per game and side: the pitcher who threw that side's first pitch."""
    first = (
        pitches.sort_values(["game_pk", "inning", "at_bat_number", "pitch_number"])
        .groupby(["game_pk", "inning_topbot"], as_index=False)
        .first()[["game_pk", "inning_topbot", "pitcher"]]
    )
    return first[["game_pk", "pitcher"]].assign(is_starter=True)


def opponent_whiff(pitches: pd.DataFrame) -> pd.DataFrame:
    """Each batting team's whiffs per swing over the season, standardized across teams."""
    top = pitches["inning_topbot"].eq("Top")
    bat_team = np.where(top, pitches["away_team"], pitches["home_team"])
    tot = pitches.assign(bat_team=bat_team).groupby("bat_team")[["is_whiff", "is_swing"]].sum()
    rate = tot["is_whiff"] / tot["is_swing"]
    return ((rate - rate.mean()) / rate.std()).rename("opp_whiff_z").reset_index()


def build_cells(pitches: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Aggregate starters' pitches to pitcher-game-pitch-type cells and attach weather.

    Adds each pitcher-pitch's season baseline, and splits log air density into a
    between-park part (``d_between``) and a within-park part (``d_within``). Park means
    are taken over outdoor games only.
    """
    p = pitches.merge(starters(pitches), on=["game_pk", "pitcher"], how="inner")
    p = p.dropna(subset=["pitch_type", "pfx_x", "pfx_z", "release_speed", "release_spin_rate"])
    p = p[~p["pitch_type"].isin(["PO", "IN", "EP", "FA", "CS", "KN", "SC", "FO"])]

    # Context: is the pitcher at home, who is batting, and same-handed matchups.
    top = p["inning_topbot"].eq("Top")
    p = p.assign(
        home=top.astype(float),
        bat_team=np.where(top, p["away_team"], p["home_team"]),
        same_hand=(p["stand"] == p["p_throws"]).astype(float),
    )

    cells = (
        p.groupby(["pitcher", "game_pk", "pitch_type"])
        .agg(
            player_name=("player_name", "first"),
            n=("pfx_z", "size"),
            ivb=("ivb_in", "mean"),
            hb=("hb_in", "mean"),
            velo=("release_speed", "mean"),
            spin=("release_spin_rate", "mean"),
            swings=("is_swing", "sum"),
            whiffs=("is_whiff", "sum"),
            home=("home", "first"),
            bat_team=("bat_team", "first"),
            same_hand=("same_hand", "mean"),
        )
        .reset_index()
    )
    cells = cells[cells["n"] >= MIN_PITCHES_CELL]

    cells = cells.merge(opponent_whiff(pitches), on="bat_team", how="left")

    key = ["pitcher", "pitch_type"]
    w = cells["n"]
    tot = cells.assign(
        _ivb=cells["ivb"] * w, _hb=cells["hb"] * w, _velo=cells["velo"] * w, _spin=cells["spin"] * w
    ).groupby(key)[["n", "_ivb", "_hb", "_velo", "_spin"]].sum()
    base = pd.DataFrame({
        "n_season": tot["n"],
        "base_ivb": tot["_ivb"] / tot["n"],
        "base_hb": tot["_hb"] / tot["n"],
        "base_velo": tot["_velo"] / tot["n"],
        "base_spin": tot["_spin"] / tot["n"],
    }).reset_index()
    cells = cells.merge(base, on=key)
    cells = cells[cells["n_season"] >= MIN_PITCHES_SEASON]

    g = games.dropna(subset=["log_density"]).copy()
    outdoor = g[~g["indoor"]]
    park_mean = outdoor.groupby("venue_id")["log_density"].mean().rename("park_log_density")
    g = g.merge(park_mean, on="venue_id", how="left")
    league = np.average(outdoor["log_density"])
    g["d_between"] = g["park_log_density"] - league
    g["d_within"] = g["log_density"] - g["park_log_density"]

    cols = ["game_pk", "venue_id", "venue_name", "indoor", "temperature_2m", "air_density",
            "log_density", "d_between", "d_within", "recorded_temp_f"]
    return cells.merge(g[cols], on="game_pk", how="inner")

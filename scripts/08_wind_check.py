"""Exploratory measurement check for wind: does public wind data show up in pitch flight?

Physics gives three predictions that need no outcome model:
  1. Headwind raises drag: log(ay / vy0^2) rises by about 2 / v per mph (v = pitch speed, mph).
  2. Crosswind pushes the ball sideways: about 0.31 inches of Statcast horizontal movement per
     mph toward the catcher's right, the same sign for every pitcher.
  3. Headwind raises four-seam induced vertical break (roughly 1% per mph).
The ratio of the estimated to the predicted slope is the share of the true wind at field level
that the wind source captures.

Usage: python scripts/08_wind_check.py --data-dir /home/user/abdata --seasons 2023
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from atmosball import wind

CROSS_IN_PER_MPH = 0.31  # 0.5 * a_drag * (1 mph / v) * t^2 with a_drag 28 ft/s^2, t 0.4 s


def load(data_dir: Path, seasons: list[int]) -> pd.DataFrame:
    frames = []
    for s in seasons:
        p = pd.read_parquet(data_dir / "interim" / f"pitches_{s}.parquet")
        g = pd.read_parquet(data_dir / "interim" / f"games_{s}.parquet")
        g = g.merge(wind.fetch_azimuths(s), on="venue_id", how="left")
        g = g[~g["indoor"] & g["azimuth"].notna() & g["wind_speed_10m"].notna()].copy()
        g["mod_head"], g["mod_cross"] = wind.from_model(
            g["wind_speed_10m"], g["wind_direction_10m"], g["azimuth"])
        g = pd.concat([g, wind.from_recorded(g["recorded_wind"])], axis=1)
        cols = ["game_pk", "venue_id", "log_density", "mod_head", "mod_cross", "rec_head",
                "rec_cross"]
        p = p.merge(g[cols], on="game_pk", how="inner")
        p["season"] = s
        frames.append(p)
    p = pd.concat(frames, ignore_index=True)
    p = p.dropna(subset=["pitch_type", "vy0", "ay", "hb_in", "ivb_in", "release_speed"])
    p = p[(p["ay"] > 5) & (p["release_speed"] > 60)]
    p["log_drag"] = np.log(p["ay"] / p["vy0"] ** 2)
    return p


def cells(p: pd.DataFrame) -> pd.DataFrame:
    keys = ["season", "game_pk", "venue_id", "pitcher", "pitch_type"]
    c = p.groupby(keys).agg(
        n=("log_drag", "size"), log_drag=("log_drag", "mean"), hb_in=("hb_in", "mean"),
        ivb_in=("ivb_in", "mean"), speed=("release_speed", "mean"),
        log_density=("log_density", "first"), mod_head=("mod_head", "first"),
        mod_cross=("mod_cross", "first"), rec_head=("rec_head", "first"),
        rec_cross=("rec_cross", "first"),
    ).reset_index()
    return c[c["n"] >= 5]


def demean(c: pd.DataFrame, cols: list[str], iters: int = 30) -> pd.DataFrame:
    """Weighted two-way within transform: pitcher-season-pitch type and park-season."""
    out = c[cols].astype(float).copy()
    w = c["n"].to_numpy(float)
    g1 = c.groupby(["season", "pitcher", "pitch_type"]).ngroup().to_numpy()
    g2 = c.groupby(["season", "venue_id"]).ngroup().to_numpy()
    for col in cols:
        v = out[col].to_numpy().copy()
        for _ in range(iters):
            for g in (g1, g2):
                num = np.bincount(g, weights=v * w)
                den = np.bincount(g, weights=w)
                v = v - (num / den)[g]
        out[col] = v
    return out


def fit(c: pd.DataFrame, y: str, xs: list[str]) -> dict:
    d = c.dropna(subset=[y, *xs])
    # Drop cells whose pitcher-season-pitch type appears in a single game: no within variation.
    size = d.groupby(["season", "pitcher", "pitch_type"])["game_pk"].transform("nunique")
    d = d[size >= 3]
    dm = demean(d, [y, *xs])
    res = sm.WLS(dm[y], dm[xs], weights=d["n"]).fit(
        cov_type="cluster", cov_kwds={"groups": d["game_pk"].to_numpy()})
    return {"n_cells": int(len(d)),
            "coef": {x: [float(res.params[x]), float(res.bse[x])] for x in xs}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    p = load(args.data_dir, args.seasons)
    c = cells(p)
    v = float(np.average(c["speed"], weights=c["n"]))
    out = {"seasons": args.seasons, "pitches": int(len(p)), "cells": int(len(c)),
           "mean_speed_mph": v, "predicted": {"drag_per_mph_head": 2 / v,
                                              "hb_in_per_mph_cross": CROSS_IN_PER_MPH},
           "wind_sd": {k: float(c[k].std()) for k in
                       ["mod_head", "mod_cross", "rec_head", "rec_cross"]},
           "corr_model_recorded": {
               "head": float(c[["mod_head", "rec_head"]].dropna().corr().iloc[0, 1]),
               "cross": float(c[["mod_cross", "rec_cross"]].dropna().corr().iloc[0, 1])}}
    ff = c[c["pitch_type"] == "FF"]
    for src in ("mod", "rec"):
        h, x = f"{src}_head", f"{src}_cross"
        out[src] = {
            "drag": fit(c, "log_drag", [h, x, "log_density"]),
            "hb": fit(c, "hb_in", [h, x, "log_density"]),
            "ivb_ff": fit(ff, "ivb_in", [h, x, "log_density"]),
        }
        out[src]["share_from_drag"] = out[src]["drag"]["coef"][h][0] / (2 / v)
        out[src]["share_from_hb"] = out[src]["hb"]["coef"][x][0] / CROSS_IN_PER_MPH
    out["both"] = {
        "drag": fit(c, "log_drag", ["mod_head", "rec_head", "log_density"]),
        "hb": fit(c, "hb_in", ["mod_cross", "rec_cross", "log_density"]),
    }
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

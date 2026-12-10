"""Exploratory grip study: do cold and dry air change spin, velocity and command at release?

Spin and speed at release cannot depend on air density, so they isolate the arm and grip channel.
Closed-roof games are the placebo: outside temperature there should predict nothing, and any
slope it does show is a calendar effect (arms build up as the season warms) shared with outdoor
games. The weather effect is the outdoor slope minus the closed-roof slope.

Usage: python scripts/09_grip_check.py --data-dir /home/user/abdata --seasons 2022 2023
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

OUTCOMES = ["velo", "spin", "spin_per_mph", "zone", "spread_in"]
GROUPS = {"all": None, "FF": ["FF"], "SI": ["SI"], "CH": ["CH"], "FS": ["FS"],
          "SL/ST": ["SL", "ST", "SV"], "CU/KC": ["CU", "KC"], "FC": ["FC"]}


def load(data_dir: Path, seasons: list[int]) -> pd.DataFrame:
    frames = []
    for s in seasons:
        p = pd.read_parquet(data_dir / "interim" / f"pitches_{s}.parquet")
        g = pd.read_parquet(data_dir / "interim" / f"games_{s}.parquet")
        g = g.dropna(subset=["temperature_2m", "dew_point_2m"])
        cols = ["game_pk", "venue_id", "indoor", "temperature_2m", "dew_point_2m",
                "precipitation", "condition", "first_pitch_utc"]
        p = p.merge(g[cols], on="game_pk", how="inner")
        p["season"] = s
        frames.append(p)
    p = pd.concat(frames, ignore_index=True)
    p = p.dropna(subset=["pitch_type", "release_speed", "release_spin_rate", "plate_x", "plate_z"])
    p = p[p["release_speed"] > 60]
    p["home"] = p["inning_topbot"] == "Top"
    p["spin_per_mph"] = p["release_spin_rate"] / p["release_speed"]
    p["zone"] = ((p["plate_x"].abs() < 0.83) & p["plate_z"].between(1.5, 3.5)).astype(float)
    k = ["season", "pitcher", "pitch_type", "stand"]
    dx = p["plate_x"] - p.groupby(k)["plate_x"].transform("mean")
    dz = p["plate_z"] - p.groupby(k)["plate_z"].transform("mean")
    p["spread_in"] = 12.0 * np.sqrt(dx ** 2 + dz ** 2)
    return p


def cells(p: pd.DataFrame) -> pd.DataFrame:
    keys = ["season", "game_pk", "venue_id", "pitcher", "pitch_type"]
    c = p.groupby(keys).agg(
        n=("velo" if "velo" in p else "release_speed", "size"),
        velo=("release_speed", "mean"), spin=("release_spin_rate", "mean"),
        spin_per_mph=("spin_per_mph", "mean"), zone=("zone", "mean"),
        spread_in=("spread_in", "mean"), indoor=("indoor", "first"),
        temp=("temperature_2m", "first"), dew=("dew_point_2m", "first"),
        precip=("precipitation", "first"), condition=("condition", "first"),
        date=("first_pitch_utc", "first"), home=("home", "first"),
    ).reset_index()
    c = c[c["n"] >= 5].copy()
    c["indoor"] = c["indoor"].astype(bool)
    out = (~c["indoor"]).astype(float)
    c["outdoor"] = out
    c["temp10"] = c["temp"] / 10.0
    c["dew10"] = c["dew"] / 10.0
    c["temp_out"], c["temp_in"] = c["temp10"] * out, c["temp10"] * (1 - out)
    c["dew_out"], c["dew_in"] = c["dew10"] * out, c["dew10"] * (1 - out)
    wet = c["condition"].fillna("").str.lower().isin(["rain", "drizzle"]) | (c["precip"] > 0.2)
    c["rain"] = (wet & ~c["indoor"]).astype(float)
    doy = pd.to_datetime(c["date"]).dt.dayofyear
    c["doy"] = (doy - 180) / 100.0
    c["doy2"] = c["doy"] ** 2
    return c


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
                v = v - (np.bincount(g, weights=v * w) / np.bincount(g, weights=w))[g]
        out[col] = v
    return out


XS = ["temp_out", "temp_in", "dew_out", "dew_in", "rain", "outdoor", "doy", "doy2"]


def fit(c: pd.DataFrame, y: str) -> dict:
    d = c.dropna(subset=[y, *XS])
    size = d.groupby(["season", "pitcher", "pitch_type"])["game_pk"].transform("nunique")
    d = d[size >= 3]
    dm = demean(d, [y, *XS])
    res = sm.WLS(dm[y], dm[XS], weights=d["n"]).fit(
        cov_type="cluster", cov_kwds={"groups": d["game_pk"].to_numpy()})
    out = {"n_cells": int(len(d)), "n_indoor_cells": int(d["indoor"].sum()),
           "coef": {x: [float(res.params[x]), float(res.bse[x])] for x in XS}}
    for a, b, name in (("temp_out", "temp_in", "temp_weather"), ("dew_out", "dew_in",
                                                                 "dew_weather")):
        r = np.zeros(len(XS))
        r[XS.index(a)], r[XS.index(b)] = 1.0, -1.0
        t = res.t_test(r)
        out[name] = [float(t.effect[0]), float(t.sd[0][0])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    c = cells(load(args.data_dir, args.seasons))
    out = {"seasons": args.seasons, "cells": int(len(c)),
           "temp_sd_c": float(c["temp"].std()), "dew_sd_c": float(c["dew"].std()),
           "units": "slopes per 10 C; temp_weather = outdoor slope minus closed-roof slope",
           "results": {}}
    for name, types in GROUPS.items():
        d = c if types is None else c[c["pitch_type"].isin(types)]
        out["results"][name] = {y: fit(d, y) for y in OUTCOMES}
    text = json.dumps(out, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    for name, r in out["results"].items():
        for y, f in r.items():
            co = f["coef"]
            print(f"{name:6s} {y:13s} n={f['n_cells']:6d} "
                  f"T_out {co['temp_out'][0]:+8.3f} ({co['temp_out'][0]/co['temp_out'][1]:+5.1f}) "
                  f"T_in {co['temp_in'][0]:+8.3f} ({co['temp_in'][0]/co['temp_in'][1]:+5.1f}) "
                  f"T_wx {f['temp_weather'][0]:+8.3f} ({f['temp_weather'][0]/f['temp_weather'][1]:+5.1f}) "
                  f"dew_wx {f['dew_weather'][0]:+8.3f} ({f['dew_weather'][0]/f['dew_weather'][1]:+5.1f}) "
                  f"rain {co['rain'][0]:+8.3f} ({co['rain'][0]/co['rain'][1]:+5.1f})")


if __name__ == "__main__":
    main()

"""Pilot: does pitch movement follow air density, and do whiffs?

A quick single-season check with fixed-effects regressions. It is not the pre-specified
hierarchical model. It answers two things before that model is built:

1. Does the weather and density pipeline reproduce the physical prediction that
   spin-induced break is proportional to air density (elasticity close to 1)?
2. Is there any sign of a whiff-rate response to air density, by pitch type?

Usage: python scripts/pilot_physics_check.py --season 2023
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from atmosball.features import build_cells

MIN_BREAK_IN = 6.0  # a movement component must average at least this to enter the log model


def within(df: pd.DataFrame, cols: list[str], group: str, weight: str) -> pd.DataFrame:
    """Subtract weighted group means (the fixed-effects transformation)."""
    out = df.copy()
    wsum = df.groupby(group)[weight].transform("sum")
    for c in cols:
        mean = (df[c] * df[weight]).groupby(df[group]).transform("sum") / wsum
        out[c] = df[c] - mean
    return out


def fit(df: pd.DataFrame, y: str, xs: list[str], weight: str) -> dict:
    """Weighted least squares with pitcher-pitch fixed effects, clustered by game."""
    d = df.dropna(subset=[y, *xs]).copy()
    d = d[d.groupby("pp")["game_pk"].transform("nunique") >= 5]
    d = within(d, [y, *xs], "pp", weight)
    res = sm.WLS(d[y], d[xs], weights=d[weight]).fit(
        cov_type="cluster", cov_kwds={"groups": d["game_pk"]}
    )
    return {
        "n_cells": len(d),
        "n_pitcher_pitches": int(d["pp"].nunique()),
        "coef": {k: float(v) for k, v in res.params.items()},
        "se": {k: float(v) for k, v in res.bse.items()},
    }


def movement_check(cells: pd.DataFrame) -> dict:
    """Elasticity of break with respect to air density, controlling for spin and velocity."""
    out = {}
    for comp, base in [("ivb", "base_ivb"), ("hb", "base_hb")]:
        d = cells[cells[base].abs() >= MIN_BREAK_IN].copy()
        d = d[np.sign(d[comp]) == np.sign(d[base])]
        d["log_break"] = np.log(d[comp].abs())
        d["log_spin"] = np.log(d["spin"])
        d["log_velo"] = np.log(d["velo"])
        xs = ["d_within", "d_between", "log_spin", "log_velo"]
        out[comp] = {
            "outdoor": fit(d[~d["indoor"]], "log_break", xs, "n"),
            "indoor_placebo": fit(d[d["indoor"]], "log_break", xs, "n"),
        }
    return out


def whiff_look(cells: pd.DataFrame) -> dict:
    """Change in whiffs per swing per unit of log air density, by pitch type, outdoors."""
    d = cells[(~cells["indoor"]) & (cells["swings"] >= 1)].copy()
    d["whiff_rate"] = d["whiffs"] / d["swings"]
    out = {"all": fit(d, "whiff_rate", ["d_within", "d_between"], "swings")}
    for pt, sub in d.groupby("pitch_type"):
        if sub["swings"].sum() >= 20000:
            out[pt] = fit(sub, "whiff_rate", ["d_within", "d_between"], "swings")
            out[pt]["mean_whiff_rate"] = float(sub["whiffs"].sum() / sub["swings"].sum())
    return out


def arm_look(cells: pd.DataFrame) -> dict:
    """Velocity and spin against temperature within park, outdoors."""
    d = cells[~cells["indoor"]].copy()
    park_mean = d.groupby("venue_id")["temperature_2m"].transform("mean")
    d["temp_within_c"] = d["temperature_2m"] - park_mean
    return {y: fit(d, y, ["temp_within_c"], "n") for y in ["velo", "spin"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2023)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    pitches = pd.read_parquet(args.data_dir / "interim" / f"pitches_{args.season}.parquet")
    games = pd.read_parquet(args.data_dir / "interim" / f"games_{args.season}.parquet")
    cells = build_cells(pitches, games)
    cells["pp"] = cells["pitcher"].astype(str) + "_" + cells["pitch_type"]
    (args.data_dir / "processed").mkdir(parents=True, exist_ok=True)
    cells.to_parquet(args.data_dir / "processed" / f"cells_{args.season}.parquet", index=False)

    outdoor = cells[~cells["indoor"]]
    summary = {
        "season": args.season,
        "cells": len(cells),
        "pitchers": int(cells["pitcher"].nunique()),
        "pitcher_pitches": int(cells["pp"].nunique()),
        "indoor_share_of_cells": float(cells["indoor"].mean()),
        "sd_d_within": float(outdoor.drop_duplicates("game_pk")["d_within"].std()),
        "sd_d_between": float(outdoor.drop_duplicates("game_pk")["d_between"].std()),
        "movement": movement_check(cells),
        "whiffs": whiff_look(cells),
        "arm": arm_look(cells),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"pilot_{args.season}.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

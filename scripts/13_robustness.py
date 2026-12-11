"""Robustness checks on the density and whiff result. Added after the 2026 test; exploratory.

For four-seamers, sinkers and changeups, using the same leave-one-game-out baseline as
``07_validate.py``:

  split      lambda for the within-park and between-park parts of the frozen effect separately
  cluster    the pooled lambda with standard errors clustered by game, pitcher and park
  month      the same with a dummy for every month of every season
  no_coors   slopes per 10% of density with Coors Field left out
  placebo    slope on outside air density in games played under a closed roof or dome,
             where it should be zero if the outdoor effect comes from the air

Usage: python scripts/13_robustness.py --frozen results/frozen_dev/whiff.json \
           --data-dir data --periods 2020-2023 2024-2025 2026 --unlock-test
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

LOG_1P1 = np.log(1.1)
PRIOR_SWINGS = 50.0
COORS = 19
GROUPS = {"fastballs_and_changeup (FF, SI, CH)": ["FF", "SI", "CH"], "four_seam (FF)": ["FF"]}


def load(data_dir: Path, seasons: list[int], frozen: dict) -> pd.DataFrame:
    c = pd.read_parquet(data_dir / "processed" / "cells.parquet")
    c = c[c["season"].isin(seasons) & (c["swings"] > 0)].copy()
    c["indoor"] = c["indoor"].astype(bool)
    # Baselines are formed separately for a pitcher's roofed and open-air games.
    c["pps"] = (c["pitcher"].astype(str) + "_" + c["pitch_type"] + "_" + c["season"].astype(str)
                + "_" + c["indoor"].astype(str))
    # Day-to-day density: relative to the park's season average among games of the same
    # roof status, so that it is also defined for roofed games.
    park = (c.drop_duplicates("game_pk").groupby(["venue_id", "season", "indoor"])["log_density"]
            .mean().rename("park_mean"))
    c = c.join(park, on=["venue_id", "season", "indoor"])
    c["dw10"] = (c["log_density"] - c["park_mean"]) / LOG_1P1
    c["db10"] = c["d_between"] / LOG_1P1
    s = frozen["summary"]
    c["eff_w"] = c["pitch_type"].map(lambda k: s.get(f"beta_within[{k}]", {}).get("mean")) * c["dw10"]
    c["eff_b"] = c["pitch_type"].map(lambda k: s.get(f"beta_between[{k}]", {}).get("mean")) * c["db10"]
    c["eff"] = c["eff_w"] + c["eff_b"]
    c["month_season"] = c["month"].astype(str) + "_" + c["season"].astype(str)
    return c


def leave_one_out(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Baseline from the pitcher-pitch-season's other games, and each column relative to them."""
    df = df[df.groupby("pps")["game_pk"].transform("size") >= 2].copy()
    g = df.groupby("pps")
    w_oth = g["whiffs"].transform("sum") - df["whiffs"]
    s_oth = g["swings"].transform("sum") - df["swings"]
    by_type = df.groupby("pitch_type")
    type_rate = by_type["whiffs"].transform("sum") / by_type["swings"].transform("sum")
    p0 = (w_oth + PRIOR_SWINGS * type_rate) / (s_oth + PRIOR_SWINGS)
    df["base_logit"] = np.log(p0 / (1 - p0))
    for col in cols:
        xs = df[col] * df["swings"]
        df[col] = df[col] - (xs.groupby(df["pps"]).transform("sum") - xs) / s_oth.where(s_oth > 0)
    return df.dropna(subset=cols + ["base_logit"])


def slopes(df: pd.DataFrame, xs: list[str], cluster: str = "game_pk", month: bool = False) -> dict:
    X = df[xs]
    if month:
        X = pd.concat([X, pd.get_dummies(df["month_season"], dtype=float)], axis=1)
    y = np.column_stack([df["whiffs"], df["swings"] - df["whiffs"]])
    res = sm.GLM(y, X, family=sm.families.Binomial(), offset=df["base_logit"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df[cluster])[0]})
    return {x: {"estimate": float(res.params[x]), "se": float(res.bse[x])} for x in xs}


def check(c: pd.DataFrame, types: list[str]) -> dict:
    c = c[c["pitch_type"].isin(types)]
    out = leave_one_out(c[~c["indoor"]].dropna(subset=["eff"]), ["eff", "eff_w", "eff_b", "dw10", "db10"])
    roofed = leave_one_out(c[c["indoor"]].dropna(subset=["dw10"]), ["dw10"])
    p = 1 / (1 + np.exp(-out["base_logit"]))
    dispersion = ((out["whiffs"] - out["swings"] * p) ** 2 / (out["swings"] * p * (1 - p))).mean()
    return {
        "outdoor_cells": len(out), "outdoor_games": int(out["game_pk"].nunique()),
        "roofed_cells": len(roofed), "roofed_games": int(roofed["game_pk"].nunique()),
        "lambda_by_cluster": {k: slopes(out, ["eff"], k)["eff"]
                              for k in ("game_pk", "pitcher", "venue_id")},
        "lambda_with_month_dummies": slopes(out, ["eff"], month=True)["eff"],
        "lambda_within_between": slopes(out, ["eff_w", "eff_b"]),
        "lambda_within_between_clustered_by_park": slopes(out, ["eff_w", "eff_b"], "venue_id"),
        "slope_per_10pct": slopes(out, ["dw10", "db10"]),
        "slope_per_10pct_with_month_dummies": slopes(out, ["dw10", "db10"], month=True),
        "slope_per_10pct_without_coors": slopes(out[out["venue_id"] != COORS], ["dw10", "db10"]),
        "placebo_roofed_slope_per_10pct": slopes(roofed, ["dw10"])["dw10"],
        "placebo_roofed_with_month_dummies": slopes(roofed, ["dw10"], month=True)["dw10"],
        "pearson_dispersion": float(dispersion),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--periods", nargs="+", default=["2020-2023", "2024-2025"],
                    help="season ranges such as 2020-2023, or single seasons")
    ap.add_argument("--out", type=Path, default=Path("results/audit_checks/robustness.json"))
    ap.add_argument("--unlock-test", action="store_true")
    args = ap.parse_args()

    frozen = json.loads(args.frozen.read_text())
    out = {"frozen_seasons": frozen["seasons"], "periods": {}}
    for period in args.periods:
        lo, _, hi = period.partition("-")
        seasons = list(range(int(lo), int(hi or lo) + 1))
        if max(seasons) >= 2027:
            raise SystemExit("2027 is the locked test season. See TEST_PLAN_2027.md.")
        if max(seasons) >= 2026 and not args.unlock_test:
            raise SystemExit("2026 is the locked test season. See TEST_PLAN_2026.md.")
        c = load(args.data_dir, seasons, frozen)
        out["periods"][period] = {name: check(c, types) for name, types in GROUPS.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

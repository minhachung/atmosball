"""Check frozen development-season density effects on seasons the model never saw.

For each validation cell, the baseline is the pitcher-pitch-season's whiff rate in his
*other* games (shrunk toward the pitch-type rate). The frozen league slopes then predict
how this game should differ, given how its air density differs from those other games:

    logit(p) = baseline + lambda * delta,
    delta = (bW * d_within + bB * d_between) for this game, minus its mean over the other games

lambda = 1 means the frozen effect holds at full size; lambda = 0 means it is absent.
Also reported: the gain in log score from adding the frozen effect (lambda fixed at 1),
with a bootstrap over games.

Usage: python scripts/07_validate.py --frozen results/frozen_dev/whiff.json --seasons 2024 2025
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from atmosball.models import hierarchical as h

PRIOR_SWINGS = 50.0  # strength of shrinkage toward the pitch-type rate


def prepare(cells: pd.DataFrame, frozen: dict) -> pd.DataFrame:
    d = h.make_design(cells, min_cells=5)
    df = d.frame[d.frame["swings"] > 0].copy()
    s = frozen["summary"]
    bw = df["pitch_type"].map(lambda k: s.get(f"beta_within[{k}]", {}).get("mean", np.nan))
    bb = df["pitch_type"].map(lambda k: s.get(f"beta_between[{k}]", {}).get("mean", np.nan))
    df["effect"] = (bw * df["d_within"] + bb * df["d_between"]) / h.LOG_1P1
    df = df.dropna(subset=["effect"])

    g = df.groupby("pps_key")
    n_games = g["game_pk"].transform("size")
    df = df[n_games >= 2].copy()
    g = df.groupby("pps_key")
    # Leave-one-game-out sums.
    w_oth = g["whiffs"].transform("sum") - df["whiffs"]
    s_oth = g["swings"].transform("sum") - df["swings"]
    type_rate = df.groupby("pitch_type")["whiffs"].transform("sum") / df.groupby(
        "pitch_type")["swings"].transform("sum")
    p0 = (w_oth + PRIOR_SWINGS * type_rate) / (s_oth + PRIOR_SWINGS)
    df["base_logit"] = np.log(p0 / (1 - p0))
    # Swing-weighted mean effect in the other games, matching how the baseline is formed.
    es = df["effect"] * df["swings"]
    e_oth = (es.groupby(df["pps_key"]).transform("sum") - es) / s_oth.where(s_oth > 0)
    df["delta"] = df["effect"] - e_oth
    return df.dropna(subset=["delta", "base_logit"])


def loglik(df: pd.DataFrame, lam: float) -> pd.Series:
    eta = df["base_logit"] + lam * df["delta"]
    p = 1 / (1 + np.exp(-eta))
    return df["whiffs"] * np.log(p) + (df["swings"] - df["whiffs"]) * np.log(1 - p)


def evaluate(df: pd.DataFrame, rng: np.random.Generator, n_boot: int = 1000) -> dict:
    y = np.column_stack([df["whiffs"], df["swings"] - df["whiffs"]])
    res = sm.GLM(y, df[["delta"]], family=sm.families.Binomial(), offset=df["base_logit"]).fit(
        cov_type="cluster", cov_kwds={"groups": df["game_pk"]})
    gain = (loglik(df, 1.0) - loglik(df, 0.0)).groupby(df["game_pk"]).sum().to_numpy()
    boots = np.array([gain[rng.integers(0, len(gain), len(gain))].sum() for _ in range(n_boot)])
    return {
        "cells": len(df), "swings": int(df["swings"].sum()), "games": len(gain),
        "lambda": float(res.params["delta"]), "lambda_se": float(res.bse["delta"]),
        "sd_delta": float(df["delta"].std()),
        "loglik_gain": float(gain.sum()),
        "loglik_gain_lo90": float(np.quantile(boots, 0.05)),
        "loglik_gain_hi90": float(np.quantile(boots, 0.95)),
        "share_boot_gain_positive": float((boots > 0).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--cells", type=Path, default=Path("data/processed/cells.parquet"))
    ap.add_argument("--seasons", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--out", type=Path, default=Path("results/validation"))
    ap.add_argument("--unlock-test", action="store_true")
    args = ap.parse_args()
    if any(s >= 2026 for s in args.seasons) and not args.unlock_test:
        raise SystemExit("2026 is the locked test season. See TEST_PLAN_2026.md.")

    frozen = json.loads(args.frozen.read_text())
    if set(args.seasons) & set(frozen["seasons"]):
        raise SystemExit("Validation seasons overlap the seasons the frozen model was fit on.")
    cells = pd.read_parquet(args.cells)
    df = prepare(cells[cells["season"].isin(args.seasons)], frozen)
    rng = np.random.default_rng(20261210)

    groups = {
        "fastballs_and_changeup (FF, SI, CH)": ["FF", "SI", "CH"],
        "four_seam (FF)": ["FF"], "sinker (SI)": ["SI"], "changeup (CH)": ["CH"],
        "breaking (CU, KC, SL, ST)": ["CU", "KC", "SL", "ST"],
        "all pitch types": sorted(df["pitch_type"].unique()),
    }
    out = {"frozen_seasons": frozen["seasons"], "validation_seasons": args.seasons,
           "groups": {name: evaluate(df[df["pitch_type"].isin(types)], rng)
                      for name, types in groups.items()}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frozen_effect_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

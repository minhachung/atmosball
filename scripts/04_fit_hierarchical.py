"""Fit the hierarchical models on the development seasons.

Stages (run any subset):
  sim       fit the whiff model to data simulated on the real design with known sigma_b
  movement  fit the movement model (vertical break)
  whiff     fit the whiff model
  perm      refit the whiff model with within-park density shuffled among each
            pitcher's own games in the same park, month and season (--shuffle park_month),
            or with only its day-to-day part shuffled across the pitcher's season
            (--shuffle anomaly)

Usage: python scripts/04_fit_hierarchical.py --stages sim movement whiff perm
"""

import argparse
import json
import time
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from atmosball.models import hierarchical as h

SUMMARY_VARS = ["beta_within", "beta_between", "gamma", "theta", "sigma_b", "sigma_pp",
                "sigma_pps", "sigma_park", "sigma_km", "sigma_pppark", "alpha"]


def summarize(idata, d: h.Design, extra: list[str] | None = None) -> dict:
    """Posterior mean, sd, 90% interval, r-hat and effective sample size per parameter."""
    names = [v for v in SUMMARY_VARS + (extra or []) if v in idata.posterior.data_vars]
    rhat, ess = az.rhat(idata, var_names=names), az.ess(idata, var_names=names)
    labels = {"beta_within": d.pitch_types, "beta_between": d.pitch_types,
              "alpha": d.pitch_types, "gamma": d.trait_names, "theta": d.control_names}
    out = {}
    for var in names:
        x = idata.posterior[var].to_numpy()
        x = x.reshape(x.shape[0] * x.shape[1], -1)
        r, e = np.atleast_1d(rhat[var].to_numpy()), np.atleast_1d(ess[var].to_numpy())
        for j in range(x.shape[1]):
            label = f"{var}[{labels[var][j]}]" if var in labels else var
            out[label] = {"mean": float(x[:, j].mean()), "sd": float(x[:, j].std()),
                          "lo90": float(np.quantile(x[:, j], 0.05)),
                          "hi90": float(np.quantile(x[:, j], 0.95)),
                          "r_hat": float(r[j]), "ess": float(e[j])}
    return out


def simulate_whiffs(d: h.Design, sigma_b: float, rng: np.random.Generator) -> np.ndarray:
    """Whiff counts on the real design with a known spread of slopes and no league effect."""
    df = d.frame
    base = df.groupby("pps_key")[["whiffs", "swings"]].transform("sum")
    p0 = ((base["whiffs"] + 5) / (base["swings"] + 20)).to_numpy()
    b = rng.normal(0, sigma_b, len(d.pp_k))
    eta = np.log(p0 / (1 - p0)) + d.d_within * b[d.pp]
    return rng.binomial(df["swings"].to_numpy(), 1 / (1 + np.exp(-eta)))


def shuffle_within(d: h.Design, rng: np.random.Generator) -> np.ndarray:
    """Permute within-park density across a pitcher's games in one park, month and season."""
    df = d.frame
    games = df.drop_duplicates(["pitcher", "game_pk"])[
        ["pitcher", "game_pk", "venue_id", "month", "season"]].copy()
    games["dw"] = d.d_within[games.index]
    games["dw"] = games.groupby(["pitcher", "venue_id", "month", "season"])["dw"].transform(
        lambda s: rng.permutation(s.to_numpy()))
    return df.merge(games[["pitcher", "game_pk", "dw"]], on=["pitcher", "game_pk"],
                    how="left")["dw"].to_numpy()


def shuffle_anomaly(d: h.Design, rng: np.random.Generator) -> np.ndarray:
    """Permute the day-to-day part of within-park density across a pitcher's games in a season.

    Within-park density is split into the average for that park, month and season and the
    game's departure from it. Only the departure is permuted, across all of the pitcher's
    games that season, so every game moves while each game keeps its park and its seasonal
    level. ``shuffle_within`` leaves most games untouched, because a pitcher rarely has two
    starts in the same park and month.
    """
    df = d.frame
    games = df.drop_duplicates(["pitcher", "game_pk"])[
        ["pitcher", "game_pk", "venue_id", "month", "season"]].copy()
    games["dw"] = d.d_within[games.index]
    per_game = games.drop_duplicates("game_pk")
    level = per_game.groupby(["venue_id", "month", "season"])["dw"].mean().rename("level")
    games = games.join(level, on=["venue_id", "month", "season"])
    games["anomaly"] = games["dw"] - games["level"]
    games["anomaly"] = games.groupby(["pitcher", "season"])["anomaly"].transform(
        lambda s: rng.permutation(s.to_numpy()))
    games["dw"] = games["level"] + games["anomaly"]
    return df.merge(games[["pitcher", "game_pk", "dw"]], on=["pitcher", "game_pk"],
                    how="left")["dw"].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["sim", "movement", "whiff", "perm"])
    ap.add_argument("--cells", type=Path, default=Path("data/processed/cells.parquet"))
    ap.add_argument("--seasons", type=int, nargs="+", default=[2020, 2021, 2022, 2023])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--perms", type=int, default=8)
    ap.add_argument("--sim-sigmas", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--shuffle", choices=["park_month", "anomaly"], default="park_month",
                    help="perm stage: park_month is the original shuffle; anomaly moves every game")
    ap.add_argument("--game-effect", action="store_true",
                    help="add a pitcher-game effect to the whiff model (robustness refits)")
    args = ap.parse_args()

    cells = pd.read_parquet(args.cells)
    cells = cells[cells["season"].isin(args.seasons)]
    if cells["season"].max() >= 2026 and not args.unlock_test:
        raise SystemExit("2026 is the locked test season. See TEST_PLAN_2026.md.")
    d = h.make_design(cells)
    rng = np.random.default_rng(20261209)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"seasons": sorted(int(s) for s in cells["season"].unique()),
            "cells": len(d.frame), "pitcher_pitches": len(d.pp_k),
            "pitchers": int(d.frame["pitcher"].nunique()), "pitch_types": d.pitch_types}

    def save(name: str, payload: dict) -> None:
        (args.out / f"{name}.json").write_text(json.dumps({**meta, **payload}, indent=2))
        print(name, "saved", flush=True)

    if "sim" in args.stages:
        rows = []
        for sigma in args.sim_sigmas:
            t = time.time()
            y = simulate_whiffs(d, sigma, rng)
            idata = h.fit(h.whiff_model(d, whiffs=y), draws=args.draws, tune=args.draws)
            s = summarize(idata, d)["sigma_b"]
            rows.append({"true_sigma_b": sigma, **s, "seconds": time.time() - t})
            print(rows[-1], flush=True)
            save("sim_recovery", {"runs": rows})

    if "movement" in args.stages:
        t = time.time()
        idata = h.fit(h.movement_model(d, "ivb"), draws=args.draws, tune=args.draws)
        s = summarize(idata, d, ["c_spin", "c_velo"])
        save("movement_ivb", {"cells_used": len(h.movement_rows(d, "ivb")),
                              "note": "divide slopes by log(1.1)=0.0953 for elasticity",
                              "summary": s, "diagnostics": h.diagnostics(idata),
                              "seconds": time.time() - t})

    if "whiff" in args.stages:
        t = time.time()
        idata = h.fit(h.whiff_model(d, game_effect=args.game_effect), draws=args.draws,
                      tune=args.draws)
        s = summarize(idata, d, ["sigma_game"] if args.game_effect else None)
        b = idata.posterior["b"].to_numpy().reshape(-1, len(d.pp_k)).T
        pp = (d.frame.drop_duplicates("pp_key").set_index("pp_key")
              [["player_name", "pitch_type"]].loc[pd.unique(d.frame["pp_key"])])
        pp["b_mean"], pp["b_sd"] = b.mean(1), b.std(1)
        pp["lo90"], pp["hi90"] = np.quantile(b, 0.05, 1), np.quantile(b, 0.95, 1)
        pp["excludes_zero"] = (pp["lo90"] > 0) | (pp["hi90"] < 0)
        pp.to_csv(args.out / "whiff_pitcher_pitch_slopes.csv")
        save("whiff", {"summary": s, "n_excluding_zero": int(pp["excludes_zero"].sum()),
                       "game_effect": args.game_effect, "diagnostics": h.diagnostics(idata),
                       "seconds": time.time() - t})

    if "perm" in args.stages:
        rows = []
        for i in range(args.perms):
            shuffle = shuffle_anomaly if args.shuffle == "anomaly" else shuffle_within
            dw = shuffle(d, rng)
            moved = float((~np.isclose(dw, d.d_within)).mean())
            idata = h.fit(h.whiff_model(d, d_within=dw, game_effect=args.game_effect),
                          draws=args.draws, tune=args.draws, seed=100 + i)
            b = idata.posterior["b"].to_numpy().reshape(-1, len(d.pp_k)).T
            lo, hi = np.quantile(b, 0.05, 1), np.quantile(b, 0.95, 1)
            sb = idata.posterior["sigma_b"].to_numpy()
            rows.append({"perm": i, "sigma_b_mean": float(sb.mean()),
                         "n_excluding_zero": int(((lo > 0) | (hi < 0)).sum()),
                         "share_of_cells_moved": moved,
                         "divergences": h.diagnostics(idata)["divergences"]})
            print(rows[-1], flush=True)
            save("whiff_permutation", {"shuffle": args.shuffle, "game_effect": args.game_effect,
                                       "runs": rows})


if __name__ == "__main__":
    main()

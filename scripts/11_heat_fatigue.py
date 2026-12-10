"""Exploratory heat-fatigue study: do starters fade faster within a start on hot days?

For each start, the main fastball's velocity and spin in pitches 1-25 are compared with pitches
51-75, a window most starts reach. The fade (late minus early) is regressed on game-time
temperature with pitcher-season and park-season fixed effects. Closed-roof games are the
placebo. A second model checks selection: whether starts are cut short in heat.

Usage: python scripts/11_heat_fatigue.py --data-dir /home/user/abdata --seasons 2022 2023
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

FASTBALLS = ["FF", "SI", "FC"]


def starts(data_dir: Path, seasons: list[int]) -> pd.DataFrame:
    rows = []
    for s in seasons:
        p = pd.read_parquet(data_dir / "interim" / f"pitches_{s}.parquet")
        g = pd.read_parquet(data_dir / "interim" / f"games_{s}.parquet")
        g = g.dropna(subset=["temperature_2m", "dew_point_2m"])
        p = p.merge(g[["game_pk", "venue_id", "indoor", "temperature_2m", "dew_point_2m",
                       "day_night"]], on="game_pk", how="inner")
        p = p.sort_values(["game_pk", "at_bat_number", "pitch_number"])
        # The starter is the first pitcher to throw for each side.
        first = p.groupby(["game_pk", "inning_topbot"])["pitcher"].transform("first")
        p = p[p["pitcher"] == first].copy()
        p["count"] = p.groupby(["game_pk", "pitcher"]).cumcount() + 1
        tot = p[p["pitch_type"].isin(FASTBALLS)].groupby(["pitcher", "pitch_type"]).size()
        main = tot.reset_index(name="k").sort_values("k").groupby("pitcher").tail(1)
        main = main.set_index("pitcher")["pitch_type"]
        p["is_main"] = p["pitch_type"] == p["pitcher"].map(main)
        game = p.groupby(["game_pk", "pitcher"]).agg(
            pitches=("count", "max"), venue_id=("venue_id", "first"), indoor=("indoor", "first"),
            temp=("temperature_2m", "first"), dew=("dew_point_2m", "first"),
            day=("day_night", "first")).reset_index()
        m = p[p["is_main"] & p["release_speed"].notna() & p["release_spin_rate"].notna()]
        for name, lo, hi in (("early", 1, 25), ("late", 51, 75)):
            w = m[m["count"].between(lo, hi)].groupby(["game_pk", "pitcher"]).agg(
                **{f"velo_{name}": ("release_speed", "mean"),
                   f"spin_{name}": ("release_spin_rate", "mean"),
                   f"n_{name}": ("release_speed", "size")}).reset_index()
            game = game.merge(w, on=["game_pk", "pitcher"], how="left")
        game["season"] = s
        rows.append(game)
    d = pd.concat(rows, ignore_index=True)
    d["indoor"] = d["indoor"].astype(bool)
    out = (~d["indoor"]).astype(float)
    d["outdoor"] = out
    d["temp10"] = d["temp"] / 10.0
    d["temp_out"], d["temp_in"] = d["temp10"] * out, d["temp10"] * (1 - out)
    d["dew_out"], d["dew_in"] = d["dew"] / 10.0 * out, d["dew"] / 10.0 * (1 - out)
    d["hot_out"] = ((d["temp"] >= 30) & ~d["indoor"]).astype(float)
    d["warm_out"] = (d["temp"].between(25, 30, inclusive="left") & ~d["indoor"]).astype(float)
    d["cold_out"] = ((d["temp"] < 15) & ~d["indoor"]).astype(float)
    d["day_game"] = (d["day"] == "day").astype(float)
    d["velo_fade"] = d["velo_late"] - d["velo_early"]
    d["spin_fade"] = d["spin_late"] - d["spin_early"]
    d["reached_75"] = (d["pitches"] >= 75).astype(float)
    return d


def demean(d: pd.DataFrame, cols: list[str], iters: int = 30) -> pd.DataFrame:
    out = d[cols].astype(float).copy()
    g1 = d.groupby(["season", "pitcher"]).ngroup().to_numpy()
    g2 = d.groupby(["season", "venue_id"]).ngroup().to_numpy()
    for col in cols:
        v = out[col].to_numpy().copy()
        for _ in range(iters):
            for g in (g1, g2):
                v = v - (np.bincount(g, weights=v) / np.bincount(g))[g]
        out[col] = v
    return out


def fit(d: pd.DataFrame, y: str, xs: list[str]) -> dict:
    d = d.dropna(subset=[y, *xs])
    size = d.groupby(["season", "pitcher"])["game_pk"].transform("nunique")
    d = d[size >= 5]
    dm = demean(d, [y, *xs])
    res = sm.OLS(dm[y], dm[xs]).fit(cov_type="cluster",
                                    cov_kwds={"groups": d["game_pk"].to_numpy()})
    out = {"n_starts": int(len(d)), "mean_y": float(d[y].mean()),
           "coef": {x: [float(res.params[x]), float(res.bse[x])] for x in xs}}
    if "temp_out" in xs and "temp_in" in xs:
        r = np.zeros(len(xs))
        r[xs.index("temp_out")], r[xs.index("temp_in")] = 1.0, -1.0
        t = res.t_test(r)
        out["temp_weather"] = [float(t.effect[0]), float(t.sd[0][0])]
    return out


LINEAR = ["temp_out", "temp_in", "dew_out", "dew_in", "outdoor", "day_game"]
BINS = ["cold_out", "warm_out", "hot_out", "outdoor", "day_game"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    d = starts(args.data_dir, args.seasons)
    full = d[(d["n_early"] >= 5) & (d["n_late"] >= 5)]
    out = {"seasons": args.seasons, "starts": int(len(d)), "starts_with_both_windows":
           int(len(full)), "share_reaching_75": float(d["reached_75"].mean()),
           "outdoor_starts_30c_plus": int(d["hot_out"].sum()),
           "units": "linear slopes per 10 C; bins relative to outdoor 15-25 C",
           "results": {}}
    for y in ("velo_fade", "spin_fade", "velo_early", "spin_early"):
        out["results"][y] = {"linear": fit(full, y, LINEAR), "bins": fit(full, y, BINS)}
    for y in ("reached_75", "pitches"):
        out["results"][y] = {"linear": fit(d, y, LINEAR), "bins": fit(d, y, BINS)}
    text = json.dumps(out, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print({k: v for k, v in out.items() if k != "results"})
    for y, r in out["results"].items():
        f = r["linear"]
        co = f["coef"]
        print(f"{y:11s} n={f['n_starts']} mean {f['mean_y']:+.3f} | "
              f"T_out {co['temp_out'][0]:+.3f} ({co['temp_out'][0]/co['temp_out'][1]:+.1f}) "
              f"T_in {co['temp_in'][0]:+.3f} ({co['temp_in'][0]/co['temp_in'][1]:+.1f}) "
              f"T_wx {f['temp_weather'][0]:+.3f} ({f['temp_weather'][0]/f['temp_weather'][1]:+.1f}) "
              f"dew_out {co['dew_out'][0]:+.3f} ({co['dew_out'][0]/co['dew_out'][1]:+.1f})")
        b = r["bins"]["coef"]
        print("            bins: " + "  ".join(
            f"{k} {b[k][0]:+.3f} ({b[k][0]/b[k][1]:+.1f})" for k in ("cold_out", "warm_out",
                                                                      "hot_out")))


if __name__ == "__main__":
    main()

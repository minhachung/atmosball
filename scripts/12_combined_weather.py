"""Exploratory combined weather model: density, temperature, humidity, rain and wind together.

Unit: pitcher-game-pitch type in outdoor games. Fixed effects for pitcher-season-pitch type and
park-season, so every weather slope is read from day-to-day changes at the same park for the
same pitcher. The model is fitted on the development seasons, frozen, and then asked to predict
the check seasons. ``lambda`` is the share of the frozen weather effect that shows up there
(1 = full size, 0 = none).

Usage:
  python scripts/12_combined_weather.py --data-dir /home/user/abdata \
      --dev 2020 2021 2022 2023 --check 2024 2025 2026 --out results/exploratory_combined
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from atmosball import wind

GROUPS = {"fastball_changeup": ["FF", "SI", "CH"], "breaking": ["SL", "ST", "SV", "CU", "KC"]}
WEATHER = ["log_density", "temp10", "dew10", "rain", "wind_in", "push_with_break"]
CONTROLS = ["home", "same_hand", "post_sticky"]
OUTCOMES = {"whiff": "n_swing", "ivb_abs": "n", "hb_abs": "n", "velo": "n", "spin": "n"}


def sun_elevation(when_utc: pd.Series, lat, lon) -> np.ndarray:
    """Approximate solar elevation in degrees (good to about one degree)."""
    t = pd.to_datetime(when_utc, utc=True)
    doy = t.dt.dayofyear.to_numpy(float)
    hour = (t.dt.hour + t.dt.minute / 60.0).to_numpy(float)
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    solar_time = hour * 60 + eqt + 4 * np.asarray(lon, float)
    ha = np.deg2rad(solar_time / 4.0 - 180.0)
    la = np.deg2rad(np.asarray(lat, float))
    return np.rad2deg(np.arcsin(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)))


def load(data_dir: Path, seasons: list[int]) -> pd.DataFrame:
    frames = []
    for s in seasons:
        p = pd.read_parquet(data_dir / "interim" / f"pitches_{s}.parquet")
        g = pd.read_parquet(data_dir / "interim" / f"games_{s}.parquet")
        g = g.merge(wind.fetch_azimuths(s), on="venue_id", how="left")
        g = g[~g["indoor"].astype(bool)].dropna(
            subset=["azimuth", "wind_speed_10m", "log_density", "temperature_2m", "dew_point_2m"])
        g = g.copy()
        g["head"], g["cross"] = wind.from_model(g["wind_speed_10m"], g["wind_direction_10m"],
                                                g["azimuth"])
        cols = ["game_pk", "venue_id", "lat", "lon", "first_pitch_utc", "log_density",
                "temperature_2m", "dew_point_2m", "precipitation", "condition", "head", "cross"]
        p = p.merge(g[cols], on="game_pk", how="inner")
        p["season"] = s
        frames.append(p)
    p = pd.concat(frames, ignore_index=True)
    p = p.dropna(subset=["pitch_type", "release_speed", "release_spin_rate", "hb_in", "ivb_in"])
    p["home"] = (p["inning_topbot"] == "Top").astype(float)
    p["same_hand"] = (p["p_throws"] == p["stand"]).astype(float)
    return p


def cells(p: pd.DataFrame, extra_keys: list[str] | None = None) -> pd.DataFrame:
    keys = ["season", "game_pk", "venue_id", "pitcher", "pitch_type"] + (extra_keys or [])
    sw = p[p["is_swing"]].groupby(keys).agg(n_swing=("is_whiff", "size"),
                                            whiff=("is_whiff", "mean")).reset_index()
    c = p.groupby(keys).agg(
        n=("release_speed", "size"), velo=("release_speed", "mean"),
        spin=("release_spin_rate", "mean"), hb=("hb_in", "mean"), ivb=("ivb_in", "mean"),
        home=("home", "first"), same_hand=("same_hand", "mean"),
        log_density=("log_density", "first"), temp=("temperature_2m", "first"),
        dew=("dew_point_2m", "first"), precip=("precipitation", "first"),
        condition=("condition", "first"), head=("head", "first"), cross=("cross", "first"),
        date=("first_pitch_utc", "first"), lat=("lat", "first"), lon=("lon", "first"),
    ).reset_index().merge(sw, on=keys, how="left")
    c = c[c["n"] >= 5].copy()
    c["n_swing"] = c["n_swing"].fillna(0)
    mean_hb = c.groupby(["season", "pitcher", "pitch_type"])["hb"].transform("mean")
    mean_ivb = c.groupby(["season", "pitcher", "pitch_type"])["ivb"].transform("mean")
    c["hb_abs"] = c["hb"] * np.sign(mean_hb)
    c["ivb_abs"] = c["ivb"] * np.sign(mean_ivb)
    c["temp10"], c["dew10"] = c["temp"] / 10.0, c["dew"] / 10.0
    wet = c["condition"].fillna("").str.lower().isin(["rain", "drizzle"]) | (c["precip"] > 0.2)
    c["rain"] = wet.astype(float)
    # Wind blowing in from centre field is the component that reached the pitches in the
    # measurement check; the sideways push at field level runs against the wind above the park.
    c["wind_in"] = (-c["head"]).clip(lower=0)
    c["push_with_break"] = -c["cross"] * np.sign(mean_hb)
    d = pd.to_datetime(c["date"], utc=True)
    c["post_sticky"] = ((d >= "2021-06-21") & (c["season"] == 2021)).astype(float)
    return c


def demean(c: pd.DataFrame, cols: list[str], w: np.ndarray, iters: int = 30) -> pd.DataFrame:
    out = c[cols].astype(float).copy()
    g1 = c.groupby(["season", "pitcher", "pitch_type"]).ngroup().to_numpy()
    g2 = c.groupby(["season", "venue_id"]).ngroup().to_numpy()
    for col in cols:
        v = out[col].to_numpy().copy()
        for _ in range(iters):
            for g in (g1, g2):
                v = v - (np.bincount(g, weights=v * w) / np.bincount(g, weights=w))[g]
        out[col] = v
    return out


def prep(c: pd.DataFrame, y: str, xs: list[str]):
    wcol = OUTCOMES[y]
    d = c.dropna(subset=[y, *xs])
    d = d[d[wcol] >= 5]
    size = d.groupby(["season", "pitcher", "pitch_type"])["game_pk"].transform("nunique")
    d = d[size >= 3]
    w = d[wcol].to_numpy(float)
    return d, demean(d, [y, *xs], w), w


def fit(c: pd.DataFrame, y: str, xs: list[str]):
    d, dm, w = prep(c, y, xs)
    res = sm.WLS(dm[y], dm[xs], weights=w).fit(cov_type="cluster",
                                               cov_kwds={"groups": d["game_pk"].to_numpy()})
    sd = {x: float(np.sqrt(np.average(dm[x] ** 2, weights=w))) for x in xs}
    return res, {"n_cells": int(len(d)),
                 "coef": {x: [float(res.params[x]), float(res.bse[x])] for x in xs},
                 "within_sd": sd,
                 "typical_swing": {x: float(res.params[x] * sd[x]) for x in xs}}


def frozen_check(c: pd.DataFrame, y: str, coef: dict, xs: list[str]) -> dict:
    """Regress the check-season outcome on the index built from frozen development slopes."""
    all_x = list(dict.fromkeys(xs + CONTROLS))
    d, dm, w = prep(c, y, all_x)
    index = sum(coef[x][0] * dm[x] for x in xs)
    X = pd.concat([index.rename("index"), dm[CONTROLS]], axis=1)
    X = X.loc[:, X.std() > 0]
    res = sm.WLS(dm[y], X, weights=w).fit(cov_type="cluster",
                                          cov_kwds={"groups": d["game_pk"].to_numpy()})
    return {"n_cells": int(len(d)), "lambda": float(res.params["index"]),
            "se": float(res.bse["index"])}


def shadow_check(p: pd.DataFrame) -> dict:
    """One model: whiffs per swing by sun height, with night as the reference."""
    p = p.copy()
    minutes = (p["inning"] - 1) * 20 + np.where(p["inning_topbot"] == "Bot", 10, 0)
    when = pd.to_datetime(p["first_pitch_utc"], utc=True) + pd.to_timedelta(minutes, unit="m")
    p["sun"] = sun_elevation(when, p["lat"], p["lon"])
    p["sun_bin"] = pd.cut(p["sun"], [-90, -6, 5, 30, 50, 90],
                          labels=["night", "dusk", "low_sun", "mid_sun", "high_sun"])
    c = cells(p, ["sun_bin"])
    c = c[c["n_swing"] >= 5].copy()
    xs = []
    for b in ["dusk", "low_sun", "mid_sun", "high_sun"]:
        c[b] = (c["sun_bin"] == b).astype(float)
        xs.append(b)
    xs += ["log_density", "home", "same_hand", "post_sticky"]
    _, out = fit(c, "whiff", xs)
    out["swings_by_bin"] = {str(k): int(v) for k, v in
                            c.groupby("sun_bin", observed=True)["n_swing"].sum().items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--dev", type=int, nargs="+", required=True)
    ap.add_argument("--check", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    p_dev, p_chk = load(args.data_dir, args.dev), load(args.data_dir, args.check)
    dev, chk = cells(p_dev), cells(p_chk)
    out = {"dev": args.dev, "check": args.check, "groups": {}}
    xs = WEATHER + CONTROLS
    for gname, types in GROUPS.items():
        d, k = dev[dev["pitch_type"].isin(types)], chk[chk["pitch_type"].isin(types)]
        out["groups"][gname] = {}
        for y in OUTCOMES:
            _, full = fit(d, y, xs)
            _, dens = fit(d, y, ["log_density"] + CONTROLS)
            _, refit = fit(k, y, [x for x in xs if x != "post_sticky"])
            full["frozen_check_all_weather"] = frozen_check(k, y, full["coef"], WEATHER)
            full["frozen_check_density_only"] = frozen_check(k, y, dens["coef"], ["log_density"])
            full["frozen_check_non_density"] = frozen_check(k, y, full["coef"], WEATHER[1:])
            full["density_only_coef"] = dens["coef"]["log_density"]
            full["refit_on_check"] = refit["coef"]
            out["groups"][gname][y] = full
    out["shadow_check"] = shadow_check(pd.concat([p_dev, p_chk], ignore_index=True))
    (args.out / "combined_weather.json").write_text(json.dumps(out, indent=2) + "\n")

    for gname, r in out["groups"].items():
        for y, f in r.items():
            print(f"\n{gname} / {y}  cells {f['n_cells']}")
            for x in WEATHER:
                b, se = f["coef"][x]
                rb, rse = f["refit_on_check"][x]
                print(f"  {x:16s} {b:+9.4f} (t {b/se:+5.1f})  typical swing {f['typical_swing'][x]:+8.4f}"
                      f"   | refit on check {rb:+9.4f} (t {rb/rse:+5.1f})")
            for name in ("all_weather", "density_only", "non_density"):
                c = f["frozen_check_" + name]
                print(f"  frozen check, {name:13s}: lambda {c['lambda']:+.2f} (se {c['se']:.2f})")
    s = out["shadow_check"]
    print("\nshadow check (whiff vs night):",
          {k: (round(v[0], 4), round(v[0] / v[1], 1)) for k, v in s["coef"].items()
           if k in ("dusk", "low_sun", "mid_sun", "high_sun")}, s["swings_by_bin"])


if __name__ == "__main__":
    main()

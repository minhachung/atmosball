"""Exploratory: do individual pitchers differ in how temperature changes their velocity and spin?

For each pitcher-season, the main fastball's game means (outdoor games only) are regressed on
temperature and day of season. The test of real individual differences is persistence: slopes
from one season should predict the same pitcher's slopes in the next, and slopes from
odd-numbered games should match those from even-numbered games.

Usage: python scripts/10_grip_pitcher_slopes.py --data-dir /home/user/abdata --seasons 2022 2023
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("grip", Path(__file__).with_name("09_grip_check.py"))
grip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grip)

FASTBALLS = ["FF", "SI", "FC"]
MIN_GAMES = 15


def slope(d: pd.DataFrame, y: str, quad: bool) -> tuple[float, float]:
    """Weighted least squares slope of y on temperature (per 10 C), controlling day of season."""
    w = d["n"].to_numpy(float)
    X = np.column_stack([np.ones(len(d)), d["temp10"], d["doy"]] + ([d["doy2"]] if quad else []))
    yv = d[y].to_numpy(float)
    XtW = X.T * w
    cov = np.linalg.inv(XtW @ X)
    beta = cov @ XtW @ yv
    resid = yv - X @ beta
    sigma2 = float((w * resid ** 2).sum() / (len(d) - X.shape[1]))
    return float(beta[1]), float(np.sqrt(sigma2 * cov[1, 1]))


def slopes(c: pd.DataFrame, y: str, half: int | None = None, quad: bool = False,
           min_games: int = MIN_GAMES) -> pd.DataFrame:
    rows = []
    for (season, pitcher), d in c.groupby(["season", "pitcher"]):
        d = d.sort_values("date")
        if half is not None:
            d = d.iloc[half::2]
        if len(d) < (min_games if half is None else max(min_games // 2, 6)) or d["temp10"].std() < 0.3:
            continue
        b, se = slope(d, y, quad)
        rows.append({"season": season, "pitcher": pitcher, "b": b, "se": se, "games": len(d)})
    return pd.DataFrame(rows)


def wcorr(a, b, w) -> float:
    a, b, w = map(np.asarray, (a, b, w))
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    cov = np.average((a - ma) * (b - mb), weights=w)
    return float(cov / np.sqrt(np.average((a - ma) ** 2, weights=w)
                               * np.average((b - mb) ** 2, weights=w)))


def persistence(x: pd.DataFrame, y: pd.DataFrame, on: list[str], rng) -> dict:
    m = x.merge(y, on=on, suffixes=("_1", "_2"))
    if len(m) < 20:
        return {"pairs": int(len(m))}
    w = 1.0 / (m["se_1"] ** 2 + m["se_2"] ** 2)
    r = wcorr(m["b_1"], m["b_2"], w)
    null = [wcorr(m["b_1"], rng.permutation(m["b_2"].to_numpy()), w) for _ in range(2000)]
    return {"pairs": int(len(m)), "corr": r,
            "chance_band_95": [float(np.quantile(null, 0.025)), float(np.quantile(null, 0.975))]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(7)

    c = grip.cells(grip.load(args.data_dir, args.seasons))
    c = c[~c["indoor"] & c["pitch_type"].isin(FASTBALLS)].copy()
    # Keep each pitcher-season's most-thrown fastball.
    tot = c.groupby(["season", "pitcher", "pitch_type"])["n"].sum().reset_index()
    top = tot.sort_values("n").groupby(["season", "pitcher"]).tail(1)
    c = c.merge(top[["season", "pitcher", "pitch_type"]], on=["season", "pitcher", "pitch_type"])
    # Remove park-season means so park quirks in tracking do not enter the slopes.
    for y in ("velo", "spin_per_mph", "spin"):
        c[y] = c[y] - c.groupby(["season", "venue_id"])[y].transform("mean")

    out = {"seasons": args.seasons, "results": {}}
    variants = {
        "all outdoor games, linear day trend": (c, False, MIN_GAMES),
        "home games only, curved day trend": (c[c["home"]], True, 12),
        "road games only, curved day trend": (c[~c["home"]], True, 12),
    }
    for vname, (cc, quad, mg) in variants.items():
        out["results"][vname] = {}
        for y in ("velo", "spin_per_mph", "spin"):
            s = slopes(cc, y, quad=quad, min_games=mg)
            w = 1.0 / s["se"] ** 2
            mean = float(np.average(s["b"], weights=w))
            true_var = float(np.average((s["b"] - mean) ** 2, weights=w)
                             - np.average(s["se"] ** 2, weights=w))
            nxt = s.assign(season=s["season"] - 1)
            out["results"][vname][y] = {
                "pitcher_seasons": int(len(s)), "mean_slope_per_10c": mean,
                "median_se": float(s["se"].median()),
                "implied_true_sd": float(np.sqrt(max(true_var, 0.0))),
                "year_to_year": persistence(s, nxt, ["season", "pitcher"], rng),
                "odd_even_games": persistence(slopes(cc, y, 0, quad, mg), slopes(cc, y, 1, quad, mg),
                                              ["season", "pitcher"], rng),
            }
    # Home slopes in one season against road slopes in the same season: different parks,
    # same pitcher, same calendar.
    out["results"]["home vs road, same season"] = {
        y: persistence(slopes(c[c["home"]], y, quad=True, min_games=12),
                       slopes(c[~c["home"]], y, quad=True, min_games=12),
                       ["season", "pitcher"], rng)
        for y in ("velo", "spin_per_mph", "spin")}
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

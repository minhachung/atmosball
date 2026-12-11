"""Do pitcher-pitch slopes from one fit reappear in another?

Reads two ``whiff_pitcher_pitch_slopes.csv`` files written by ``04_fit_hierarchical.py`` and
correlates the slope deviations of the pitcher-pitches present in both. The reference range
comes from shuffling which pitcher-pitch is paired with which.

Usage: python scripts/05_slope_persistence.py --a results/frozen_dev --b results/test_2026 \
           --out results/test_2026/slope_persistence.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def persistence(a: pd.DataFrame, b: pd.DataFrame, rng: np.random.Generator,
                n_shuffle: int = 2000) -> dict:
    both = a[["b_mean"]].join(b[["b_mean"]], how="inner", lsuffix="_a", rsuffix="_b")
    x, y = both["b_mean_a"].to_numpy(), both["b_mean_b"].to_numpy()
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_shuffle)])
    return {
        "pitcher_pitches_in_both": len(both),
        "correlation": float(np.corrcoef(x, y)[0, 1]),
        "shuffled_pairing_90pct": [float(np.quantile(null, 0.05)), float(np.quantile(null, 0.95))],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    name = "whiff_pitcher_pitch_slopes.csv"
    a = pd.read_csv(args.a / name, index_col="pp_key")
    b = pd.read_csv(args.b / name, index_col="pp_key")
    out = persistence(a, b, np.random.default_rng(20261210))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

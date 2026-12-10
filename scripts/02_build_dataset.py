"""Build the pitcher-game-pitch-type table for a set of seasons.

Usage: python scripts/02_build_dataset.py --seasons 2020 2021 2022 2023
"""

import argparse
from pathlib import Path

import pandas as pd

from atmosball.features import build_cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--unlock-test", action="store_true")
    args = ap.parse_args()
    if any(s >= 2026 for s in args.seasons) and not args.unlock_test:
        raise SystemExit("2026 is the locked test season. See TEST_PLAN_2026.md.")

    frames = []
    for season in args.seasons:
        pitches = pd.read_parquet(args.data_dir / "interim" / f"pitches_{season}.parquet")
        games = pd.read_parquet(args.data_dir / "interim" / f"games_{season}.parquet")
        cells = build_cells(pitches, games)
        cells["season"] = season
        first_pitch = games.set_index("game_pk")["first_pitch_utc"]
        # March joins April and October joins September.
        cells["month"] = cells["game_pk"].map(first_pitch).dt.month.clip(4, 9)
        frames.append(cells)
        print(season, len(cells))
    out = args.data_dir / "processed" / "cells.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out, index=False)


if __name__ == "__main__":
    main()

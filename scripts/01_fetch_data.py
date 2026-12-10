"""Download one season of pitches, game metadata and weather.

Usage: python scripts/01_fetch_data.py --season 2023
"""

import argparse
from datetime import date
from pathlib import Path

from atmosball.data import games as games_mod
from atmosball.data import statcast, weather

# Regular-season date ranges. 2026 is the locked test season: it needs --unlock-test.
# Its range is wide on purpose; only regular-season games are kept.
SEASONS = {
    2020: ("2020-07-23", "2020-09-27"),
    2021: ("2021-04-01", "2021-10-03"),
    2022: ("2022-04-07", "2022-10-05"),
    2023: ("2023-03-30", "2023-10-02"),
    2024: ("2024-03-20", "2024-09-30"),
    2025: ("2025-03-18", "2025-09-28"),
    2026: ("2026-03-20", "2026-10-05"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True, choices=sorted(SEASONS))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--unlock-test", action="store_true")
    args = ap.parse_args()
    if args.season >= 2026 and not args.unlock_test:
        raise SystemExit("2026 is the locked test season. See TEST_PLAN_2026.md.")

    start, end = SEASONS[args.season]
    raw = args.data_dir / "raw" / str(args.season)
    interim = args.data_dir / "interim"
    interim.mkdir(parents=True, exist_ok=True)

    paths = statcast.fetch_season(date.fromisoformat(start), date.fromisoformat(end), raw)
    pitches = statcast.load_pitches(paths)
    pitches.to_parquet(interim / f"pitches_{args.season}.parquet", index=False)
    print(f"pitches: {len(pitches):,}")

    games = games_mod.fetch_games(start, end)
    wx = weather.weather_for_games(games, start, end)
    games = games.merge(wx, on="game_pk", how="left")
    games.to_parquet(interim / f"games_{args.season}.parquet", index=False)
    print(f"games: {len(games):,}  indoor: {int(games['indoor'].sum()):,}")


if __name__ == "__main__":
    main()

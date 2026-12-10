# Cold and dry-air grip study (exploratory, 2022 to 2026)

Exploratory only. These seasons were used in the density study and nothing here is confirmed.
2021 is left out because the mid-season sticky-substance enforcement changed spin rates.

## League-wide (scripts/09_grip_check.py)

224,403 pitcher-game-pitch-type cells, fixed effects for pitcher-season-pitch type and
park-season, a curved day-of-season trend, standard errors clustered by game. Slopes are per
10 C of game-time temperature. The weather effect is the outdoor slope minus the closed-roof
slope, since outside temperature cannot act on a pitcher under a closed roof.

| Outcome (all pitches) | Outdoor | Closed roof (placebo) | Weather effect |
| --- | --- | --- | --- |
| Velocity, mph | +0.183 (t 20.4) | +0.026 (t 1.9) | +0.157 (t 11.3) |
| Spin, rpm | +11.0 (t 16.0) | +0.9 (t 0.9) | +10.1 (t 9.5) |
| Spin per mph | +0.074 (t 10.1) | +0.004 (t 0.4) | +0.069 (t 6.1) |
| Zone rate | +0.001 | +0.000 | +0.001 (t 0.7) |
| Location spread, inches | +0.025 | +0.036 | -0.010 (t -0.6) |

- Warm air adds velocity and spin; the placebo is flat, so this is weather and not the calendar.
- No effect of temperature on command by either measure.
- Rain or drizzle at game time: velocity -0.07 mph (t -4.5), spin -3 rpm (t -2.8), location
  spread +0.07 inches (t 3.6).
- Dew point: no consistent effect on spin across pitch types (fastballs and changeups slightly
  lower in humid air, splitters higher).
- By pitch type the temperature effect has the same sign everywhere (see the JSON).

Size: between a 8 C April night and a 28 C July afternoon, about 0.3 mph and 20 rpm.

## Pitcher differences (scripts/10_grip_pitcher_slopes.py)

Each pitcher-season's main fastball, outdoor games, slope on temperature with a day-of-season
trend. The test is whether a pitcher's slope repeats.

| Comparison | Velocity slope | Spin slope | Chance band (95%) |
| --- | --- | --- | --- |
| Home games, one season vs the next (474 pairs) | 0.07 | 0.18 | about +/-0.09 |
| Road games, one season vs the next (448 pairs) | 0.05 | 0.16 | about +/-0.10 |
| Home vs road games, same season (781 pairs) | 0.04 | 0.16 | about +/-0.07 |

- Spin: individual temperature slopes repeat beyond chance in all three strict comparisons.
  Pooled over seasons, the spread between pitchers is about 17 rpm per 10 C around a mean of
  about +6 (scripts/exploratory/grip_pitcher_table.py).
- Velocity: no repeatable individual differences.
- A naive version using all games gives much higher correlations (0.34 to 0.37 for spin). Most
  of that is a home-versus-road artifact, which is why the strict comparisons split by home and
  road.
- `pitcher_temperature_slopes.csv` lists pooled and shrunk slopes for 750 pitchers. Individual
  rows are noisy and should not be read as findings about a named pitcher.

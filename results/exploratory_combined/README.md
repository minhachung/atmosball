# Combined weather model (exploratory)

Exploratory only. Fitted on 2020 to 2023, frozen, then checked on 2024 to 2026. All of these
seasons were used earlier in the density work, so the check is a replication and not a clean
test. Script: `scripts/12_combined_weather.py`. Full numbers: `combined_weather.json`.

Unit: pitcher-game-pitch type, outdoor games, fixed effects for pitcher-season-pitch type and
park-season. Weather inputs together: air density, temperature, dew point, rain, wind blowing in
from centre field, and the sideways wind push in the direction of the pitch's break (signed for
the reversed flow found in the wind check). "Typical swing" is the slope times the usual
day-to-day spread of that input at one park.

## Whiffs per swing, fastballs, sinkers and changeups (39,176 cells)

| Input | Slope (2020-23) | Typical swing, whiff points | Refit on 2024-26 |
| --- | --- | --- | --- |
| Air density (per 1 log unit) | +0.224 (t 1.6) | +0.44 | +0.337 (t 2.4) |
| Temperature (per 10 C) | +0.006 (t 1.1) | +0.29 | +0.007 (t 1.4) |
| Dew point (per 10 C) | -0.005 (t -2.6) | -0.25 | -0.003 (t -1.7) |
| Rain | -0.002 (t -0.7) | -0.05 | -0.004 (t -1.4) |
| Wind in from centre (per mph) | +0.0005 (t 2.2) | +0.15 | +0.0004 (t 1.4) |
| Wind push with the break (per mph) | +0.0001 (t 1.2) | +0.08 | +0.0004 (t 2.9) |

Density and temperature move together at a given park, so the model cannot cleanly divide the
effect between them. With density alone the slope is +0.183 (t 5.4), about 1.8 whiff points per
10% of density, the same as the earlier study.

Frozen check on 2024-26 (share of the frozen effect that shows up; 1 = full size):

| Frozen index | Share | Standard error |
| --- | --- | --- |
| All weather inputs | 1.19 | 0.15 |
| Density only | 1.26 | 0.19 |
| Everything except density | 0.43 | 0.23 |

Reading: weather as a whole predicts whiffs out of sample at full size, and nearly all of that
is air density. The other inputs add little for whiffs. The total is small: a typical day moves
a pitcher's fastball and changeup whiff rate by under half a point, an extreme day by about one.

Breaking balls: no reliable weather effect on whiffs (share 0.64, standard error 0.26, driven
by slopes that are individually not different from zero).

## Pitch flight and release (both pitch groups, slopes replicate on 2024-26)

- Movement rises with density (frozen share 0.8 to 1.2).
- Wind push with the break: +0.05 inches of horizontal movement per mph (t 38; refit +0.06,
  t 36). The reversed field-level wind found in 2022-23 holds in every period.
- Velocity: +0.22 mph per 10 C (t 6.4; refit +0.23, t 6.8). Rain -0.10 mph (refit -0.05).
- Spin: +19 rpm per 10 C (t 6.8; refit +12, t 4.8). The dew point slope does not replicate.

## Sun and shadows (single check, 2020-26)

Whiffs per swing by estimated sun height at the time of the half-inning, with night as the
reference, same fixed effects, density controlled:

| Sun | Whiff points vs night |
| --- | --- |
| Dusk (sun just below to 5 degrees up) | 0.0 (t 0.0) |
| Low sun (5 to 30 degrees) | +0.78 (t 5.2) |
| Mid sun (30 to 50 degrees) | +0.52 (t 3.0) |
| High sun (above 50 degrees) | +0.48 (t 3.4) |

Daytime adds about half a whiff point over night, and low sun, when shadows cross the infield,
adds about 0.3 more than high sun. That matches the size Baseball Prospectus reported. Pitch
times are estimated from the inning, and day games differ from night games in other ways
(travel, rested lineups), so this is a rough reading. As planned, no further shadow work.

## What a team could use

- Adjust velocity, spin, movement and whiff readings for the day's weather before judging
  whether a pitcher's stuff has changed. The adjustments are small but known.
- Expect slightly better fastball and changeup results in dense air (cool, low, dry days) and
  slightly worse in thin air.
- No basis in this data for scheduling starters around wind, heat or rain.

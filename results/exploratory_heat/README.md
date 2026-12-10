# Heat fatigue within a start (exploratory, 2021 to 2026)

Exploratory only. 29,142 starts, of which 22,772 have at least five main-fastball pitches in
both windows; 2,326 outdoor starts began at 30 C or hotter. Fade is the main fastball's average
in pitches 51-75 minus pitches 1-25. Fixed effects for pitcher-season and park-season, standard
errors clustered by game. Slopes are per 10 C. Script: `scripts/11_heat_fatigue.py`.

| Outcome | Average | Outdoor slope | Closed-roof slope (placebo) | Weather effect |
| --- | --- | --- | --- | --- |
| Velocity fade, mph | -0.35 | +0.097 (t 7.8) | +0.089 (t 4.7) | +0.008 (t 0.4) |
| Spin fade, rpm | -4.4 | +2.8 (t 2.9) | +1.3 (t 0.9) | +1.5 (t 1.0) |
| Early velocity, mph | 93.6 | +0.177 (t 12.8) | +0.042 (t 1.9) | +0.136 (t 5.7) |
| Pitches thrown | 86.2 | +0.28 (t 1.3) | +1.19 (t 3.7) | -0.92 (t -2.7) |
| Reached 75 pitches | 83.8% | -0.5 pts (t -0.9) | +1.0 pts (t 1.1) | -1.5 pts (t -1.6) |

- Starters lose about 0.35 mph between the first 25 pitches and pitches 51-75. That fade does
  not grow with heat. Fade is smaller later in the season, and the closed-roof games show the
  same pattern, so it is the calendar and not the weather.
- Starts at 30 C or hotter show slightly less fade than starts at 15-25 C (+0.095 mph, t 4.7,
  not placebo-adjusted), the opposite of a fatigue effect.
- Starters are pulled slightly earlier in heat: about one pitch fewer per 10 C, and 1.5 points
  less likely to reach 75 pitches on humid days (t -3.0 per 10 C of dew point). This selection
  is too small to hide a meaningful fade.
- By the stop rule set in advance (league effect under 0.1 mph), the study stops here and no
  per-pitcher analysis was run.

Limits: the comparison ends at pitch 75, so fading that appears only later in long outings is
not tested, and temperature is taken at first pitch.

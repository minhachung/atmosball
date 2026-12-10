# Wind measurement check (exploratory, 2022 and 2023)

Exploratory only. These seasons were already used in the density study, and nothing here is a
confirmed result. Outdoor games, 71,577 pitcher-game-pitch-type cells, fixed effects for
pitcher-season-pitch type and park-season, standard errors clustered by game.

Wind source: Open-Meteo hourly wind at 10 m at first pitch, split into a component out to centre
field and a component toward the catcher's right, using each park's field bearing from the MLB
Stats API. The recorded first-pitch wind from the Stats API gives the same signs with weaker
slopes (correlation with the model wind 0.64).

| Check | Estimate | Simple physics for wind at field level |
| --- | --- | --- |
| Fly-ball distance per mph of wind out to centre | +0.27 ft (t 8.9) | positive, confirms the direction convention |
| Pitch drag (log) per mph of wind out to centre | -0.0010 (t -11.7) | +0.022 |
| Horizontal movement per mph of crosswind to the catcher's right | -0.053 in RHP (t -28), -0.049 in LHP (t -17) | +0.31 in |
| Four-seam vertical break per mph of wind out to centre | -0.011 in (t -6.8) | about +0.15 in |

Reading: pitches respond to the wind, with very high statistical confidence, but in the
opposite direction to the wind above the park and at 5% to 17% of the size. The drag effect
comes almost entirely from wind blowing in from centre field (-0.0021 per mph, t -11.3; wind
blowing out -0.0002, t -1.3). A likely explanation is recirculating air inside the stadium
bowl; open parks (Wrigley, Angel Stadium, Kauffman) show the ordinary sign. This explanation is
an interpretation, not something tested here.

Size at the pitch: a 10 mph crosswind moves pitches about 0.5 inches sideways and a 10 mph wind
from centre field adds about 2% to drag.

Game-level shifts shared by both teams' pitchers (after removing pitcher and park averages):
horizontal movement SD 0.49 in (home/away correlation 0.51), drag SD 2.7% (0.71), vertical
break SD 0.32 in (0.34). The model crosswind explains 22% of the shared horizontal shift.

First look at whiffs per swing: no detectable wind effect. Sideways push in the direction of
the pitch's break: +0.014 whiff points per mph (t 1.2). Wind out to centre, fastballs, sinkers
and changeups: -0.031 points per mph (t -2.0, one of several looks, not corrected). For scale,
air density in the same model: about 1.8 points per 10%.

Scripts: `scripts/08_wind_check.py`, `scripts/exploratory/`.

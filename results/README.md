# Results

Four sets of outputs, newest first.

| Folder | What it is |
|---|---|
| `test_2026/` | The one-time test on the locked 2026 season, run to `TEST_PLAN_2026.md` |
| `validation/` | Checks on 2024–2025, seasons the frozen model never saw |
| `frozen_dev/` | The frozen model, fit on 2020–2023 with controls and a pitcher-by-park effect |
| top level | The first fit on 2020–2023 and the 2023 pilot, kept for the record (described at the end) |
| `audit_*/` | Reruns and extra checks from the December 2026 audit, made after the 2026 test (exploratory) |

## Audit, December 2026

After the 2026 test, every stored result was rerun from a fresh download. The frozen fit,
the 2024–2025 validation and the 2026 test all reproduced the stored numbers. The audit
found no error that changes a conclusion, and the problems it did find are fixed or stated
below. Everything in this section was done after all seasons had been seen, so it is
exploratory. The frozen files and the 2026 test files are unchanged.

**Convergence of the single-season refit (fixed).** The refit on 2026 alone in
`test_2026/whiff.json` did not converge for two scale parameters (`sigma_pp` and
`sigma_pps`: r-hat 1.60 and 1.66, effective sample size 7). With one season a pitcher-pitch
and a pitcher-pitch-season are the same thing, so the model had the same effect twice. The
model now leaves the season-level baseline out when there is one season. Refit
(`audit_refit_2026/whiff.json`): no divergences, largest r-hat 1.01. The slopes in the table
above did not move by more than 0.01 (four-seam within park 0.264, between parks 0.134), and
the slope correlation with the frozen fit is 0.007 instead of 0.003. Fits now store
divergences and the worst r-hat and effective sample size over all parameters.

**Movement fit (rerun).** The frozen movement fit had r-hat up to 1.055. With 1,000 draws
(`audit_movement/`) the largest is 1.01 with no divergences, and no elasticity changes by
more than 0.03.

**Within-park and between-park parts tested separately** (`audit_checks/robustness.json`,
`scripts/13_robustness.py`; four-seam, sinker and changeup; share of the frozen effect, SE
clustered by park):

| Period | Within park (day to day) | Between parks |
|---|---|---|
| 2020–2023 (in sample) | 0.95 (0.30) | 0.73 (0.20) |
| 2024–2025 | 1.20 (0.25) | 0.07 (0.46) |
| 2026 | 1.66 (0.29) | 1.36 (0.23) |

The day-to-day part held in both later periods. The between-park part did not appear in
2024–2025. It rests on about 25 outdoor parks and leans on Coors Field: without Coors the
2024–2025 between-park slope is 0.091 (SE 0.036) per 10% of density, with it 0.009 (0.022).
In sample the share is 0.82, not 1, so this instrument reads a little low throughout.
The script keeps a few more cells than `07_validate.py`, so its pooled shares are 0.54 and
1.49 where the validation script gives 0.57 and 1.47.

**Standard errors.** The validation script clusters by game. That is right for the
day-to-day part but too optimistic for the between-park part, which varies only across
parks. Clustered by park, the pooled 2024–2025 share is 0.54 with SE 0.42 instead of 0.19.
The 2026 primary test does not depend on this: 1.49 with SE 0.20 by park, 0.26 by pitcher,
0.25 by game.

**Month adjustment.** Adding a dummy for every month of every season leaves the day-to-day
slope per 10% of density at 0.087 (SE 0.031) for 2020–2023, 0.154 (0.041) for 2024–2025
and 0.247 (0.049) for 2026.

**Closed-roof placebo (new).** In games under a closed roof or a dome, the slope of whiffs
on the outside air's density is 0.011 (SE 0.044) over 2020–2026, against 0.133 (0.018) in
outdoor games; by period −0.010 (0.068), −0.002 (0.068) and 0.074 (0.102). The roofed
sample is about a fifth the size of the outdoor one, so single periods are imprecise.

**Density and temperature.** Within a park, log density and temperature correlate at −0.95
to −0.97 in every season, and the within-park standard deviation of density is about 2%.
The day-to-day result cannot separate air density from temperature, and a typical
game-to-game change is worth 0.3 to 0.4 whiffs per 100 swings.

**Extra game-to-game variation.** Whiff counts vary about 20% more than a binomial allows
(dispersion 1.18 to 1.29). Refitting 2020–2023 with a pitcher-game effect
(`audit_dev_game_effect/whiff.json`, `--game-effect`; its scale is 0.18 on the logit scale)
leaves the league slopes and their intervals essentially unchanged: four-seam within park
0.108 (0.047, 0.167), sinker 0.132 (0.026, 0.236), changeup 0.105 (0.016, 0.195). The spread
of individual slopes falls from 0.235 to 0.207, and one pitcher-pitch has an interval
excluding zero instead of three.

**Shuffle test (strengthened).** The original shuffle moved within-park density only among
a pitcher's games in the same park, month and season. More than half of pitcher-games
(54%) have no such partner, only 28% changed value, and the shuffled densities correlated
at 0.84 with the real ones, so that reference range mostly contained the real data. The new
shuffle (`--shuffle anomaly`, `audit_shuffle_anomaly/`) keeps each game's park and its
park-month level and permutes only the day-to-day departure across the pitcher's whole
season; 94% of cells change. In 20 refits the spread of slopes ranged from 0.117 to 0.211
(mean 0.166), all below the 0.235 in the real data, and 0.5 pitcher-pitches on average had
intervals excluding zero against 3. So within 2020–2023 pitchers' day-to-day slopes differ
by more than chance in this model. With the pitcher-game effect the real spread is 0.207,
inside that range, and the slopes do not carry over to later seasons (0.20, then 0.003), so
the conclusion that there is no usable pitcher-level result stands. The pitcher-by-park
leak noted for the first fit is closed in the frozen model: individual slopes apply to
within-park density only, and both shuffles leave every game in its own park.

**Slope persistence.** The script that produced `slope_persistence.json` was missing from
the repository. `scripts/05_slope_persistence.py` reproduces both stored correlations
(0.003 for 2026 and 0.20 for 2024–2025).

**Smaller points, not changed.** The opponent's whiff tendency is a full-season figure that
includes the game itself. Bunt attempts count as swings. The month of a game is taken in
UTC. The first-pitch weather comes from a gridded reanalysis, which agrees with the
temperature recorded at the ballpark (correlation 0.92 to 0.96, model about 1 °F cooler).

## Test on 2026 (`test_2026/`)

The plan was committed before any 2026 data was downloaded. 716,792 pitches, 2,429 games.

**Primary test: confirmed.** The frozen 2020–2023 slopes were used, unchanged, to predict
2026 whiffs for four-seamers, sinkers and changeups together. Lambda, the share of the
frozen effect that appears, is 1.47 (SE 0.25; 90% interval 1.06 to 1.87). The decision rule
was that the lower end be above 0.

Secondary results (`frozen_effect_check.json`):

| Group | Lambda (SE) | Gain in log score at full size (90% interval) |
|---|---|---|
| Four-seam, sinker, changeup | 1.47 (0.25) | 21.7 (12.6, 30.4) |
| Four-seam | 1.53 (0.32) | 13.4 (6.9, 20.4) |
| Sinker | 0.93 (0.55) | 1.6 (-1.7, 5.1) |
| Changeup | 1.67 (0.50) | 6.7 (2.1, 11.0) |
| Breaking balls | 0.97 (0.35) | 4.4 (-0.9, 10.4) |
| All pitch types | 1.20 (0.19) | 25.1 (14.3, 36.3) |

Same model refit on 2026 alone (`whiff.json`; 13,537 cells, 728 pitcher-pitches, 185
pitchers), slopes per 10% density with 90% intervals:

| Pitch | Within park, 2026 | Frozen | Between parks, 2026 | Frozen |
|---|---|---|---|---|
| Four-seam | 0.267 (0.141, 0.388) | 0.110 | 0.134 (0.049, 0.218) | 0.093 |
| Sinker | 0.032 (-0.156, 0.209) | 0.138 | 0.175 (0.042, 0.308) | 0.080 |
| Changeup | 0.187 (0.035, 0.338) | 0.104 | 0.080 (-0.015, 0.178) | 0.081 |
| Curveball | -0.013 (-0.218, 0.187) | -0.139 | 0.030 (-0.100, 0.172) | -0.016 |
| Slider | -0.123 (-0.290, 0.042) | -0.034 | 0.124 (0.020, 0.226) | 0.013 |
| Sweeper | -0.031 (-0.230, 0.177) | 0.015 | -0.187 (-0.307, -0.064) | -0.162 |

The refit above did not converge for two scale parameters; see the audit section. The
slopes shown are unaffected.

Individual slopes (`slope_persistence.json`): across 321 pitcher-pitches present in both
periods, frozen and 2026 slopes correlate at 0.003; shuffling the pairing gives -0.09 to
0.09. The weak persistence seen in 2024–2025 (0.20) did not repeat.

Across the three periods the share of the frozen fastball-and-changeup effect that appears
out of sample is 0.57 (2024–2025) and 1.47 (2026). The breaking-ball lambda near 1 in 2026
rests on frozen slopes that are themselves close to zero and inconsistent, so it is not
read as support for a breaking-ball effect.

Slopes are on the logit scale per 10% of air density, with 90% intervals.

## Frozen model, 2020–2023 (`frozen_dev/`)

39,786 outdoor cells, 1,176 pitcher-pitches, 325 starting pitchers. Compared with the first
fit, pitcher-specific slopes apply to within-park density only, a pitcher-pitch-by-park
effect absorbs park differences, and there are controls for home or away, same-handed
matchups and the opponent's whiff tendency.

| Pitch | Within park | Between parks |
|---|---|---|
| Four-seam | 0.110 (0.043, 0.175) | 0.093 (0.040, 0.144) |
| Sinker | 0.138 (0.028, 0.244) | 0.080 (0.004, 0.155) |
| Changeup | 0.104 (0.013, 0.190) | 0.081 (0.019, 0.143) |
| Curveball | -0.139 (-0.263, -0.022) | -0.016 (-0.101, 0.070) |
| Slider | -0.034 (-0.113, 0.047) | 0.013 (-0.042, 0.068) |
| Sweeper | 0.015 (-0.156, 0.182) | -0.162 (-0.266, -0.054) |

Controls: home 0.037, same-handed share 0.133, opponent whiff tendency 0.089 per SD.
Pitch-shape traits (total break, velocity, spin) are all within 0.04 of zero.

Individual pitchers: the spread of slopes is 0.235. In 20 refits with within-park density
shuffled inside each pitcher's park-months it ranged from 0.145 to 0.217 (mean 0.182).
Three pitcher-pitches have intervals excluding zero against 0.6 on average under the
shuffle. The shuffle keeps the seasonal pattern, so most of the 0.235 reflects pitchers
changing over a season, and what exceeds the shuffle is the day-to-day part.

Simulation (`sim_recovery.json`): with a true spread of 0, 0.05, 0.1 and 0.2 the model
estimated 0.038, 0.090, 0.095 and 0.215.

## Validation, 2024–2025 (`validation/`)

**Same model refit on the new seasons alone** (`whiff.json`; 26,383 cells, 963
pitcher-pitches, 246 pitchers):

| Pitch | Within park, 2024–25 | Frozen | Between parks, 2024–25 | Frozen |
|---|---|---|---|---|
| Four-seam | 0.127 (0.038, 0.212) | 0.110 | 0.055 (-0.005, 0.114) | 0.093 |
| Sinker | 0.087 (-0.061, 0.231) | 0.138 | 0.154 (0.061, 0.253) | 0.080 |
| Changeup | 0.161 (0.044, 0.278) | 0.104 | 0.137 (0.064, 0.211) | 0.081 |
| Curveball | 0.165 (0.005, 0.327) | -0.139 | -0.182 (-0.270, -0.098) | -0.016 |
| Slider | -0.126 (-0.242, -0.007) | -0.034 | -0.018 (-0.085, 0.049) | 0.013 |
| Sweeper | -0.005 (-0.168, 0.150) | 0.015 | 0.004 (-0.094, 0.107) | -0.162 |

Four-seam, sinker and changeup keep the same sign in all six estimates. Breaking-ball
estimates change sign between periods.

**Frozen slopes used to predict the new seasons** (`frozen_effect_check.json`). Lambda is
the share of the frozen effect that shows up: 1 is full size, 0 is none.

| Group | Lambda (SE) | Gain in log score at full size (90% interval) |
|---|---|---|
| Four-seam, sinker, changeup | 0.57 (0.19) | 2.9 (-10.3, 16.1) |
| Four-seam | 0.28 (0.25) | -5.4 (-14.9, 4.5) |
| Sinker | 0.86 (0.44) | 2.3 (-1.8, 6.9) |
| Changeup | 1.20 (0.40) | 5.9 (0.4, 11.3) |
| Breaking balls | 0.52 (0.26) | 0.3 (-6.9, 6.8) |
| All pitch types | 0.44 (0.15) | -3.9 (-19.1, 10.9) |

This check uses a simpler baseline (each pitcher-pitch's rate in his other games) with no
month, park or opponent adjustment, so it is a rougher instrument than the refit.

**Do individual slopes persist?** Across the 537 pitcher-pitches present in both periods,
frozen and 2024–25 slopes correlate at 0.20; shuffling the pairing gives -0.07 to 0.07.
The three flagged pitcher-pitches keep their sign in 2024–25 but shrink, and none has an
interval excluding zero there.

## Reading

- The effect of air density on fastball and changeup whiffs is in the same direction in
  every period, including the locked test season. Its size out of sample has ranged from
  about half to about one and a half times the frozen estimate.
- Breaking-ball effects are not established.
- Individual differences did not persist into 2026. No pitcher-level result is supported.

## Known limitations

- Traits are computed over the same seasons, not from prior seasons.
- The indoor placebo was not part of the plan; it was run afterwards in the audit.
- Only vertical break is modelled for movement.
- The validation check was run once, right after the frozen file was written
  (sha256 of `frozen_dev/whiff.json` begins `3e4cc77a`).

## First fit and pilot (top-level files)

Data: 2.4 million pitches, 398 starting pitchers, 49,433 pitcher-game-pitch-type cells.
The models use outdoor games: 39,786 cells, 1,176 pitcher-pitches, 325 pitchers.

### Files

| File | Produced by | Contents |
|---|---|---|
| `pilot_2023.json` | `scripts/pilot_physics_check.py` | Single-season fixed-effects check of movement, whiffs, velocity and spin |
| `sim_recovery.json` | `scripts/04_fit_hierarchical.py --stages sim` | Whiff model fit to simulated data with a known spread of slopes |
| `movement_ivb.json` | `--stages movement` | Hierarchical model of log vertical break. Divide slopes by 0.0953 for elasticity |
| `whiff.json` | `--stages whiff` | Hierarchical model of whiffs per swing. Slopes are on the logit scale per 10% air density |
| `whiff_pitcher_pitch_slopes.csv` | `--stages whiff` | Each pitcher-pitch's deviation from the league slope, with 90% intervals |
| `whiff_permutation.json` | `--stages perm` | Slope spread in 20 refits with within-park density shuffled |

### Summary

**Movement follows air density.** Elasticity of vertical break with respect to density,
within park and between parks: four-seam 1.16 and 0.95, sinker 1.17 and 0.81, curveball
1.00 and 1.13, changeup 1.42 and 0.95, cutter 1.76 and 1.48. Splitters and sweepers have
too little vertical break for this measure.

**Fastballs get more whiffs in denser air.** Slope on the logit scale per 10% density,
with 90% intervals:

| Pitch | Within park | Between parks |
|---|---|---|
| Four-seam | 0.118 (0.061, 0.174) | 0.089 (0.019, 0.154) |
| Sinker | 0.126 (0.024, 0.227) | 0.087 (0.001, 0.177) |
| Changeup | 0.083 (0.004, 0.161) | 0.071 (-0.005, 0.148) |
| Curveball | -0.140 (-0.247, -0.030) | -0.019 (-0.116, 0.076) |
| Slider | -0.039 (-0.117, 0.032) | -0.012 (-0.085, 0.057) |
| Sweeper | 0.033 (-0.126, 0.190) | -0.195 (-0.314, -0.079) |

For a four-seamer at an 18% whiff rate, 0.118 is about 1.8 points of whiff rate per 10%
of density. The two sources of variation agree for fastballs and changeups and disagree
for breaking balls, so the breaking-ball estimates are not interpreted.

**Pitch shape does not predict sensitivity.** Coefficients on total break, velocity and
spin are all within 0.03 of zero.

**Individual differences are marginal.** The spread of pitcher-pitch slopes is 0.138
against 0.116 to 0.133 in 20 shuffled refits (mean 0.123). Six pitcher-pitches have
intervals excluding zero against 5.2 on average under the shuffle.

**What the design can detect.** With a true spread of 0, 0.05, 0.1 and 0.2 the model
estimated 0.024, 0.031, 0.137 and 0.208. A spread of 0.05 cannot be told from zero.

### Limitations of the first fit

- Each pitcher-pitch has one slope deviation applied to both within-park and between-park
  density, so pitcher-by-park differences unrelated to density raise the shuffled baseline.
- No controls yet for opponent, home or away, or batter handedness.
- Traits are computed over the same seasons, not from prior seasons.
- The indoor placebo has not been run. A closed roof controls temperature but not pressure,
  so it needs the temperature part of density only.
- Only vertical break is modelled for movement.

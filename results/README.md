# Results

Three sets of outputs, newest first. The locked 2026 test season has not been used.

| Folder | What it is |
|---|---|
| `validation/` | Checks on 2024–2025, seasons the frozen model never saw |
| `frozen_dev/` | The frozen model, fit on 2020–2023 with controls and a pitcher-by-park effect |
| top level | The first fit on 2020–2023 and the 2023 pilot, kept for the record (described at the end) |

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
  data the model never saw. Its size is less certain: somewhere between half and all of
  the frozen estimate.
- Breaking-ball effects are not established.
- Individual differences exist weakly and persist weakly, but no single pitcher's slope
  is known well enough to act on, and the seasonal part may not be weather at all.

## Known limitations

- Traits are computed over the same seasons, not from prior seasons.
- The indoor placebo has not been run.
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

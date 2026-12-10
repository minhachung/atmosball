# Results

Outputs from the development seasons (2020–2023). The 2024–2025 validation seasons and
the locked 2026 test season have not been used.

Data: 2.4 million pitches, 398 starting pitchers, 49,433 pitcher-game-pitch-type cells.
The models use outdoor games: 39,786 cells, 1,176 pitcher-pitches, 325 pitchers.

## Files

| File | Produced by | Contents |
|---|---|---|
| `pilot_2023.json` | `scripts/pilot_physics_check.py` | Single-season fixed-effects check of movement, whiffs, velocity and spin |
| `sim_recovery.json` | `scripts/04_fit_hierarchical.py --stages sim` | Whiff model fit to simulated data with a known spread of slopes |
| `movement_ivb.json` | `--stages movement` | Hierarchical model of log vertical break. Divide slopes by 0.0953 for elasticity |
| `whiff.json` | `--stages whiff` | Hierarchical model of whiffs per swing. Slopes are on the logit scale per 10% air density |
| `whiff_pitcher_pitch_slopes.csv` | `--stages whiff` | Each pitcher-pitch's deviation from the league slope, with 90% intervals |
| `whiff_permutation.json` | `--stages perm` | Slope spread in 20 refits with within-park density shuffled |

## Summary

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

## Known limitations

- Each pitcher-pitch has one slope deviation applied to both within-park and between-park
  density, so pitcher-by-park differences unrelated to density raise the shuffled baseline.
- No controls yet for opponent, home or away, or batter handedness.
- Traits are computed over the same seasons, not from prior seasons.
- The indoor placebo has not been run. A closed roof controls temperature but not pressure,
  so it needs the temperature part of density only.
- Only vertical break is modelled for movement.

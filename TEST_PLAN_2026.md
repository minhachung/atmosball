# 2026 test plan

Written before any 2026 pitch or weather data was downloaded. The 2026 season is used once,
as described here. Nothing in the model or the scripts is changed after seeing 2026 results.

## What is being tested

The frozen 2020–2023 estimates in `results/frozen_dev/whiff.json`
(sha256 begins `3e4cc77a`), unchanged. They were not refit after the 2024–2025 validation.

## Primary test

Claim: in denser air, four-seam fastballs, sinkers and changeups get more whiffs per swing.

Method: `scripts/07_validate.py` as it stands in this commit, with `--seasons 2026`. For
the pooled group of four-seamers, sinkers and changeups it estimates lambda, the share of
the frozen effect that appears in 2026 (1 = full size, 0 = none).

Decision rule, fixed now:

| Outcome | Conclusion |
|---|---|
| Lambda minus 1.645 standard errors is above 0 | The effect is confirmed in direction on the test season |
| Otherwise | Not confirmed on the test season |

The size is reported as lambda with its 90% interval. For reference, the same check on
2024–2025 gave 0.57 (SE 0.19).

## Secondary results (reported, not used for the conclusion)

1. Lambda for four-seamers, sinkers, changeups, breaking balls and all pitch types separately.
2. The same hierarchical model refit on 2026 alone
   (`scripts/04_fit_hierarchical.py --stages whiff --seasons 2026`), to compare the
   within-park and between-park slopes by pitch type with the frozen ones.
3. The correlation between frozen pitcher-pitch slopes and 2026 pitcher-pitch slopes.
4. Gain in log score from adding the frozen effect at full size, with its bootstrap interval.

## Not part of this test

- The model ladder (M0 to M3) scored by out-of-sample predictive density has not been built.
- No indoor placebo, and no pitcher-level claims.

## Data

Regular-season games of 2026 from Baseball Savant, the MLB Stats API and Open-Meteo, through
the same pipeline as earlier seasons. Scripts refuse 2026 unless `--unlock-test` is passed.

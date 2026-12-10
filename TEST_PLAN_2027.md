# 2027 test plan (draft)

Status: draft for review. It becomes binding when committed to `main` before Opening Day 2027.
Everything found so far on wind, temperature, rain, heat and shadows is exploratory, because
the 2020 to 2026 seasons were already used. The 2027 regular season is the only clean test.

## Rules

- No 2027 pitch, game or weather data is downloaded before the regular season ends.
- Models, code and frozen numbers are those in the repository at the commit that makes this
  plan binding. No refitting on 2027 before the frozen tests are run.
- Each test is run once. All results are reported, including failures.
- Outdoor games only unless stated. Same cell definitions, filters and fixed effects as the
  scripts named below.

## Primary tests

1. **Weather and whiffs.** The frozen all-weather index for fastballs, sinkers and changeups
   (slopes from `results/exploratory_combined/combined_weather.json`, fitted on 2020-23)
   predicts 2027 whiffs per swing. Pass: the 90% interval of the share lies above zero.
   Script: `scripts/12_combined_weather.py`.
2. **Temperature and velocity.** The outdoor minus closed-roof slope of velocity on temperature
   is positive in 2027. Pass: 90% interval above zero. Script: `scripts/09_grip_check.py`.
3. **Reversed wind at field level.** Horizontal movement rises with the wind push defined in
   `scripts/12_combined_weather.py` (against the crosswind above the park). Pass: 90% interval
   above zero.
4. **Pitcher-specific spin response.** Per-pitcher spin-on-temperature slopes pooled over
   2022-26 (`results/exploratory_grip/pitcher_temperature_slopes.csv`, raw pooled slope)
   correlate positively with the same pitchers' 2027 slopes, estimated separately in home and
   road games with a curved day trend. Pass: weighted correlation above the 95th percentile of
   2,000 shuffles. This is the only test of an individual weather response.

## Secondary, reported without a pass rule

- Share for density alone, and for all inputs except density.
- Heat fatigue: effect of temperature on the fade from pitches 1-25 to 51-75
  (`scripts/11_heat_fatigue.py`). The exploratory finding is no effect; a 2027 effect below
  0.1 mph per 10 C in size counts as agreeing.
- Sun height and whiffs, low sun against high sun.
- Breaking-ball whiffs against the weather index.

## What each outcome would mean

- Tests 1 to 3 pass: weather adjustments for whiffs, velocity and movement are established and
  can be offered as an evaluation tool.
- Test 4 passes: some pitchers reliably lose more spin in the cold, and the next step is to
  ask whether that carries into results.
- Test 4 fails: no individual weather response has survived a clean test, and the project's
  answer on pitcher-specific weather effects is no.

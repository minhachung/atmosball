# AtmosBall

**Who Does the Weather Affect? Machine Learning for Player-Specific Weather Sensitivity in MLB**

<img width="636" height="481" alt="image" src="https://github.com/user-attachments/assets/dcec2ad4-57c6-4f2b-8a22-56a747970518" />

hi there

## Overview & Motivation

AtmosBall is an independent machine learning research project investigating how weather conditions influence individual Major League Baseball (MLB) player performance, and, most importantly, **which players are affected more than others**.

My initial motivation was very simple: I wanted to know why Tarik Skubal did not perform as well in Los Angeles as he did in Detroit. I found it unusual that he wouldn't perform better, if not equally well, in Los Angeles, since I personally perform much better (both in life and athletics) in a warmer climate.

Was it simply that he preferred Detroit over Los Angeles? Will a change in climate affect his performance going forward? Or are there other factors that overshadow weather as a variable influencing a player's performance?

It is well established that weather changes baseball on average: warm air helps fly balls carry, and more home runs are hit on hot days. The same thin air also takes break off a pitch, because the force that makes a spinning ball move is proportional to air density. Much less is known about **which pitchers that costs the most**, whether those differences are real or just noise, and whether they are large enough to act on. AtmosBall treats the air as an input to models of pitch-level performance and uses modern heterogeneous-effect methods to answer that question with honest uncertainty.

### Why pitch shape, and not strikeouts per start

The first version of this design asked whether starting pitchers differ in how their strikeout rate responds to temperature. I moved the primary analysis to the pitch level for three reasons:

1. **Information.** A starter faces about 700 batters a season but throws about 1,500 four-seam fastballs, each of which is a direct measurement of movement. A rough calculation put the noise in one pitcher's strikeout slope above any plausible size of the effect.
2. **A physical benchmark.** Spin-induced movement should scale with air density. That gives the model a prediction to be checked against, not only a shuffled null.
3. **A decision at the end.** A strikeout slope moves a start by about a tenth of a strikeout. A pitch-shape result feeds choices a team already makes: which pitches to lean on in a given park, how to compare pitchers who throw in different air, and which arsenals fit a home park.

The strikeout model is kept as a secondary, downstream outcome.

## Conclusion in Brief

**Outdoor air changes how fastballs and changeups play by a small, predictable amount for every pitcher, and no pitcher is individually weather-sensitive.**

- **The league-wide effect is real.** Fastballs and changeups get fewer whiffs on warm, thin-air days. This held in 2020–2023, in 2024–2025 and in the locked 2026 test, and it disappears under a closed roof.
- **It is small.** A typical day is worth 0.3 to 0.4 whiffs per 100 swings; an extreme day about 1 to 1.5.
- **It is not personal.** Each pitcher's weather slope from 2020–2023 had no relation to his slope in 2026 (correlation 0.003). That includes Tarik Skubal, so weather does not explain Detroit versus Los Angeles.

**What to do with it.** Correct fastball and changeup whiff rates for the day's air when judging a pitcher on a few outings; one correction works for everyone. Do not schedule starts, choose pitchers or explain a bad outing by the weather: that idea was tested on seasons the model had never seen, and the answer is no.

**Limits.** The comparison between parks is weaker than the day-to-day one, and the data cannot say whether the cause is air density or temperature itself.

## Results

The study has been run through its one-time test on the 2026 season. Full numbers are in [`results/README.md`](results/README.md); the test plan, written before any 2026 data was downloaded, is in [`TEST_PLAN_2026.md`](TEST_PLAN_2026.md).

> Among MLB starting pitchers, air density changes pitch movement **as physics predicts**; the resulting change in whiff rate is **real for fastballs and changeups**, **does not** differ by pitch shape beyond pitch type, **does not** reliably differ between individual pitchers, and **did** hold in a season the models never saw.

**What was studied.** About 4.5 million regular-season pitches from 2020 to 2026, matched to air density at first pitch. The models use starting pitchers in outdoor games. The model was built on 2020–2023, checked on 2024–2025, frozen, and then tested once on 2026.

**Findings**

1. **Thin air takes break off pitches.** Vertical break changes by about 1% for every 1% change in air density for four-seamers, sinkers, curveballs and changeups, both day to day within a park and between parks.
2. **Fastballs and changeups miss fewer bats in thin air, by a small amount.** In the 2020–2023 fit, a four-seamer loses roughly 1.5 whiffs per 100 swings for every 10% drop in air density. Ten percent is an extreme: about a hot July afternoon against a cold April night. From one game to the next at the same park, density typically moves by about 2%, which is 0.3 to 0.4 whiffs per 100 swings. Coors Field is about 17% thinner than a sea-level park.
3. **The effect held out of sample.** Using the frozen 2020–2023 estimates unchanged, the share of the effect that appeared was 0.57 (SE 0.19) in 2024–2025 and 1.47 (SE 0.25) in the locked 2026 test, which met its pre-set rule. The direction is solid; the size is known only loosely. The day-to-day part of the effect appeared at full size in both later periods. The park-to-park part appeared in 2026 but not in 2024–2025 (share 0.07, SE 0.25), so it is the weaker half.
4. **It is the outdoor air, not the calendar.** In games played under a closed roof, the air outside has no relation to whiffs (0.01, SE 0.04, per 10% of density, against 0.13, SE 0.02, outdoors, over 2020–2026). The outdoor effect also survives a separate adjustment for every month of every season. This check was added after the 2026 test and is exploratory.
5. **Density or temperature cannot be told apart.** Within a park, air density and temperature move together almost perfectly (correlation −0.97). The day-to-day result could equally be described as fewer fastball whiffs on warm days. The physical reading rests on pitch movement following density, not on the whiff data alone.
6. **It is about pitch types, not pitchers.** Break, velocity and spin did not predict sensitivity beyond pitch type. Individual slopes from 2020–2023 correlated at 0.20 with 2024–2025 slopes and at 0.003 with 2026 slopes.
7. **Breaking balls are unresolved.** Their estimates change sign from period to period.

**What a team could do with it.** Adjust fastball and changeup whiff rates for the temperature and air of the day they were thrown in before comparing outings. The adjustment is small: a few tenths of a whiff per 100 swings on a typical day and about one on an extreme day. Adjusting between parks, and leaning less on fastballs at altitude, is supported less firmly, because the park-to-park half of the effect rests on about 25 parks, depends heavily on Coors Field, and did not appear in 2024–2025. The results do not support choosing or scheduling individual pitchers by weather.

**The motivating question.** Tarik Skubal's pitches show no special sensitivity to air density, so it does not explain Detroit versus Los Angeles.

**Limits.** The outcome is whiffs, not runs. Movement was modelled for vertical break only. The gradient-boosting and causal-forest benchmarks, the model ladder scored by predictive density, and the dashboard described below were not built. The 2026 season has now been used, so any new claim needs a later season or the label "exploratory". An audit after the test reran every result from a fresh download and added the checks described in [`results/README.md`](results/README.md#audit-december-2026).

The sections below describe the design as it was specified before the analysis.

## The Conclusion This Project Is Designed to Reach

The study is built so that it ends in one sentence that is worth reading whichever way the data falls:

> Among MLB starting pitchers, air density changes pitch movement **[as physics predicts / by a different amount]**; the resulting change in whiff rate is **[real / not detectable above a stated size]**, **[does / does not]** differ by pitch shape, **[does / does not]** differ between individual pitchers beyond their pitch shapes, **[does / does not]** persist across seasons, and **[does / does not]** improve predictions for a season the models never saw.

Everything below is arranged to make each bracket decidable. That takes four commitments:

1. **One primary analysis, fixed in advance.** One population, one outcome, one weather variable, one hypothesis. Everything else is labelled secondary or exploratory.
2. **Conclusions about kinds of pitches before conclusions about people.** How a pitch type or pitch shape responds to air density is estimated from hundreds of pitchers. One pitcher's deviation from his shape's expected response is estimated far less well. The headline results are about shapes; individual pitchers come last.
3. **A null result that means something.** Before touching real data, I simulate data with known sensitivities to learn the smallest effect this design can detect. If nothing is found, the conclusion is "any effect on pitch value is smaller than X", not "I found nothing".
4. **Outcomes chosen to separate mechanisms.** Weather can reach a pitch through the air (the same spin produces less break) or through the arm (the pitcher throws with different velocity, spin, or command). The outcomes are ordered so the two can be told apart.

## Research Questions

**Primary**

1. Does the effect of air density on whiff rate differ across pitchers' pitches by more than random variation would produce?

**Secondary** (each only interpreted in light of the answer to 1)

2. Does measured pitch movement respond to air density by the amount physics predicts, both day to day within a park and between parks?
3. How much of the difference in 1 is explained by pitch shape and other traits (movement profile, spin, velocity, arm slot), and how much is left to the individual pitcher?
4. Are pitcher-specific sensitivities stable across seasons?
5. Do shape-specific or pitcher-specific density effects improve out-of-sample predictions compared with a single league-wide effect per pitch type?
6. Through which channel does weather act: the air (movement given spin and velocity) or the arm (velocity, spin, and command given temperature)?

**Exploratory**

7. Do the effects carry through to run value per pitch, strikeouts per batter faced, and contact quality? How do wind and precipitation relate to performance, and do any of the answers carry over to relievers or hitters?

## Research Objectives

- Construct an integrated pitcher-game-pitch-type dataset combining Statcast, game metadata, and historical weather.
- Compute air density at first pitch from temperature, pressure, humidity, and elevation.
- Run a simulation-based design analysis to establish what effect sizes are detectable before fitting real data.
- Build strong weather-agnostic baselines for pitch movement and whiff rate.
- Check the movement response against its physical prediction.
- Estimate how the whiff-rate response varies by pitch shape and by pitcher, calibrated against a permutation null.
- Cross-check the trait results with a second heterogeneous-effect method.
- Test stability across seasons and predictive value on a locked 2026 test season.
- Quantify uncertainty in every pitcher-level estimate.
- Develop an interactive dashboard for exploring how a pitcher's arsenal fares in different air.
- Produce a reproducible research manuscript.

## Primary Analysis (pre-specified)

| Choice | Primary specification | Why |
|---|---|---|
| Population | Starting pitchers, outdoor and roof-open games; pitch types a pitcher throws regularly | The motivating question; a starter throws enough of each pitch per game for a stable game-level average |
| Unit | One pitcher's pitches of one type in one game | Keeps the model small while using every pitch; pitch counts enter as weights |
| Outcome | Whiffs per swing | Decided before the ball is in play, so it isolates the pitch from ball flight; it is the most direct public measure of whether a pitch's movement fooled the hitter |
| Weather variable | Log air density at first pitch, computed from temperature, pressure, humidity, and park elevation | It is the quantity the physics acts through, and it combines variables that move together into one number |
| Hypothesis | The spread of density slopes across pitcher-pitches exceeds its permutation-null distribution | Tests whether differences are real before asking whose they are |
| Data | Develop on 2020–2023, validate on 2024–2025, test once on 2026 | Chronological; movement has been tracked by the same camera system since 2020; 2026 stays unopened until the analysis plan is frozen in a tagged commit |

**Two sources of density variation.** Air density differs between parks, mostly through elevation, and from day to day within a park, mostly through temperature. The model gives each its own slope. Day-to-day variation is cleaner, because the park and its tracking system are held fixed. Between-park variation is several times larger. Physics says the two slopes should agree, so a disagreement is a warning about park-specific measurement or confounding.

**Outcome ladder for mechanism (secondary).** The same model is refit on outcomes that sit at successive steps between the weather and the result:

| Step | Outcome | Weather variable | What heterogeneity here would mean |
|---|---|---|---|
| Arm | Velocity, spin rate, release point, location scatter | Temperature anomaly for the park and month | The pitcher himself responds differently: grip, feel, effort, fatigue |
| Air | Induced vertical and horizontal break, controlling for that game's spin and velocity | Air density | Should follow the physical prediction: each 1% of density lost removes about 1% of spin-induced break. Pitchers with more break lose more inches |
| Pitch result (primary) | Whiffs per swing | Air density | The loss of break matters more for some pitch shapes than others |
| Downstream | Run value per pitch, strikeouts per batter faced, expected wOBA on contact | Air density | The effect survives to outcomes a team is paid for |

If the whiff response is fully explained by how many inches of break a pitch loses, the answer to "who is affected?" is "whoever relies most on movement", which is a physics result that can be applied to any pitcher from his arsenal alone. If individual pitchers differ beyond that, it is about the player.

## Modeling Framework

The unit of observation is a **pitcher-game-pitch type**: all the pitches of type $k$ that pitcher $i$ threw in game $g$. Outcomes are modeled with a hierarchical Bayesian model:

```math
\begin{aligned}
y_{igk} &\sim \text{Likelihood}\big(\eta_{igk},\, n_{igk}\big) \\
\eta_{igk} &= \alpha_k + \alpha_{ik,\text{season}[g]} + \gamma_{\text{park}[g],k} + \mathbf{x}_{igk}^\top \boldsymbol{\theta}_k + \tilde{d}^{\,W}_g \left( \beta^{W}_k + b_{ik} \right) + \bar{d}^{\,B}_{\text{park}[g]} \left( \beta^{B}_k + b_{ik} \right) + \tilde{\mathbf{w}}_g^\top \boldsymbol{\lambda}_k \\
b_{ik} &= \mathbf{z}_{ik}^\top \boldsymbol{\Gamma} + u_{ik}, \qquad u_{ik} \sim \mathcal{N}(0, \sigma_b^2)
\end{aligned}
```

- $y_{igk}$: game-level outcome for that pitch type (primary: whiffs out of $n_{igk}$ swings)
- Likelihood: chosen to match the outcome (binomial with a logit link for whiffs, widened to beta-binomial if game-to-game variation requires it; normal with variance $\sigma_k^2 / n_{igk}$ for average movement, velocity, and spin; negative binomial with a batters-faced offset for strikeouts)
- $\eta_{igk}$: linear predictor on the scale of the link function
- $\alpha_{ik,\text{season}}$: pitcher $i$'s baseline for pitch $k$ in that season, partially pooled toward his career level, so a pitch that is improving, declining, or redesigned is not mistaken for a weather effect
- $\gamma_{\text{park},k}$: park effect, partially pooled. It absorbs park differences that are not explained by density, including tracking differences between parks
- $\mathbf{x}_{igk}$: other baseball context (home/away, opposing lineup's whiff tendency, batter handedness mix, day/night, days of rest, pitch count before the pitch)
- $\tilde{d}^{\,W}_g$: log air density at first pitch minus that park's average, the day-to-day part
- $\bar{d}^{\,B}_{\text{park}}$: the park's average log air density minus the league average, the between-park part
- $\tilde{\mathbf{w}}_g$: other weather variables (wind, precipitation), standardized, with league-wide effects only. Temperature is left out here because day-to-day density within a park is mostly temperature, and the two cannot be separated
- $\beta^{W}_k$, $\beta^{B}_k$: league-wide density effects for pitch type $k$ from each source of variation
- $b_{ik}$: how far pitcher $i$'s pitch $k$ departs from the league-wide effect. **This is the central quantity of the project.**
- $\mathbf{z}_{ik}$: traits of the pitch and pitcher (baseline vertical and horizontal break, spin rate, velocity, arm slot, age), computed from prior-season data so they cannot leak the outcome
- $\boldsymbol{\Gamma}$: how those traits predict sensitivity
- $\sigma_b$: variation in sensitivity that traits do not explain

**The physical benchmark.** When the outcome is induced break in inches and spin and velocity are held fixed, physics predicts that the slope on log density equals the pitch's own baseline break. In the model, that means the coefficient in $\boldsymbol{\Gamma}$ on baseline break should be close to 1, with $\beta_k$ and $\sigma_b$ close to 0. That prediction is checked first. If the movement data do not reproduce it, the weather data or the density calculation is wrong, and nothing downstream is interpreted.

The core question "Who is more affected?" becomes three estimable quantities, in this order: whether the spread of the $b_{ik}$ is meaningfully greater than zero, how much of that spread is explained by pitch shape and other traits ($\boldsymbol{\Gamma}$) versus left unexplained ($\sigma_b$), and only then which pitchers' $b_{ik}$ are credibly different from zero.

### Model ladder

Each research question is a comparison between two rungs, scored by out-of-sample log predictive density with intervals from a bootstrap over games.

| Model | Weather terms | Comparison answers |
|---|---|---|
| M0 | None | Baseline |
| M1 | League-wide density effect per pitch type ($b_{ik} = 0$) | M1 vs M0: does air density matter at all for this outcome? |
| M2 | League-wide plus trait-predicted slopes ($b_{ik} = \mathbf{z}_{ik}^\top \boldsymbol{\Gamma}$) | M2 vs M1: do *kinds* of pitches differ? |
| M3 | Full model with individual slopes | M3 vs M2: do *individuals* differ beyond their pitch shapes? |
| GBM | Gradient boosting with weather, pitch, and pitcher features | Does a flexible model find weather structure the linear slopes miss? |

A causal forest (EconML) is fit as an independent check on M2: the traits it identifies as moderators should agree with $\boldsymbol{\Gamma}$.

### Checks that decide whether a result is believed

- **Design analysis first.** Simulate pitcher-game-pitch-type data from the model with the real schedule and known values of $\boldsymbol{\Gamma}$ and $\sigma_b$, then fit. Report the smallest values recovered reliably. These numbers are what give a null result its meaning.
- **Physical benchmark.** The movement model must recover the predicted response to density before the whiff model is read.
- **Within-park versus between-park.** The two density slopes should agree. If they do not, the between-park slope is not trusted.
- **Permutation null.** A variance parameter is never estimated as exactly zero, so $\sigma_b$ is compared with its distribution when each pitcher's densities are shuffled among his own games within park-month. The count of pitcher-pitches whose intervals exclude zero is compared with the count the same shuffle produces.
- **Within-game contrast.** Both starters in a game pitch in identical air. Replacing the park and density terms with a game effect removes every game-level confounder and still identifies differences in sensitivity between the two pitchers' pitches.
- **Roof placebo.** The model is refit on roof-closed and dome games using outdoor weather. Indoor air keeps the park's elevation but not the day's outdoor temperature, so the day-to-day slope and $\sigma_b$ should be indistinguishable from zero there.
- **Split-season stability.** Slopes are estimated separately on alternating seasons and correlated across pitcher-pitches. The observed correlation is compared with the reliability the fitted $\sigma_b$ implies.
- **Locked test.** The ladder is scored once on 2026.

### How results will be read

| Pattern | Conclusion |
|---|---|
| Movement does not follow the physical prediction | A data or measurement problem. Nothing else is interpreted until it is resolved. |
| Movement follows physics, M1 no better than M0 for whiffs | Thin air takes break off pitches, but not enough to change results by a detectable amount. Any real effect is smaller than the detectable size from the design analysis. |
| M1 beats M0, M2 and M3 add nothing | A league-wide adjustment per pitch type is sufficient. Useful for comparing pitchers across parks, but not for choosing between them. |
| M2 beats M1, M3 adds nothing | Sensitivity belongs to pitch shapes. It can be predicted from an arsenal, including for pitchers with little history. This is the most usable outcome. |
| M3 beats M2, slopes stable across seasons | Individuals differ beyond their pitch shapes. Pitcher-level profiles are justified, with intervals. |
| $\sigma_b$ above the null but slopes unstable or no gain on 2026 | Apparent differences that do not persist. Not usable for prediction. |
| Heterogeneity in the arm outcomes but not the air outcomes | A personal response to conditions, not an aerodynamic one. |
| Roof placebo, within-game contrast, or the two density slopes disagree with the main fit | Confounding or park-specific measurement. The main estimates are not interpreted until it is resolved. |

Each of these is a reportable result.

### What a team could do with each result

| Result | Use |
|---|---|
| League-wide density effect per pitch type | Put pitch grades from different parks, spring training sites, and Triple-A altitude parks on a common footing |
| Shape-specific effects | Shift pitch usage toward the pitches that hold their value in that day's air; rank acquisition targets by how well their arsenal fits a home park |
| Pitcher-specific effects | Adjust individual game plans and projections for a move between parks |

None of these is claimed in advance. They are the reasons the brackets are worth filling in.

## Data Sources

### MLB Statcast

Source: Baseball Savant · Acquisition: pybaseball · Proposed coverage: 2020–2025 regular seasons (with the 2026 season held out as a final test)

| Variable | Description |
|---|---|
| Batter ID / Pitcher ID | Unique player identifiers |
| Game ID and date | Unique game identifier and date |
| Events | Plate appearance outcomes |
| Exit velocity, launch angle | Batted-ball quality |
| Expected statistics | Expected wOBA and related contact-quality measures |
| Pitch type, velocity, spin rate, spin axis | Pitch characteristics |
| Induced vertical and horizontal break | Pitch movement |
| Release point, plate location | Arm slot and command |
| Pitch description | Swings and whiffs |
| Handedness | Batter and pitcher orientation |

Pitch-level data will be aggregated to the pitcher-game-pitch-type level, keeping the number of pitches and swings in each cell.

Coverage starts in 2020 because Statcast changed tracking systems that year, and pitch movement is not measured the same way before it. The 2017–2019 seasons are used only for the secondary strikeout model, which does not depend on movement.

### Game Metadata

Source: MLB Stats API

- Venue (keyed by venue ID, not home team), venue elevation, first-pitch time, day/night
- Roof type and game-level roof status
- Temperature and wind as recorded at first pitch, used to check the gridded weather for measurement error

### Meteorological Data

Source: Open-Meteo Historical Weather API

| Variable | Description |
|---|---|
| Temperature | Ambient air temperature |
| Relative humidity | Atmospheric moisture |
| Dew point | Atmospheric moisture indicator |
| Surface pressure | Atmospheric pressure at the ballpark |
| Wind speed and direction | Atmospheric airflow |
| Precipitation | Rainfall measurements |

Air density is computed from temperature, surface pressure, and humidity. Surface pressure, not sea-level pressure, is used so that elevation is already included.

## Libraries

| Category | Libraries |
|---|---|
| Numerical computing | NumPy, SciPy |
| Data manipulation | Pandas, Polars |
| Data acquisition | Requests, pybaseball |
| Data storage | DuckDB, PyArrow |
| Statistical modeling | Statsmodels, Bambi |
| Bayesian inference | PyMC, ArviZ |
| Causal machine learning | EconML, DoubleML |
| Machine learning | Scikit-learn, LightGBM / XGBoost |
| Interpretable models | pyGAM, SHAP |
| Hyperparameter optimization | Optuna |
| Experiment tracking | MLflow |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Software testing | Pytest |

## Mathematical Foundations

- Linear algebra and multivariable calculus
- Probability theory and mathematical statistics
- Regression, generalized linear models, and mixed-effects models
- Bayesian inference and hierarchical modeling
- Causal inference (potential outcomes, confounding, heterogeneous treatment effects)
- Statistical learning theory (generalization, bias–variance, regularization)
- Optimization
- Uncertainty quantification

## Installation

```bash
git clone https://github.com/minhachung/AtmosBall.git
cd AtmosBall

python3 -m venv .venv
source .venv/bin/activate

pip install -e .
pip install pytest
```

## Reproducing the results

Raw data is not stored in the repository. Each season takes about ten minutes to download.

```bash
# Download and build the development and validation seasons
for s in 2020 2021 2022 2023 2024 2025; do python scripts/01_fetch_data.py --season $s; done
python scripts/02_build_dataset.py --seasons 2020 2021 2022 2023 2024 2025

# Frozen model on 2020-2023: simulation check, movement, whiffs, shuffle test
python scripts/04_fit_hierarchical.py --stages sim movement whiff perm --perms 20 \
    --seasons 2020 2021 2022 2023 --out results/frozen_dev

# Validation on 2024-2025
python scripts/07_validate.py --frozen results/frozen_dev/whiff.json --seasons 2024 2025
```

The 2026 test season needs `--unlock-test` on each script; see `TEST_PLAN_2026.md`.

Checks added by the audit after the test (see `results/README.md`):

```bash
# Slope persistence between two fits
python scripts/05_slope_persistence.py --a results/frozen_dev --b results/validation \
    --out results/audit_checks/slope_persistence_2024_25.json

# Closed-roof placebo, within-park and between-park parts, clustering by park, month dummies
python scripts/13_robustness.py --frozen results/frozen_dev/whiff.json \
    --periods 2020-2023 2024-2025 2026 2020-2026 --unlock-test

# Whiff model with a pitcher-game effect, and the shuffle that moves every game
python scripts/04_fit_hierarchical.py --stages whiff --game-effect --out results/audit_dev_game_effect
python scripts/04_fit_hierarchical.py --stages perm --perms 20 --shuffle anomaly \
    --out results/audit_shuffle_anomaly
```

## Running Tests

```bash
pytest -v              # includes one short MCMC fit
pytest -m "not slow"   # skips it
```

## Research Validity and Limitations

I understand that there are very many factors in baseball that can change various outcomes (which is why baseball is my favorite sport!). That being said, as a researcher, I understand that my results cannot always be what I expected. Therefore, I will strictly prioritize methodological rigor over model complexity.

In order to ensure the validity and rigor of my claims, my research will account for:

- **Noisy outcomes.** A pitcher may get only a handful of swings against one pitch type in a game. Pitcher-level estimates will be partially pooled and always reported with uncertainty, and pitchers will not be ranked on unstable point estimates. All starting pitchers enter the model; individual profiles are shown only for those with at least 30 outdoor starts in the sample.
- **A small effect away from extreme parks.** Air density at one sea-level park varies by only a few percent from day to day. Most of the contrast is between parks and between spring and summer. The design analysis states the smallest effect on whiff rate the data can detect before any real fit.
- **Air versus arm.** Pitchers change their grip, effort, and pitch selection with conditions. The movement model conditions on that game's measured spin and velocity to separate what the air did from what the pitcher did, and pitch selection is analysed separately.
- **Real versus apparent differences.** Before identifying *which* players are sensitive, I will test whether between-player differences exceed what chance alone would produce, using the permutation null above.
- **Weather entangled with the schedule.** Air density tracks the month, and particular parks, opponents, and times of day come with particular weather. A park-to-park comparison like my motivating example also mixes weather with home/away, opponent, and a handful of starts. The day-to-day slope therefore comes from within-park variation, the between-park slope is reported separately, and home/away, opponent, and day/night are controlled.
- **Correlated weather variables.** Temperature, humidity, pressure, and dew point move together, so individual coefficients can be unstable. The primary analysis combines them into air density, the one quantity the physics acts through, and estimates pitcher-specific effects for it alone.
- **Indoor and retractable-roof stadiums.** Games played under a roof will be excluded from the main analysis and used as a placebo check: outdoor weather should show no effect indoors.
- **Researcher flexibility.** With many outcomes, weather variables, and model choices, something will look significant by chance. The primary analysis is fixed before the 2026 test season is opened, and every other result is labelled secondary or exploratory.
- Temporal and feature leakage, using chronological train/validation/test splits by season
- Dependence among observations from the same game
- Changes in the ball, humidor use, rules, and tracking systems across seasons, including the mid-2021 enforcement against grip substances (2021 is split at that date), the 2022 move to humidors in every park, the 2023 pitch clock, and a sensitivity check that drops the shortened 2020 season
- Park-to-park differences in pitch tracking, which the park effects absorb and the within-park slope avoids
- Limitations of historical meteorological measurements: gridded weather data is not the exact air inside a stadium, and measurement error pulls estimated effects toward zero
- Selection effects (e.g., which players face which conditions, and who remains in the rotation or lineup)
- Multiple comparisons across many players
- Distinctions between predictive association and causation

Individual weather sensitivity estimates will not be interpreted as causal effects without sufficient supporting evidence.

## Related Research

- Callahan, C. W., et al. (2023). Global Warming, Home Runs, and the Future of America's Pastime. *Bulletin of the American Meteorological Society*.
- Wager, S., & Athey, S. (2018). Estimation and Inference of Heterogeneous Treatment Effects using Random Forests. *Journal of the American Statistical Association*.
- Chernozhukov, V., et al. (2018). Double/Debiased Machine Learning for Treatment and Structural Parameters. *The Econometrics Journal*.
- Gelman, A., & Hill, J. (2007). *Data Analysis Using Regression and Multilevel/Hierarchical Models*. Cambridge University Press.
- Nathan, A. M. (2008). The Effect of Spin on the Flight of a Baseball. *American Journal of Physics*.
- MLB Baseball Savant
- Open-Meteo Historical Weather API
- pybaseball

# AtmosBall

**Who Does the Weather Affect? Machine Learning for Player-Specific Weather Sensitivity in MLB**

<img width="636" height="481" alt="image" src="https://github.com/user-attachments/assets/dcec2ad4-57c6-4f2b-8a22-56a747970518" />

hi there

## Overview & Motivation

AtmosBall is an independent machine learning research project investigating how weather conditions influence individual Major League Baseball (MLB) player performance, and, most importantly, **which players are affected more than others**.

My initial motivation was very simple: I wanted to know why Tarik Skubal did not perform as well in Los Angeles as he did in Detroit. I found it unusual that he wouldn't perform better, if not equally well, in Los Angeles, since I personally perform much better (both in life and athletics) in a warmer climate.

Was it simply that he preferred Detroit over Los Angeles? Will a change in climate affect his performance going forward? Or are there other factors that overshadow weather as a variable influencing a player's performance?

It is well established that weather changes baseball on average: warm air helps fly balls carry, and more home runs are hit on hot days. Much less is known about whether **individual players respond to weather differently**, whether those differences are real or just noise, and what kinds of players are most sensitive. AtmosBall treats weather as an input to machine learning models of game-level performance and uses modern heterogeneous-effect methods to answer that question with honest uncertainty.

Note: This project is going to be built **FROM SCRATCH** for educational purposes.

## The Conclusion This Project Is Designed to Reach

The study is built so that it ends in one sentence that is worth reading whichever way the data falls:

> Among MLB starting pitchers, individual differences in temperature sensitivity are **[real / not detectable above a stated size]**, are **[mostly explained by player traits / mostly unexplained]**, **[do / do not]** persist across seasons, and **[do / do not]** improve predictions for a season the models never saw.

Everything below is arranged to make each bracket decidable. That takes four commitments:

1. **One primary analysis, fixed in advance.** One population, one outcome, one weather variable, one hypothesis. Everything else is labelled secondary or exploratory.
2. **Conclusions about the population before conclusions about people.** A starter makes about 30 starts a season, so a single player's sensitivity is estimated poorly. The spread of sensitivities across all players, and the traits that predict it, are estimated far better. Those are the headline results; individual players come last.
3. **A null result that means something.** Before touching real data, I simulate data with known sensitivities to learn the smallest effect this design can detect. If nothing is found, the conclusion is "any individual effect is smaller than X", not "I found nothing".
4. **Outcomes chosen to separate mechanisms.** Weather can reach a pitcher's results through the pitcher himself or through the flight of the ball after contact. The outcomes are ordered so the two can be told apart.

## Research Questions

**Primary**

1. Do starting pitchers differ in their sensitivity to game-time temperature by more than random variation would produce?

**Secondary** (each only interpreted in light of the answer to 1)

2. How much of that difference is explained by player traits (e.g., pitch mix, velocity, spin, fly-ball rate, age, handedness), and how much is left unexplained?
3. Are individual sensitivities stable across seasons?
4. Do player-specific weather effects improve out-of-sample predictions compared with a single league-wide weather effect?
5. Through which channel does weather act: before contact (the pitcher and his pitches) or after contact (ball flight)?

**Exploratory**

6. How do humidity, pressure, wind, and precipitation relate to performance, and do the answers above carry over to hitters?

## Research Objectives

- Construct an integrated player-game dataset combining Statcast, game metadata, and historical weather.
- Run a simulation-based design analysis to establish what effect sizes are detectable before fitting real data.
- Build strong weather-agnostic baselines for game-level player performance.
- Estimate the league-wide weather effect from within-park, within-month variation.
- Estimate the between-player spread in weather sensitivity, calibrated against a permutation null.
- Explain sensitivity using player traits, cross-checked with a second heterogeneous-effect method.
- Test stability across seasons and predictive value on a locked 2026 test season.
- Quantify uncertainty in every player-level estimate.
- Develop an interactive dashboard for exploring player weather profiles.
- Produce a reproducible research manuscript.

## Primary Analysis (pre-specified)

| Choice | Primary specification | Why |
|---|---|---|
| Population | Starting pitchers, outdoor and roof-open games | The motivating question; about 20–25 batters faced per start gives far more information per game than a hitter's 4 plate appearances |
| Outcome | Strikeouts per batter faced in a start | Decided before the ball is in play, so it isolates the pitcher from ball flight; stabilizes faster than runs |
| Weather variable | Temperature at first pitch, as a deviation from the park-month average | One interpretable variable; temperature, pressure, humidity, and dew point move together and cannot support separate player-level slopes |
| Hypothesis | The between-player standard deviation of temperature slopes, $\sigma_b$, exceeds its permutation-null distribution | Tests whether differences are real before asking whose they are |
| Data | Develop on 2017–2023, validate on 2024–2025, test once on 2026 | Chronological; 2026 stays unopened until the analysis plan is frozen in a tagged commit |

**Outcome ladder for mechanism (secondary).** The same model is refit on outcomes that sit at successive stages of a plate appearance:

| Stage | Outcome | What heterogeneity here would mean |
|---|---|---|
| Before contact | Strikeout rate, walk rate, pitch velocity and movement | The pitcher himself responds differently: grip, pitch movement in thin or dense air, physiology |
| At contact | Expected wOBA on contact (a Statcast model output, flagged as such) | Quality of contact allowed changes with weather |
| After contact | Actual wOBA, home runs, runs allowed | Adds ball flight. Heterogeneity that appears only here is exposure (e.g., fly-ball pitchers lose more when the ball carries), not a personal response |

If sensitivity shows up only after contact and is explained by fly-ball rate, the answer to "who is affected?" is "whoever allows the most fly balls", which is a physics result. If it shows up before contact, it is about the player.

## Modeling Framework

The unit of observation is a **player-game**: one pitcher's start, or one hitter's game. For player $i$ in game $g$, outcomes are modeled with a hierarchical Bayesian model:

```math
\begin{aligned}
y_{ig} &\sim \text{Likelihood}\big(\eta_{ig}\big) \\
\eta_{ig} &= \alpha + \alpha_{i,\text{season}[g]} + \gamma_{\text{park}[g]} + \kappa_{\text{park}[g],\text{month}[g]} + \mathbf{x}_{ig}^\top \boldsymbol{\theta} + \tilde{t}_g \left( \beta + b_i \right) + \tilde{\mathbf{w}}_g^\top \boldsymbol{\lambda} \\
b_i &= \mathbf{z}_i^\top \boldsymbol{\Gamma} + u_i, \qquad u_i \sim \mathcal{N}(0, \sigma_b^2)
\end{aligned}
```

- $y_{ig}$: game-level outcome (primary: strikeouts in a start)
- Likelihood: chosen to match the outcome (negative binomial with a batters-faced exposure offset for counts, normal for rate statistics)
- $\eta_{ig}$: linear predictor on the scale of the link function
- $\alpha_{i,\text{season}}$: player $i$'s baseline in that season, partially pooled toward his career level, so a pitcher improving or declining is not mistaken for a weather effect
- $\gamma_{\text{park}}$, $\kappa_{\text{park},\text{month}}$: park and park-by-month effects. With these in the model, the weather effect is learned only from days that are warmer or colder than usual *for that park at that time of year*
- $\mathbf{x}_{ig}$: other baseball context (home/away, opponent lineup quality, handedness, day/night, days of rest)
- $\tilde{t}_g$: standardized temperature at first pitch
- $\tilde{\mathbf{w}}_g$: other raw weather variables (humidity, pressure, wind, precipitation), standardized, with league-wide effects $\boldsymbol{\lambda}$ only
- $\beta$: league-wide temperature effect
- $b_i$: player $i$'s deviation from the league-wide effect. **This is the central quantity of the project.**
- $\mathbf{z}_i$: player traits (e.g., pitch mix, velocity, spin, fly-ball rate, age), computed from prior-season data so they cannot leak the outcome
- $\boldsymbol{\Gamma}$: how player traits predict weather sensitivity
- $\sigma_b$: between-player variation in sensitivity that traits do not explain

The core question "Who is more affected?" becomes three estimable quantities, in this order: whether the spread of the $b_i$ is meaningfully greater than zero, how much of that spread is explained by player traits ($\boldsymbol{\Gamma}$) versus left unexplained ($\sigma_b$), and only then which players' $b_i$ are credibly different from zero.

Player-specific slopes on the other weather variables are an exploratory extension, fit only if the temperature analysis finds real heterogeneity.

### Model ladder

Each research question is a comparison between two rungs, scored by out-of-sample log predictive density with intervals from a bootstrap over games.

| Model | Weather terms | Comparison answers |
|---|---|---|
| M0 | None | Baseline |
| M1 | League-wide effect only ($b_i = 0$) | M1 vs M0: does weather matter at all for this outcome? |
| M2 | League-wide plus trait-predicted slopes ($b_i = \mathbf{z}_i^\top \boldsymbol{\Gamma}$) | M2 vs M1: do *kinds* of players differ? |
| M3 | Full model with individual slopes | M3 vs M2: do *individuals* differ beyond their traits? |
| GBM | Gradient boosting with weather and player features | Does a flexible model find weather structure the linear slopes miss? |

A causal forest (EconML) is fit as an independent check on M2: the traits it identifies as moderators should agree with $\boldsymbol{\Gamma}$.

### Checks that decide whether a result is believed

- **Design analysis first.** Simulate player-games from the model with the real schedule and known values of $\sigma_b$, then fit. Report the smallest $\sigma_b$ recovered reliably. This number is what gives a null result its meaning.
- **Permutation null.** A variance parameter is never estimated as exactly zero, so $\sigma_b$ is compared with its distribution when each player's temperatures are shuffled among his own games within park-month. The count of players whose intervals exclude zero is compared with the count the same shuffle produces.
- **Within-game contrast.** Both starters in a game pitch in identical weather, park, and conditions. Replacing the park and month terms with a game effect removes every game-level confounder and still identifies differences in sensitivity between the two pitchers.
- **Roof placebo.** The model is refit on roof-closed and dome games using outdoor weather. Both $\beta$ and $\sigma_b$ should be indistinguishable from zero there.
- **Split-season stability.** Slopes are estimated separately on odd and even seasons and correlated across players. The observed correlation is compared with the reliability the fitted $\sigma_b$ implies.
- **Locked test.** The ladder is scored once on 2026.

### How results will be read

| Pattern | Conclusion |
|---|---|
| $\sigma_b$ inside the permutation null, M2 and M3 no better than M1 | No detectable individual sensitivity. Any real difference is smaller than the detectable size from the design analysis, and a league-wide adjustment is sufficient. |
| M2 beats M1, M3 adds nothing | Sensitivity belongs to types of players. It can be predicted from traits, including for players with little history. |
| M3 beats M2, slopes stable across seasons | Individuals differ beyond their measured traits. Player-level profiles are justified, with intervals. |
| $\sigma_b$ above the null but slopes unstable or no gain on 2026 | Apparent differences that do not persist. Not usable for prediction. |
| Heterogeneity after contact only | Ball-flight exposure, not a personal response to weather. |
| Roof placebo or within-game contrast disagrees with the main fit | Schedule confounding. The main estimates are not interpreted until it is resolved. |

Each of these is a reportable result.

## Data Sources

### MLB Statcast

Source: Baseball Savant · Acquisition: pybaseball · Proposed coverage: 2017–2025 regular seasons (with the 2026 season held out as a final test)

| Variable | Description |
|---|---|
| Batter ID / Pitcher ID | Unique player identifiers |
| Game ID and date | Unique game identifier and date |
| Events | Plate appearance outcomes |
| Exit velocity, launch angle | Batted-ball quality |
| Expected statistics | Expected wOBA and related contact-quality measures |
| Pitch velocity, spin rate, pitch type | Pitcher characteristics |
| Handedness | Batter and pitcher orientation |

Pitch-level data will be aggregated to the player-game level.

### Game Metadata

Source: MLB Stats API

- Venue (keyed by venue ID, not home team), first-pitch time, day/night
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

The following commands are intended for use once the package configuration and dependencies have been implemented.

```bash
git clone https://github.com/minhachung/AtmosBall.git
cd AtmosBall

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

## Running Tests

```bash
pytest -v
```

## Launching Dashboard

```bash
streamlit run dashboard/app.py
```

## Research Validity and Limitations

I understand that there are very many factors in baseball that can change various outcomes (which is why baseball is my favorite sport!). That being said, as a researcher, I understand that my results cannot always be what I expected. Therefore, I will strictly prioritize methodological rigor over model complexity.

In order to ensure the validity and rigor of my claims, my research will account for:

- **Noisy game-level outcomes.** A single game is mostly luck, and a starting pitcher makes only about 30 starts per season. Player-level estimates will be partially pooled and always reported with uncertainty, and players will not be ranked on unstable point estimates. All pitchers enter the model; individual profiles are shown only for those with at least 30 outdoor starts in the sample.
- **Real versus apparent differences.** Before identifying *which* players are sensitive, I will test whether between-player differences exceed what chance alone would produce, using the permutation null above.
- **Weather entangled with the schedule.** Temperature tracks the month, and particular parks, opponents, and times of day come with particular weather. A park-to-park comparison like my motivating example also mixes weather with home/away, opponent, and a handful of starts. Estimates therefore come from within-park, within-month variation, with home/away, opponent, and day/night controlled.
- **Correlated weather variables.** Temperature, humidity, pressure, and dew point move together, so individual coefficients can be unstable. Player-specific effects are estimated for temperature only in the primary analysis; league-wide coefficients on the others are interpreted with this in mind.
- **Indoor and retractable-roof stadiums.** Games played under a roof will be excluded from the main analysis and used as a placebo check: outdoor weather should show no effect indoors.
- **Researcher flexibility.** With many outcomes, weather variables, and model choices, something will look significant by chance. The primary analysis is fixed before the 2026 test season is opened, and every other result is labelled secondary or exploratory.
- Temporal and feature leakage, using chronological train/validation/test splits by season
- Dependence among observations from the same game
- Changes in the ball, humidor use, rules, and tracking systems across seasons, including a sensitivity check that drops the shortened 2020 season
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
- MLB Baseball Savant
- Open-Meteo Historical Weather API
- pybaseball

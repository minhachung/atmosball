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

## Research Questions

1. How do temperature, humidity, atmospheric pressure, wind, and precipitation relate to game-level player performance?
2. Do individual players differ in their sensitivity to weather beyond what random variation would produce?
3. If they do, which players are most affected, and which player characteristics (e.g., pitch velocity, spin, batted-ball profile, age, handedness) explain the differences?
4. Are individual weather sensitivities stable across seasons?
5. Do player-specific weather effects improve out-of-sample predictions compared with a single league-wide weather effect?

## Research Objectives

- Construct an integrated player-game dataset combining Statcast, game metadata, and historical weather.
- Build strong weather-agnostic baselines for game-level player performance.
- Estimate league-wide weather effects while controlling for park, season, month, opponent, and player quality.
- Estimate player-specific weather effects with several heterogeneous-effect methods and compare them.
- Test whether between-player differences are statistically real, stable across seasons, and predictive out of sample.
- Explain sensitivity using player characteristics.
- Quantify uncertainty in every player-level estimate.
- Develop an interactive dashboard for exploring player weather profiles.
- Produce a reproducible research manuscript.

## Modeling Framework

## Modeling Framework

The unit of observation is a **player-game**: one pitcher's start, or one hitter's game. For player $i$ in game $g$, outcomes are modeled with a hierarchical Bayesian model:

```math
\begin{aligned}
y_{ig} &\sim \text{Likelihood}\big(\eta_{ig}\big) \\
\eta_{ig} &= \alpha + \alpha_i + \gamma_{\text{park}[g]} + \delta_{\text{season}[g]} + \mathbf{x}_{ig}^\top \boldsymbol{\theta} + \mathbf{w}_g^\top \left( \boldsymbol{\beta} + \mathbf{b}_i \right) \\
\mathbf{b}_i &= \Gamma\,\mathbf{z}_i + \mathbf{u}_i, \qquad \mathbf{u}_i \sim \mathcal{N}(\mathbf{0}, \Sigma_u)
\end{aligned}
```

- $y_{ig}$: game-level outcome (e.g., strikeouts in a start, runs allowed, expected wOBA in a game)
- Likelihood: chosen to match the outcome (negative binomial with an exposure offset for counts, normal for rate statistics)
- $\eta_{ig}$: linear predictor on the scale of the link function
- $\alpha_i$: player $i$'s baseline performance
- $\gamma_{\text{park}}$, $\delta_{\text{season}}$: park and season effects
- $\mathbf{x}_{ig}$: other baseball context (opponent, month, handedness, day/night)
- $\mathbf{w}_g$: raw weather variables at game time (standardized)
- $\boldsymbol{\beta}$: league-wide weather effect
- $\mathbf{b}_i$: player $i$'s deviation from the league-wide effect. **This is the central quantity of the project.**
- $\mathbf{z}_i$: player traits (e.g., velocity, spin, batted-ball profile, age)
- $\Gamma$: how player traits predict weather sensitivity
- $\Sigma_u$: between-player variation in sensitivity that traits do not explain

The core question "Who is more affected?" becomes three estimable quantities: whether the spread of the $\mathbf{b}_i$ is meaningfully greater than zero, which players' $\mathbf{b}_i$ are credibly different from zero, and how much of that spread is explained by player traits ($\Gamma$) versus left unexplained ($\Sigma_u$).
### Methods to compare

| Method | Role |
|---|---|
| Regression with weather × player-trait interactions | Explains *why* certain players are more sensitive |
| Mixed-effects models with random slopes | Player-specific weather slopes with partial pooling |
| Bayesian hierarchical models | Full uncertainty on every player's sensitivity |
| Causal forests and meta-learners | Flexible heterogeneous weather effects as functions of player traits |
| Double/debiased machine learning | Separates weather effects from park, schedule, and opponent confounding |
| Gradient boosting with SHAP interaction values | Predictive benchmark and interpretation |
| Generalized additive models with interactions | Smooth, interpretable effect curves |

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

- Venue, first-pitch time, day/night
- Roof type and game-level roof status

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

- **Noisy game-level outcomes.** A single game is mostly luck, and a starting pitcher makes only about 30 starts per season. Player-level estimates will be partially pooled and always reported with uncertainty, and players will not be ranked on unstable point estimates.
- **Real versus apparent differences.** Before identifying *which* players are sensitive, I will test whether between-player differences exceed what chance alone would produce.
- **Weather entangled with the schedule.** Temperature tracks the month, and particular parks, opponents, and times of day come with particular weather. Park, season, month, opponent, and day/night effects will be controlled.
- **Correlated weather variables.** Temperature, humidity, pressure, and dew point move together, so individual coefficients can be unstable. Effects will be interpreted with this in mind.
- **Indoor and retractable-roof stadiums.** Games played under a roof will be excluded from the main analysis and used as a placebo check: outdoor weather should show no effect indoors.
- Temporal and feature leakage, using chronological train/validation/test splits by season
- Dependence among observations from the same game
- Changes in the ball, humidor use, rules, and tracking systems across seasons
- Limitations of historical meteorological measurements: gridded weather data is not the exact air inside a stadium
- Selection effects (e.g., which players face which conditions, and who remains in the lineup)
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


# AtmosBall 

### Physics-Guided Machine Learning for Weather-Adjusted MLB Player Performance

<img width="636" height="481" alt="image" src="https://github.com/user-attachments/assets/dcec2ad4-57c6-4f2b-8a22-56a747970518" />

hi there

## Overview & Motivation 

AtmosBall is an independent machine learning research project that builds a **differentiable physics simulator of baseball flight**. It uses that simulator to study how atmospheric conditions change pitches, batted balls, and ultimately player performance.

My initial motivation was very simple—I wanted to know why Tarik Skubal did not perform as well in Los Angeles as he did in Detroit. I found it unusual that he wouldn't perform *better*, if not equally well, in Los Angeles, since I personally perform much better (both in life and athletics) in a warmer climate.

Was it simply that he preferred Detroit over Los Angeles? Now that he is returning to a colder climate with the Mets, will he be able to return to his peak performance? Or are there other factors that overshadow weather as a variable influencing a player's performance?

Answering questions like these requires knowing what the air actually does to a baseball. A thrown or batted ball is governed by gravity, aerodynamic drag, and the Magnus force, and both drag and Magnus scale with air density. Textbook models of these forces use simplified, fixed coefficients. AtmosBall instead writes the equations of motion as a differentiable ODE, so the unknown aerodynamic quantities (drag and lift coefficients, and how they depend on speed, spin, and atmosphere) can be learned from millions of tracked MLB pitches by gradient descent. A small neural network corrects what the physics gets wrong, while the physics keeps the model interpretable and data-efficient.

Note: This project is implemented **FROM SCRATCH** for educational purposes. 

## Research Questions

- Can a differentiable physics simulator, trained on Statcast tracking data, reproduce observed pitch trajectories more accurately than a standard fixed-coefficient physics model?
- How do drag and lift coefficients depend on velocity, spin rate, spin axis, and air density, and do the learned relationships agree with wind-tunnel and published baseball-physics results?
- How much do temperature, humidity, pressure, altitude, and air density change pitch movement (induced break) and batted-ball carry?
- Does a physics-guided model (simulator plus learned residual) generalize better across seasons and ballparks than a purely data-driven model of the same size?
- Do individual pitchers' arsenals differ in atmospheric sensitivity, for example because of their spin characteristics?
- Can the simulator support counterfactual "same pitch, different air" analysis, such as how a pitcher's arsenal would move in a different home ballpark?

## Research Objectives

Construct an integrated pitch-tracking and meteorological dataset.
Implement a numerical trajectory simulator (gravity + drag + Magnus) with a validated ODE solver.
Make the simulator differentiable end-to-end and fit aerodynamic parameters by gradient descent.
Add a neural residual term (universal differential equation) and compare it against the pure-physics model.
Benchmark against non-physics baselines (gradient boosting, MLP) under chronological validation.
Quantify parameter and predictive uncertainty (ensembles and/or Bayesian inference).
Extend from pitches to batted balls, where spin is unobserved and must be treated as a latent variable.
Use the trained simulator for weather-adjusted, counterfactual player analysis.
Develop an interactive trajectory visualization dashboard.
Produce a reproducible research manuscript.

## Model Sketch 

Equation of motion for ball velocity v in still air (wind adds relative-velocity term): 

```math
m \frac{d\mathbf{v}}{dt} = m\mathbf{g}
- \frac{1}{2} \rho A C_D \lVert \mathbf{v} \rVert \mathbf{v}
+ \frac{1}{2} \rho A C_L \lVert \mathbf{v} \rVert^2 \frac{\boldsymbol{\omega} \times \mathbf{v}}{\lVert \boldsymbol{\omega} \times \mathbf{v} \rVert}
+ f_\theta(\mathbf{v}, \boldsymbol{\omega}, \rho)
```

where: 
- ρ: air density computed from temperature, pressure, and humidity
- $C_D, C_L$: drag and lift coefficients, parameterized as functions of speed, spin, and Reynolds number and learned from data
- $f_θ$: small neural residual (optional), regularized to stay small so physics explains as much as possible
- Training: integrate from release, compare simulated positions and velocities with tracked ones, and backpropagate through the solver (or use the adjoint method)

## Data Sources

### MLB Statcast

- Source: [Baseball Savant](https://baseballsavant.mlb.com/)
- Acquisition: [Pybaseball](https://github.com/jldbc/pybaseball)
- Proposed coverage: 2017–2025 MLB regular seasons

| Variable | Description |
|---|---|
| Batter ID | Unique player identifier |
| Pitcher ID | Unique pitcher identifier |
| Exit velocity | Initial batted-ball speed |
| Launch angle | Vertical angle of contact |
| Hit distance | Estimated batted-ball distance |
| Spray direction | Horizontal direction of contact |
| Pitch velocity | Initial pitch speed |
| Pitch type | Pitch classification |
| Pitch location | Location relative to strike zone |
| Handedness | Batter and pitcher orientation |
| Events | Plate appearance outcomes |
| Game ID | Unique game identifier |

### Meteorological Data

Source: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)

| Variable | Description |
|---|---|
| Temperature | Ambient air temperature |
| Humidity | Relative atmospheric humidity |
| Pressure | Atmospheric pressure |
| Wind speed | Atmospheric wind velocity |
| Wind direction | Direction of airflow |
| Dew point | Atmospheric moisture indicator |
| Precipitation | Rainfall measurements |
| Air density | Derived atmospheric density |

### Stadium Metadata

- Geographic coordinates
- Elevation
- Field orientation
- Outfield dimensions
- Roof configuration and status
- Park effects

## Libraries

| Category | Libraries |
|---|---|
| Numerical computing | NumPy, SciPy |
| Data manipulation | Pandas, Polars |
| Data acquisition | Requests, Pybaseball |
| Data storage | DuckDB, PyArrow |
| Atmospheric science | MetPy |
| Statistical modeling | Statsmodels |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Bayesian inference | PyMC, ArviZ |
| Data visualization | Matplotlib, Seaborn, Plotly |
| Model interpretability | SHAP |
| Hyperparameter optimization | Optuna |
| Experiment tracking | MLflow |
| Backend development | FastAPI |
| Dashboard development | Streamlit |
| Software testing | Pytest |

## Mathematical Foundations

- Ordinary differential equations and numerical integration (Runge–Kutta, adaptive step size, stiffness)
- Automatic differentiation and the adjoint sensitivity method
- Classical mechanics and aerodynamics (drag, Magnus effect, Reynolds number)
- Thermodynamics of moist air (ideal gas law, vapor pressure)
- Linear algebra and multivariable/vector calculus
- Optimization (gradient-based training, regularization)
- Probability, mathematical statistics, and Bayesian inference
- Uncertainty quantification
- Statistical learning theory (generalization, bias–variance)

## Installation

The following commands are intended for use once the package
configuration and dependencies have been implemented.

```bash
git clone https://github.com/minhachung/AtmosBall.git
cd AtmosBall

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### Running Tests

```bash
pytest -v
```

### Launching Dashboard

```bash
streamlit run dashboard/app.py
```

### Launching API

```bash
uvicorn api.main:app --reload
```

## Research Validity and Limitations

I understand that there are very many factors in baseball that can change various outcomes (which is why baseball is my favorite sport!). That being said, as a researcher, I understand that my results cannot always be what I expected. Therefore, I will strictly prioritize methodological rigor over model complexity.

In order to ensure the validity and rigor of my claims, my research will account for:

- **Statcast trajectories are fitted, not raw.** Public pitch data is a smooth fit to the tracking data (ax, ay, az describe one average acceleration per pitch), not the underlying ball-tracking positions. The simulator is therefore trained against a model of the trajectory, and any effect smaller than that fit's resolution cannot be detected.
- **Identifiability.** Drag, lift, spin efficiency, and ball properties can trade off against each other. Parameters will be checked for identifiability (e.g., profile likelihoods, sensitivity to initialization) before being interpreted.
- **Unobserved batted-ball spin.** Batted-ball spin is not public, so batted-ball results will be reported with that uncertainty made explicit.
- **The neural residual must not absorb the physics.** The residual will be regularized and ablated, and its size reported.
- Temporal leakage, using chronological train/validation/test splits by season
- Changes in the ball, humidor use, and tracking systems across seasons (e.g., the switch to Hawk-Eye in 2020)
- Stadium, pitcher, batter, and season effects
- Dependence among observations from the same game
- Differences between indoor, outdoor, and retractable-roof stadiums
- Limitations of historical meteorological measurements: gridded reanalysis is not the air inside a stadium
- Outdoor meteorological measurements may not accurately represent airflow within individual stadiums
- Parameter uncertainty and small sample sizes for player-level estimates
- Distinctions between predictive association and causation

The research will distinguish between two mechanisms:

1. Environmental effects on the ball's flight (physics, after release or contact).
2. Environmental effects on the player (velocity, spin, command, and contact quality before release or contact).

The simulator directly models the first. Claims about the second will not be interpreted as causal effects without sufficient supporting evidence.

## Related Research

- Callahan, C. W., et al. (2023). Global Warming, Home Runs, and the Future of America's Pastime. Bulletin of the American Meteorological Society.
- Nathan, A. M. The Physics of Baseball (research articles on drag, lift, and trajectory analysis). baseball.physics.illinois.edu
- Chen, R. T. Q., et al. (2018). Neural Ordinary Differential Equations. NeurIPS.
- Rackauckas, C., et al. (2020). Universal Differential Equations for Scientific Machine Learning. arXiv:2001.04385.
- MLB Baseball Savant
- Open-Meteo Historical Weather API
- pybaseball
- SciPy, PyTorch, torchdiffeq, and PyMC documentation



# AtmosBall 

### Physics-Guided Machine Learning for Weather-Adjusted MLB Player Performance

## Overview & Motivation 

AtmosBall is an independent machine learning research project investigating how different climatic conditions influence individual Major League Baseball (MLB) player performance.

My initial motivation was very simple—I wanted to know why Tarik Skubal did not perform as well in Los Angeles as he did in Detroit. I found it unusual that he wouldn't perform *better*, if not equally well, in Los Angeles, since I personally perform much better (both in life and athletics) in a warmer climate.

Was it simply that he preferred Detroit over Los Angeles? Now that he is returning to a colder climate with the Mets, will he be able to return to his peak performance? Or are there other factors that overshadow weather as a variable influencing a player's performance?

The project integrates MLB Statcast data, historical meteorological observations, numerical physics simulations, hierarchical Bayesian inference, and machine learning to develop a framework for weather-adjusted player evaluation.

## Research Questions

- How do temperature, humidity, atmospheric pressure, wind, and air 
  density influence batted-ball outcomes?
- Do individual MLB players exhibit different environmental sensitivities?
- Can meteorological features improve out-of-sample predictions of 
  baseball performance?
- Can physics-guided machine learning outperform purely statistical models?
- Can player performance be normalized across atmospheric environments?
- Are individual weather sensitivities stable across multiple seasons?

## Research Objectives

- Construct an integrated baseball and meteorological dataset.
- Develop a numerical baseball trajectory simulator.
- Implement classical machine learning benchmarks.
- Estimate player-specific weather sensitivities through Bayesian inference.
- Develop neural networks with player and stadium embeddings.
- Investigate physics-guided residual learning.
- Quantify predictive and parameter uncertainty.
- Develop an interactive baseball analytics dashboard.
- Produce a reproducible research manuscript.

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

- Linear algebra
- Multivariable calculus
- Vector calculus
- Probability theory
- Mathematical statistics
- Bayesian inference
- Ordinary differential equations
- Numerical analysis
- Mathematical optimization
- Aerodynamics
- Information theory
- Statistical learning theory
- Uncertainty quantification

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

I understand that there are very many factors in baseball that can change various outcomes (which is
why baseball is my favorite sport!). That being said, as a researcher, I understand that my results 
cannot always be what I expected. Therefore, I will strictly prioritize methodological rigor over
model complexity. 

In order to ensure the validity and rigor of my claims, my research will account for: 

- Temporal and feature leakage
- Stadium, pitcher, batter, and season effects
- Dependence among observations from the same game
- Differences between indoor and outdoor stadiums
- Limitations of historical meteorological measurements (e.g. same temperature but different feeling) 
- Parameter uncertainty and small sample sizes
- Potential confounding variables (e.g. pitching style, swing mechanisms, etc.)
- Model generalization across seasons
- Distinctions between predictive association and causation
- Selection effects arising from conditioning on batted balls

Outdoor meteorological measurements may not accurately represent
airflow within individual stadiums.

The research will distinguish between two mechanisms:

1. Environmental effects on player performance before contact.
2. Environmental effects on baseball trajectories after contact.

Individual weather sensitivity estimates will not be interpreted
as causal effects without sufficient supporting evidence.

## Related Research

- Callahan et al. (2023). 
  [Global Warming, Home Runs, and the Future of America's Pastime](https://doi.org/10.1175/BAMS-D-22-0235.1).
  Bulletin of the American Meteorological Society.
- [MLB Baseball Savant](https://baseballsavant.mlb.com/)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [Pybaseball](https://github.com/jldbc/pybaseball)
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [PyMC Documentation](https://www.pymc.io/)



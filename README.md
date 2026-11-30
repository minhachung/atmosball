# AtmosBall 

### Physics-Guided Machine Learning for Weather-Adjusted MLB Player Performance

![Status](https://img.shields.io/badge/status-in%20development-orange)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ML](https://img.shields.io/badge/Machine%20Learning-blue)
![Research](https://img.shields.io/badge/Independent-Research-purple)

## Overview

AtmosBall is an independent scientific computing and machine learning 
research project investigating how atmospheric conditions influence 
individual Major League Baseball (MLB) player performance.

The project integrates MLB Statcast data, historical meteorological 
observations, numerical physics simulations, hierarchical Bayesian 
inference, and machine learning to develop a framework for 
weather-adjusted player evaluation.

Rather than treating weather as a uniform external factor, AtmosBall 
aims to investigate heterogeneous environmental sensitivities across 
individual players and determine whether these differences can be 
reliably estimated and generalized across seasons.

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

## System Architecture

```mermaid
flowchart TD
    A[MLB Statcast] --> C[Data Engineering]
    B[Historical Weather] --> C
    S[Stadium Metadata] --> C
    C --> D[Feature Engineering]
    D --> E[Physics Simulation]
    D --> F[Statistical Modeling]
    D --> G[Machine Learning]
    E --> H[Physics-Guided Learning]
    F --> I[Model Evaluation]
    G --> I
    H --> I
    I --> J[Uncertainty Quantification]
    J --> K[Prediction API]
    K --> L[Interactive Dashboard]
```

## Methodology

### Phase 1 — Data Engineering

Develop a reproducible pipeline for acquiring, cleaning, validating,
and integrating baseball and meteorological data.

- Automated API requests
- Missing-value analysis
- Temporal and geographic joins
- Vectorized numerical operations
- Feature engineering
- SQL-based analytical queries
- Columnar data storage
- Data validation
- Temporal leakage prevention

**Libraries:** NumPy, Pandas, Polars, Requests, Pybaseball, DuckDB, PyArrow.

### Phase 2 — Atmospheric Physics

Implement a numerical model of baseball flight under varying
atmospheric conditions.

The aerodynamic drag force is modeled as:

$$
\mathbf{F}_D =
-\frac{1}{2}\rho C_D A
\|\mathbf{v}-\mathbf{w}\|
(\mathbf{v}-\mathbf{w})
$$

where:

- $\rho$ represents air density.
- $C_D$ represents the drag coefficient.
- $A$ represents the cross-sectional area of the baseball.
- $\mathbf{v}$ represents baseball velocity.
- $\mathbf{w}$ represents wind velocity.

The equations of motion are expressed as:

$$
\frac{d\mathbf{x}}{dt}=\mathbf{v}
$$

$$
m\frac{d\mathbf{v}}{dt}
=
m\mathbf{g}+\mathbf{F}_D+\mathbf{F}_M
$$

where $\mathbf{F}_M$ represents the optional Magnus force.

Ordinary differential equations will be solved numerically using
SciPy's integration algorithms.

**Libraries:** NumPy, SciPy, MetPy.

### Phase 3 — Exploratory Data Analysis

Investigate statistical relationships between meteorological
conditions and baseball performance.

- Feature distributions
- Correlation matrices
- Conditional probability distributions
- Stadium-level environmental differences
- Seasonal trends
- Player-level performance variation
- Weather-dependent batted-ball outcomes
- Physical sensitivity analysis

**Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Plotly.

### Phase 4 — Classical Machine Learning

Develop statistical and machine learning benchmarks.

#### Models

- Ordinary least squares regression
- Logistic regression
- Ridge regression
- Lasso regression
- Random forests
- Gradient-boosted decision trees
- XGBoost

#### Prediction Targets

- Home run probability conditional on contact
- Batted-ball distance
- Expected batting outcomes
- Quality-of-contact metrics

#### Experimental Framework

Compare three feature configurations:

1. Baseball features only.
2. Baseball and meteorological features.
3. Baseball, meteorological, and physics-derived features.

Evaluate whether environmental information provides meaningful
incremental predictive value.

**Libraries:** NumPy, SciPy, Statsmodels, Scikit-learn, XGBoost.

### Phase 5 — Hierarchical Bayesian Modeling

Investigate heterogeneous environmental sensitivities across
individual players.

For player $i$ and batted ball $j$:

$$
Y_{ij}\sim\operatorname{Bernoulli}(p_{ij})
$$

$$
\operatorname{logit}(p_{ij})
=
\alpha_i+\beta_iT_{ij}
+\boldsymbol{\gamma}^{\top}\mathbf{x}_{ij}
$$

Player-specific coefficients follow population-level distributions:

$$
\alpha_i\sim\mathcal{N}(\mu_{\alpha},\sigma_{\alpha}^2)
$$

$$
\beta_i\sim\mathcal{N}(\mu_{\beta},\sigma_{\beta}^2)
$$

The model will investigate:

- Player-specific baseline performance
- Player-specific environmental coefficients
- Population-level weather effects
- Partial pooling
- Stadium-level variation
- Posterior uncertainty
- Parameter identifiability
- Cross-season stability

Bayesian inference will help distinguish genuine player-level
heterogeneity from sampling noise.

**Libraries:** PyMC, ArviZ, NumPy, SciPy.

### Phase 6 — Deep Learning

Develop neural network architectures capable of learning nonlinear
interactions between players, atmospheric conditions, and baseball
outcomes.

#### Proposed Architectures

- Multilayer perceptrons
- Player embeddings
- Pitcher embeddings
- Stadium embeddings
- Multi-task neural networks
- Physics-guided residual networks

#### Physics-Guided Residual Learning

Rather than predicting batted-ball distance entirely from data,
the proposed model combines physical predictions with learned
corrections:

$$
\hat{d}
=
d_{\text{physics}}+f_{\theta}(\mathbf{x})
$$

where:

- $d_{\text{physics}}$ is the numerical trajectory prediction.
- $f_{\theta}$ is a trainable neural network.
- $\mathbf{x}$ contains relevant baseball and environmental features.

For distance prediction, the network may be trained using:

$$
\mathcal{L}(\theta)
=
\frac{1}{N}
\sum_{i=1}^{N}
(d_i-\hat{d}_i)^2
+
\lambda\|\theta\|_2^2
$$

The objective is to investigate whether incorporating physical
structure improves predictive accuracy, sample efficiency,
interpretability, and generalization.

**Libraries:** PyTorch, NumPy, SciPy.

### Phase 7 — Model Evaluation

Models will be evaluated using rigorous experimental protocols.

- Chronological train-validation-test splits
- Out-of-season validation
- Grouped cross-validation
- Ablation studies
- Bootstrap confidence intervals
- Probability calibration
- Sensitivity analysis
- Hyperparameter optimization
- Feature importance analysis
- Reproducibility testing

| Task | Evaluation Metrics |
|---|---|
| Regression | MAE, RMSE, R² |
| Classification | Log loss, ROC-AUC, PR-AUC |
| Calibration | Brier score, calibration error |
| Bayesian inference | R-hat, ESS, posterior predictive checks |
| Physics simulation | Trajectory error, distance error |

**Libraries:** Scikit-learn, SHAP, Optuna, MLflow, ArviZ, Pytest.

### Phase 8 — Deployment

Develop an interactive baseball analytics platform.

#### Proposed Features

- Individual player weather profiles
- Weather-adjusted performance estimates
- Home run probability estimation
- Interactive baseball trajectory simulations
- Stadium comparisons
- Player comparison tools
- Environmental sensitivity analysis
- Predictive uncertainty visualization

**Libraries:** FastAPI, Streamlit, Plotly.

## Technology Stack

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

## Repository Structure

```text
AtmosBall/
├── atmosball/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── baseball.py
│   │   ├── weather.py
│   │   └── stadiums.py
│   ├── preprocessing/
│   │   ├── cleaning.py
│   │   ├── merging.py
│   │   └── features.py
│   ├── physics/
│   │   ├── air_density.py
│   │   ├── drag.py
│   │   ├── magnus.py
│   │   └── trajectory.py
│   ├── models/
│   │   ├── regression.py
│   │   ├── classification.py
│   │   ├── boosting.py
│   │   ├── hierarchical.py
│   │   ├── embeddings.py
│   │   ├── neural_network.py
│   │   └── physics_guided.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── validation.py
│   │   ├── calibration.py
│   │   └── uncertainty.py
│   └── visualization/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
├── experiments/
├── configs/
├── tests/
├── dashboard/
├── api/
├── results/
├── paper/
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Development Roadmap

### Milestone 1 — Data Engineering

- [ ] Initialize repository
- [ ] Configure Python environment
- [ ] Implement Statcast data acquisition
- [ ] Implement meteorological data acquisition
- [ ] Construct stadium metadata database
- [ ] Develop data cleaning pipeline
- [ ] Implement temporal and geographic joins
- [ ] Implement Parquet data storage
- [ ] Establish DuckDB analytical database
- [ ] Write data validation tests

### Milestone 2 — Scientific Computing

- [ ] Implement atmospheric density calculations
- [ ] Implement aerodynamic drag model
- [ ] Implement wind-vector transformations
- [ ] Implement optional Magnus force model
- [ ] Develop numerical trajectory solver
- [ ] Validate numerical solutions
- [ ] Conduct physical sensitivity analysis

### Milestone 3 — Exploratory Data Analysis

- [ ] Analyze feature distributions
- [ ] Construct correlation matrices
- [ ] Analyze missing data
- [ ] Visualize weather-performance relationships
- [ ] Analyze stadium-level differences
- [ ] Investigate player-level variation
- [ ] Generate research-quality figures

### Milestone 4 — Classical Machine Learning

- [ ] Implement linear regression using NumPy
- [ ] Implement logistic regression using NumPy
- [ ] Implement Scikit-learn regression benchmarks
- [ ] Train regularized regression models
- [ ] Train random forest models
- [ ] Train XGBoost models
- [ ] Compare weather-augmented models
- [ ] Conduct ablation studies

### Milestone 5 — Bayesian Inference

- [ ] Formulate hierarchical probability model
- [ ] Implement player-specific random effects
- [ ] Implement population-level priors
- [ ] Perform posterior sampling
- [ ] Conduct convergence diagnostics
- [ ] Perform posterior predictive checks
- [ ] Quantify individual weather sensitivities
- [ ] Evaluate cross-season stability

### Milestone 6 — Deep Learning

- [ ] Implement PyTorch datasets
- [ ] Implement data loaders
- [ ] Develop multilayer perceptron
- [ ] Implement player embeddings
- [ ] Implement pitcher embeddings
- [ ] Implement stadium embeddings
- [ ] Implement training and validation loops
- [ ] Develop physics-guided residual network
- [ ] Compare neural and classical models

### Milestone 7 — Research Evaluation

- [ ] Implement experiment tracking
- [ ] Conduct hyperparameter optimization
- [ ] Perform SHAP interpretability analysis
- [ ] Evaluate probability calibration
- [ ] Quantify predictive uncertainty
- [ ] Conduct temporal generalization experiments
- [ ] Complete reproducibility audit
- [ ] Write research manuscript

### Milestone 8 — Deployment

- [ ] Develop FastAPI prediction endpoints
- [ ] Build Streamlit dashboard
- [ ] Implement interactive trajectory visualization
- [ ] Develop player comparison interface
- [ ] Display weather-adjusted predictions
- [ ] Implement integration tests
- [ ] Complete technical documentation

## Learning Curriculum

| Week | Focus | Primary Libraries |
|---|---|---|
| 1 | Data acquisition | Requests, Pybaseball, Pandas |
| 2 | Data engineering | NumPy, DuckDB, PyArrow, Polars |
| 3 | Numerical physics | NumPy, SciPy, MetPy |
| 4 | Statistical learning | Statsmodels, Scikit-learn, XGBoost |
| 5 | Bayesian inference | PyMC, ArviZ |
| 6 | Deep learning | PyTorch |
| 7 | Research engineering | SHAP, Optuna, MLflow |
| 8 | Deployment | FastAPI, Streamlit, Plotly, Pytest |

The schedule represents an initial learning roadmap rather than
a fixed research deadline.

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

AtmosBall prioritizes methodological rigor over model complexity.

The research will account for:

- Temporal and feature leakage.
- Stadium, pitcher, batter, and season effects.
- Dependence among observations from the same game.
- Differences between indoor and outdoor stadiums.
- Limitations of historical meteorological measurements.
- Parameter uncertainty and small sample sizes.
- Potential confounding variables.
- Model generalization across seasons.
- Distinctions between predictive association and causation.
- Selection effects arising from conditioning on batted balls.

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

The novelty of the proposed player-level and physics-guided
methodologies will be assessed through literature review
and empirical experimentation.

## Expected Deliverables

- Reproducible baseball and meteorological data pipeline
- Unified analytical dataset
- Numerical baseball trajectory simulator
- Classical machine learning benchmark suite
- Hierarchical Bayesian player-sensitivity model
- Physics-guided neural network
- Weather-adjusted player evaluation framework
- Interactive baseball analytics dashboard
- Automated testing suite
- Technical research documentation
- Research manuscript

## Results

Experiments are currently planned. Results will be documented
as each research milestone is completed.

## Project Status

**Early Development**

AtmosBall is an independent research and educational initiative.
Proposed methodologies, hypotheses, and architectures are subject
to revision based on empirical findings.

## Author

**Minha Chung**  
Duke University  
Mathematics & Computer Science

Research interests: machine learning, probability, scientific
computing, statistical modeling, and baseball analytics.

[GitHub](https://github.com/minhachung)

---

*AtmosBall — Understanding baseball through mathematics,
physics, and machine learning.*



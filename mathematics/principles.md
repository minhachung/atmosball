# Introduction and Methodological Framework

## Abstract

Atmospheric conditions are known to affect baseball outcomes on average: warmer, less dense air increases batted-ball carry and home-run frequency. Whether individual players differ in their sensitivity to weather, and why, has received far less rigorous attention. This document sets out the mathematical framework AtmosBall will implement to study that question. We:
- define pitcher-specific weather sensitivity as a random slope on air density in a hierarchical generalized linear model for pitch-level performance, summarised by pitcher, game, and pitch type
- estimate the between-player spread of those slopes as the primary quantity of interest
- model part of that spread as a function of measurable pitch and pitcher traits
- and check the movement response against the physical prediction that spin-induced break is proportional to air density.

Inference is fully Bayesian, using Hamiltonian Monte Carlo. The framework specifies how the computation will be validated (simulation-based calibration, convergence diagnostics, and predictive checks), how the existence of heterogeneity will be tested (posterior inference on the variance component, out-of-sample predictive comparison, and a frequentist machine-learning check), and which flexible causal-machine-learning methods serve as benchmarks. A parallel predictive machine-learning track, based on gradient-boosted trees, tests whether flexible models gain out-of-sample accuracy from weather and whether they recover the same player-level heterogeneity as the hierarchical model. This document describes planned methods only; it contains no empirical results. 

## 1. Introduction

### 1.1 Motivation

The physics connecting weather to baseball is well understood. Aerodynamic drag and the Magnus force acting on a baseball are both proportional to air density, which falls as temperature rises, humidity rises, or pressure falls (Adair 2002; Nathan 2008). Less dense air therefore lets batted balls travel farther and reduces pitch movement. At the league level, these effects are measurable in outcomes: using observations from roughly 100,000 Major League Baseball (MLB) games and 240,000 individual batted balls, Callahan et al. (2023) show that higher temperatures substantially increase home runs, and attribute more than 500 home runs since 2010 to historical warming. Weather is now routinely incorporated into public analytical tools; for example, the park factors published by Baseball Prospectus (2024) are hierarchical generalized additive models that condition on batted-ball characteristics and include temperature as a covariate.

These results describe an *average* effect. Front offices, however, make decisions about *individual* players: which pitcher to start on a cold April night, how to project a player moving from a warm home park to a cold one, or whether a hitter’s poor month reflects skill or circumstance. The question that motivates this project is therefore not whether weather matters on average, but:

> *Do individual players differ in how their performance responds to weather? If so, how large are those differences, which players are most affected, and which player characteristics explain them?*

The primary analysis asks this of starting pitchers' pitches and air density, with whiffs per swing as the outcome. The choice is one of information and of mechanism. A starter throws on the order of 1,500 four-seam fastballs in a season against roughly 700 batters faced, and the first link from weather to the pitch is a known physical law. An earlier version of the design used strikeouts per batter faced and game-time temperature; that model is retained as a secondary outcome. The framework below is written for a generic player $i$ and applies to either.

### 1.2 Why the question is statistically difficult

Answering this question naively, by regressing each player’s game outcomes on game-time temperature, produces estimates that are dominated by noise. Single-game outcomes are highly variable, a starting pitcher makes roughly thirty starts per season, and the weather a player experiences is entangled with schedule (month, park, opponent, time of day). With hundreds of players, some will show large apparent weather effects purely by chance. Ranking players by such estimates would mostly rank luck.

Baseball has a long history as a testbed for the statistical remedy to this problem: borrowing strength across players. Efron and Morris (1975) used early-season batting averages to illustrate that shrinking individual estimates toward a common mean, in the spirit of Stein’s estimator, substantially reduces total estimation error; Morris (1983) placed this in the framework of parametric empirical Bayes. Fully Bayesian hierarchical models extend the idea by estimating the amount of shrinkage from the data and propagating its uncertainty (Gelman et al. 2013; Gelman and Hill 2007), and Jensen, McShane, and Wyner (2009) demonstrate the approach for projecting MLB hitting performance. AtmosBall applies the same principle to a different object: not a player’s average performance, but the *slope* of his performance with respect to weather.

### 1.3 Weather as a source of variation

Weather has a long history as a source of quasi-random variation in empirical economics. As reviewed by Dell, Jones, and Olken (2014), the key property is that, within a given location and season, day-to-day weather fluctuations are plausibly unrelated to many of the factors that would otherwise confound a comparison. AtmosBall adopts this logic: player-specific weather effects are identified from variation in weather *within* player and *within* park and season, after conditioning on the schedule-related factors described in Section 2. Whether this assumption holds is an empirical question that the framework tests rather than assumes (Section 6).

### 1.4 Contributions of the framework

This document specifies:

1.  a hierarchical generalized linear model in which each player’s weather sensitivity is a partially pooled random slope, and the between-player spread of those slopes is the primary estimand (Sections 2–4);

2.  an extension in which part of that spread is explained by player traits, yielding an interpretable decomposition of heterogeneity into explained and unexplained components (Section 3.3);

3.  a computational and validation protocol following modern Bayesian workflow (Sections 5–6);

4.  a set of non-Bayesian causal-machine-learning benchmarks against which the model’s conclusions are checked (Section 7); and

5.  a predictive machine-learning track that measures the out-of-sample value of weather information and compares machine-learned player sensitivities with the hierarchical model’s estimates (Section 8).

## 2. Problem setup and estimands

### 2.1 Data and notation

In the primary analysis the unit of observation is a *pitcher-game-pitch type*: all pitches of one type thrown by one pitcher in one game. Throughout the notation below, the index $i$ then denotes a pitcher's pitch type (for example, one pitcher's slider), and the pair $(i, g)$ one such cell. For secondary outcomes defined per start, such as strikeouts, $i$ is the pitcher and the unit is a *player-game*. Pitch-level data are obtained from Statcast via Baseball Savant (Major League Baseball 2026) and aggregated to these units, retaining the number of pitches and swings in each. The primary analysis uses seasons from 2020 onward, because the tracking system that measures pitch movement changed in that year. Hourly weather at each ballpark’s coordinates is obtained from the Open-Meteo Historical Weather API (Open-Meteo 2026), which draws on reanalysis products including ERA5 (Hersbach et al. 2020). Games played under a closed roof or in a dome are excluded from the primary analysis and retained for a placebo check.

| Symbol                          | Meaning                                                                      |
|:--------------------------------|:-----------------------------------------------------------------------------|
| $i = 1,\dots,J$                 | players                                                                      |
| $g$                             | games; $\text{park}[g]$, $\text{season}[g]$ index the game’s park and season |
| $y_{ig}$                        | outcome for player $i$ in game $g$                                           |
| $E_{ig}$                        | exposure (e.g., swings, pitches, batters faced)                              |
| $\mathbf{w}_g \in \mathbb{R}^p$ | weather variables at game time (primary: centered log air density)           |
| $\mathbf{x}_{ig}$               | other context (opponent quality, month, day/night, handedness)               |
| $\mathbf{z}_i \in \mathbb{R}^q$ | standardized traits (e.g., baseline break, velocity, spin, arm slot, age)    |

Air density $\rho_g$ is computed from temperature, surface pressure, and humidity by the ideal-gas law for moist air. The weather variable is split into a between-park part, the park's mean log density minus the league mean, and a within-park part, the game's log density minus its park's mean. Each receives its own league-wide slope; the player deviation $b_i$ is shared between them. The two slopes should agree if the effect is aerodynamic, which gives a check on park-specific measurement and confounding.

### 2.2 Estimands

Let $\boldsymbol\beta$ denote the league-wide association between weather and performance, and $\mathbf{b}_i$ player $i$’s deviation from it, so that player $i$’s weather slope is $\boldsymbol\beta + \mathbf{b}_i$. The quantities of interest are:

1.  **Existence and size of heterogeneity:** the between-player covariance of the $\mathbf{b}_i$, $\Sigma_b$ (with one weather variable, the scalar $\tau^2$).

2.  **Individual sensitivities:** the posterior distribution of each $\mathbf{b}_i$, summarized by intervals and by $\Pr(b_i > 0 \mid y)$ rather than by point-estimate rankings.

3.  **Explanation:** the coefficients $\Gamma$ relating traits to sensitivity, and the share of between-player variance in sensitivity explained by traits, $R^2_{\text{traits}}$.

4.  **Stability and predictive value:** whether player-specific sensitivities estimated on earlier seasons improve prediction on later seasons relative to a model with a single league-wide weather effect.

### 2.3 Identifying assumption

The $\mathbf{b}_i$ are interpreted as weather *effects* only under the assumption that, conditional on park, season, month, opponent, and the other covariates in $\mathbf{x}_{ig}$, variation in game-time weather within a player is unrelated to other determinants of that player’s performance. Absent supporting evidence for this assumption, estimates are reported as conditional associations.

## 3. The hierarchical model

### 3.1 Likelihood

The primary outcome, whiffs $y_{ig}$ out of $E_{ig}$ swings, uses a binomial likelihood with a logit link,

```math
y_{ig} \sim \text{Binomial}\big(E_{ig},\, \text{logit}^{-1}(\eta_{ig})\big),
```

widened to a beta-binomial if posterior predictive checks show game-to-game variation beyond binomial. Average movement, velocity, and spin over $E_{ig}$ pitches use the normal likelihood given at the end of this section.

For count outcomes such as strikeouts, we use a negative binomial likelihood with a log link and an exposure offset (Cameron and Trivedi 2013):

```math
y_{ig} \sim \text{NegBinomial}\big(\mu_{ig},\,\phi\big),\qquad \log \mu_{ig} = \log E_{ig} + \eta_{ig}, \qquad (1)
```

with $\mathbb{E}[y_{ig}] = \mu_{ig}$ and $\mathrm{Var}(y_{ig}) = \mu_{ig} + \mu_{ig}^2/\phi$. The negative binomial arises as a Poisson distribution whose rate is multiplied by a Gamma-distributed factor with mean one and variance $1/\phi$, capturing game-to-game volatility beyond Poisson variation. Under the log link, coefficients are interpreted as approximate proportional changes in the rate per unit of the (standardized) covariate. For rate outcomes averaged over $E_{ig}$ events, we use $y_{ig} \sim \mathcal{N}\big(\eta_{ig},\, \sigma^2/E_{ig}\big)$.

### 3.2 Linear predictor

```math
\eta_{ig} = \alpha + \alpha_i + \gamma_{\text{park}[g]} + \delta_{\text{season}[g]} + \mathbf{x}_{ig}^\top\boldsymbol\theta + \mathbf{w}_g^\top\big(\boldsymbol\beta + \mathbf{b}_i\big). \qquad (2)
```

In the primary analysis every term is specific to the pitch type, and the baseline $\alpha_i$ is replaced by a pitcher-pitch-season baseline partially pooled toward the pitcher's career level for that pitch. Here $\alpha_i \sim \mathcal{N}(0,\sigma_\alpha^2)$ is player $i$’s baseline performance, $\gamma$ and $\delta$ are park and season effects with zero-mean priors, and $\boldsymbol\theta$ collects other context effects. Zero-mean priors on grouped effects resolve the non-identifiability between $\alpha$ and the $\alpha_i$, and between $\boldsymbol\beta$ and the $\mathbf{b}_i$, so that $\boldsymbol\beta$ is the league-wide effect and $\mathbf{b}_i$ is strictly a deviation from it.

### 3.3 Player-level model

In the baseline specification with a single weather variable,

```math
b_i \sim \mathcal{N}(0,\tau^2). \qquad (3)
```

In the extended specification, player traits shift the mean sensitivity:

```math
\mathbf{b}_i = \Gamma\mathbf{z}_i + \mathbf{u}_i,\qquad \mathbf{u}_i\sim\mathcal{N}(\mathbf{0},\Sigma_u), \qquad (4)
```

so that $\mathrm{Var}(\mathbf{b}_i) = \Gamma\Sigma_z\Gamma^\top + \Sigma_u$, where $\Sigma_z$ is the covariance of traits across players. For a single weather variable with trait coefficient vector $\boldsymbol\gamma$, the share of heterogeneity explained by traits is

```math
R^2_{\text{traits}} = \frac{\boldsymbol\gamma^\top\Sigma_z\boldsymbol\gamma}{\boldsymbol\gamma^\top\Sigma_z\boldsymbol\gamma + \tau_u^2},
```

which inherits a full posterior distribution from $\boldsymbol\gamma$ and $\tau_u$. **Physical benchmark.** When $y_{ig}$ is average induced break in inches and the game's spin and velocity are among the covariates, the Magnus force being proportional to air density implies that the slope on log density equals the pitch's own baseline break $m_i$. With $m_i$ (unstandardized) as a trait, the prediction is a coefficient of one on $m_i$, a league-wide slope of zero, and $\tau_u$ near zero. This is checked before any outcome model is interpreted.

Estimating $\Gamma$ inside the model, rather than regressing posterior means of $b_i$ on traits after the fact, propagates the uncertainty in each $b_i$ and avoids double-counting shrinkage.

### 3.4 Multiple weather variables

With $p>1$ weather variables, the covariance of player deviations is decomposed into scales and a correlation matrix,

```math
\Sigma_u = \mathrm{diag}(\boldsymbol\tau)\,\Omega\,\mathrm{diag}(\boldsymbol\tau),\qquad \Omega\sim\text{LKJ}(\nu),
```

using the LKJ distribution on correlation matrices (Lewandowski, Kurowicka, and Joe 2009), whose density is proportional to $\det(\Omega)^{\nu-1}$. Because temperature, humidity, and pressure covary across games, the primary analysis combines them into air density and fits that single variable; additional variables are added only when their effects are separately identified.

### 3.5 Nonlinear weather effects (extension)

The linear term $\mathbf{w}_g^\top\mathbf{b}_i$ may be replaced by a smooth function $f_i(T_g)$ of temperature, with each $f_i$ decomposed into a shared curve plus a partially pooled player-specific deviation. Gaussian-process priors on these functions are made computationally feasible by the Hilbert-space basis-function approximation of Riutort-Mayol et al. (2023), which represents a stationary Gaussian process with a small number of fixed basis functions and is available in PyMC.

### 3.6 Priors

Priors on the variance components are chosen so that the model is free to conclude that heterogeneity is absent. Following Gelman (2006) and the penalized-complexity principle of Simpson et al. (2017), the standard deviations $\tau$, $\sigma_\alpha$, and the park and season scales receive half-normal priors with scales set by prior predictive simulation (Section 6); priors that place little mass near zero, such as inverse-gamma priors with small parameters, are avoided because they can manufacture heterogeneity. As an alternative, the R2D2M2 prior of Aguilar and Bürkner (2023), which generalizes the R2-D2 prior of Y. D. Zhang et al. (2022) to multilevel models, places a single prior on the model’s explained variance and distributes it among components. This makes the share of variance attributable to player-specific weather effects an explicit model quantity.

## 4. Partial pooling

The behavior of the model is clarified by the normal–normal special case (Gelman et al. 2013). Suppose player $i$’s data provide an unbiased estimate $\hat b_i$ of $b_i$ with sampling variance $s_i^2$, and $b_i\sim\mathcal{N}(0,\tau^2)$. Then

```math
b_i \mid \hat b_i \sim \mathcal{N}\big(w_i\hat b_i,\; w_i s_i^2\big),\qquad w_i = \frac{\tau^2}{\tau^2 + s_i^2}\in(0,1). \qquad (5)
```

Each player’s estimate is shrunk toward the league mean by a reliability weight $w_i$. For a linear weather effect, $s_i^2 \approx \sigma^2/(n_i\,\widehat{\mathrm{Var}}_i(\mathbf{w}))$, where $n_i$ is the number of games and $\widehat{\mathrm{Var}}_i(\mathbf{w})$ is the variance of weather across player $i$’s games, so that

```math
w_i = \frac{n_i \widehat{\mathrm{Var}}_i(\mathbf{w})}{n_i \widehat{\mathrm{Var}}_i(\mathbf{w}) + k},\qquad k = \frac{\sigma^2}{\tau^2}.
```

Two consequences guide interpretation. First, the information about a player’s weather sensitivity depends not only on how many games he has played but on how much the weather varied across them; players with stable home climates, or who play mostly under roofs, are weakly identified. Second, conditioning on month or park-month effects reduces $\widehat{\mathrm{Var}}_i(\mathbf{w})$ to within-month variation, so stronger control of schedule confounding is purchased at the cost of more shrinkage.

Integrating out $b_i$ gives the marginal distribution $\hat b_i\sim\mathcal{N}(0,\tau^2+s_i^2)$: the observed spread of raw estimates equals true heterogeneity plus noise. This is the mechanism by which the data inform $\tau$, and the reason a posterior for $\tau$ concentrated near zero is the correct conclusion when raw estimates are no more dispersed than noise alone predicts.

## 5. Computation

The model is implemented in PyMC (Abril-Pla et al. 2023) and fit with the No-U-Turn Sampler (Hoffman and Gelman 2014), an adaptive form of Hamiltonian Monte Carlo. Hierarchical models with weakly identified variance components produce funnel-shaped posteriors in which the scale of $b_i$ depends strongly on $\tau$, which impedes Hamiltonian Monte Carlo (Betancourt and Girolami 2015). We therefore use the non-centered parameterization (Papaspiliopoulos, Roberts, and Sköld 2007),

```math
b_i = \tau\,\xi_i,\qquad \xi_i\sim\mathcal{N}(0,1),
```

which is equivalent in distribution to Equation (3) but decouples the sampled variables. In the multivariate case, $\mathbf{b}_i = \mathrm{diag}(\boldsymbol\tau)L_\Omega\boldsymbol\xi_i$, where $L_\Omega$ is the Cholesky factor of $\Omega$.

Convergence is assessed with the rank-normalized $\widehat R$ and effective sample sizes of Vehtari et al. (2021), together with the absence of divergent transitions, computed with ArviZ (Kumar et al. 2019). During model development, Pathfinder (L. Zhang et al. 2022), a quasi-Newton variational method, is used for fast approximate fits and to initialize the sampler. Final results are based on full MCMC.

## 6. Validation and model checking

Model development follows the Bayesian workflow of Gelman et al. (2020):

1.  **Prior predictive checks.** Simulate outcomes from the priors alone and confirm they span plausible ranges of performance and weather effects (Gabry et al. 2019).

2.  **Simulation-based calibration (SBC).** Repeatedly draw parameters from the prior, simulate data, fit the model, and verify that the rank of each true parameter within its posterior draws is uniformly distributed (Talts et al. 2018). Following Modrák et al. (2023), data-dependent test quantities such as the joint log-likelihood are included, which allows SBC to detect failures that parameter-only checks miss, including posteriors that fail to move away from the prior. Recovery of a planted $\tau>0$ and of $\tau=0$ is checked explicitly.

3.  **Posterior predictive checks.** Compare replicated data with observed data on the distribution of outcomes, game-to-game dispersion, and the relationship between outcomes and weather (Gabry et al. 2019).

4.  **Predictive comparison.** Compare the hierarchical model with a restricted model in which $\tau=0$, using the expected log predictive density estimated by Pareto-smoothed importance-sampling leave-one-out cross-validation (Vehtari, Gelman, and Gabry 2017). Because leave-one-game-out validation mixes past and future observations within a player, the primary comparison for estimand (E4) is chronological: fit on earlier seasons, evaluate on later seasons, with the most recent complete season held out until the specification is frozen.

5.  **Placebo test.** Fit the model to games played under a closed roof, using outdoor weather. Since indoor play is shielded from outdoor conditions, both $\boldsymbol\beta$ and $\tau$ should be indistinguishable from zero; departures indicate schedule confounding or coding errors.

6.  **Season-to-season stability.** Compare player-level sensitivity posteriors estimated on disjoint sets of seasons.

## 7. Benchmarks and complementary methods

To guard against conclusions that depend on the parametric form of the hierarchical model, results are compared with methods for heterogeneous treatment effects from the causal-machine-learning literature. Most of these methods are designed for a binary treatment, so weather is dichotomized for these comparisons (for example, games in the top versus bottom tercile of within-park-month temperature).

- **Causal forests** (Wager and Athey 2018) estimate conditional average treatment effects as a flexible function of player traits, with asymptotically valid confidence intervals.

- **Bayesian causal forests** (Hahn, Murray, and Carvalho 2020) model heterogeneous effects with Bayesian additive regression trees, regularizing effect heterogeneity separately from the prognostic function so that estimates can shrink toward homogeneity, and are designed for small, heterogeneous effects under confounding.

- **The DR-learner** (Kennedy 2023) is a two-stage doubly robust estimator of conditional average treatment effects with model-agnostic error guarantees.

- **Generic machine-learning inference** (Chernozhukov et al. 2025) provides a frequentist test of whether *any* of the above methods’ predicted effects capture real heterogeneity, via the best linear predictor of the effect given the machine-learning proxy and sorted group average effects, using repeated sample splitting. Since this method was developed for randomized experiments, its application here relies on the within-park, within-month identifying assumption stated in Section 2.

Agreement between the hierarchical model and these benchmarks on whether heterogeneity exists, and on which traits predict it, strengthens the conclusions; disagreement is reported and investigated.

## 8. Predictive machine-learning track

The hierarchical model imposes a structure chosen in advance: linear (or smooth) weather effects, additive controls, and Gaussian player deviations. A parallel predictive track asks whether a flexible model that imposes almost no structure reaches the same conclusions. It addresses two questions: (Q1) does weather information improve out-of-sample prediction of game-level performance, and (Q2) does a flexible model recover the same player-level heterogeneity?

### 8.1 Model

We use gradient-boosted decision trees (Friedman 2001), implemented in LightGBM (Ke et al. 2017). A boosted model is an additive ensemble of $`M`$ regression trees,

```math
F(\mathbf{v}) = \sum_{m=1}^{M} \nu \, h_m(\mathbf{v}),
```

where each tree $`h_m`$ is fit to the negative gradient of the loss at the current prediction and $`\nu`$ is a learning rate. The input $`\mathbf{v}_{ig}`$ contains the same information available to the hierarchical model: context $`\mathbf{x}_{ig}`$, park and season, player traits $`\mathbf{z}_i`$, a player identifier, and (in the weather-aware version) $`\mathbf{w}_g`$. For count outcomes the model uses a Poisson objective on the log scale with $`\log E_{ig}`$ supplied as a fixed offset (initial score), so that

```math
\hat{\mu}_{ig} = E_{ig} \, \exp\{F(\mathbf{v}_{ig})\}
```

mirrors Equation (1). A negative binomial dispersion parameter is then estimated on the training data by maximum likelihood with $`\hat{\mu}_{ig}`$ held fixed, giving a full predictive distribution comparable with the hierarchical model's.

Hyperparameters (number of trees, learning rate, tree depth, minimum leaf size, regularization) are tuned with Optuna (Akiba et al. 2019) using the validation season only, under the same chronological splits as Section 6. No hyperparameter is chosen using the held-out test season.

### 8.2 Q1: the predictive value of weather

Two otherwise identical models are trained: $`F_{\mathrm{base}}`$ without weather features and $`F_{\mathrm{wx}}`$ with them. Predictive performance on held-out seasons is measured with the logarithmic score, a strictly proper scoring rule (Gneiting and Raftery 2007), and with Poisson deviance and calibration curves. The quantity of interest is the improvement

```math
\Delta = \frac{1}{n} \sum_{(i,g) \in \mathrm{test}} \Big[ \log p_{\mathrm{wx}}(y_{ig}) - \log p_{\mathrm{base}}(y_{ig}) \Big],
```

with a confidence interval from a bootstrap that resamples whole games, respecting within-game dependence. The same comparison is made between the hierarchical model with and without player-specific weather slopes, and between the hierarchical model and $`F_{\mathrm{wx}}`$, so that all models are ranked on a common scale.

### 8.3 Q2: machine-learned player sensitivities

A tree ensemble has no parameter $`b_i`$, but a player-level weather sensitivity can be read from it by finite differences. For each test-set player-game, perturb temperature by $`\pm\delta`$ (in standardized units) and average the change in the predicted log rate over that player's games:

```math
\hat{s}_i^{\mathrm{ML}} = \frac{1}{n_i} \sum_{g} \frac{\log \hat{\mu}_{ig}(T_g + \delta) - \log \hat{\mu}_{ig}(T_g - \delta)}{2\delta}.
```

This is on the same scale as $`\beta + b_i`$ in the hierarchical model. Two comparisons follow:

**Agreement on individuals.** The rank correlation between $`\hat{s}_i^{\mathrm{ML}}`$ and the posterior means of $`\beta + b_i`$, with a bootstrap interval. Because $`\hat{s}_i^{\mathrm{ML}}`$ is not shrunk, disagreement concentrated among low-sample players is expected; disagreement among high-sample players is informative.

**Agreement on drivers.** SHAP interaction values for tree ensembles (Lundberg and Lee 2017; Lundberg et al. 2020) decompose each prediction into contributions from individual features and from pairs of features. The interaction between temperature and each player trait is compared with the trait coefficients $`\Gamma`$ of Equation (4). Because weather variables are correlated with each other and with month, global effect curves are summarized with accumulated local effects (Apley and Zhu 2020), which remain valid under correlated features, rather than with partial dependence plots.

Finally, $`\hat{s}_i^{\mathrm{ML}}`$ (or its trait-level counterpart) serves as the machine-learning proxy in the generic inference procedure of Chernozhukov et al. (2025) (Section 7), which tests whether the heterogeneity the boosted model predicts is present in held-out data.

### 8.4 Interpretation

The two tracks answer the same question with opposite philosophies: the hierarchical model is structured, pooled, and uncertainty-aware; the boosted model is flexible, unpooled, and judged by prediction. Agreement between them is strong evidence that the heterogeneity (or its absence) is not an artifact of either approach. Disagreement indicates either that the hierarchical model's structure is too restrictive, which would motivate the nonlinear extension, or that the boosted model is fitting noise in small player samples. Neither model's player-level sensitivities are interpreted causally beyond the identifying assumption of Section 2.

## 9. Limitations

Gridded reanalysis weather approximates, but does not equal, conditions inside a stadium. Day-to-day variation in air density at a single park is only a few percent, so effects on pitch results may be small outside parks at altitude. Pitch tracking can differ between parks, which the park effects and the within-park slope are intended to guard against. Pitchers also change effort and pitch selection with conditions, so movement is separated from behavior only to the extent that measured spin and velocity capture it. Game-level outcomes are noisy, so player-level estimates will often be weakly informative even with partial pooling. Rule changes, ball changes, and tracking-system changes across seasons may alter the relationship between weather and outcomes. Finally, the $`b_i`$ are associations conditional on the included covariates; their causal interpretation rests on the identifying assumption above.

## 10. Implementation summary

| **Component**                                    | **Implementation**                        | **Key references**                                                                                    |
|:-------------------------------------------------|:------------------------------------------|:------------------------------------------------------------------------------------------------------|
| Binomial GLMM with random slopes (primary)       | PyMC                                      | Gelman and Hill (2007)                                                                                |
| Negative binomial GLMM (secondary, strikeouts)   | PyMC                                      | Cameron and Trivedi (2013); Gelman and Hill (2007)                                                    |
| Variance-component priors                        | PyMC (half-normal; R2D2M2 as alternative) | Gelman (2006); Simpson et al. (2017); Aguilar and Bürkner (2023)                                      |
| Non-centered parameterization                    | PyMC                                      | Papaspiliopoulos, Roberts, and Sköld (2007); Betancourt and Girolami (2015)                           |
| Trait-level regression and $R^2_{\text{traits}}$ | PyMC                                      | Gelman et al. (2013)                                                                                  |
| Correlated multi-weather slopes                  | PyMC (`LKJCholeskyCov`)                   | Lewandowski, Kurowicka, and Joe (2009)                                                                |
| Nonlinear weather curves                         | PyMC (`HSGP`)                             | Riutort-Mayol et al. (2023)                                                                           |
| Sampling and diagnostics                         | PyMC NUTS; ArviZ                          | Hoffman and Gelman (2014); Vehtari et al. (2021)                                                      |
| Fast approximate fitting                         | Pathfinder                                | L. Zhang et al. (2022)                                                                                |
| Simulation-based calibration                     | custom loop with ArviZ                    | Talts et al. (2018); Modrák et al. (2023)                                                             |
| Predictive comparison                            | ArviZ (`loo`, `compare`)                  | Vehtari, Gelman, and Gabry (2017)                                                                     |
| Heterogeneity benchmarks                         | EconML; BART-based packages               | Wager and Athey (2018); Hahn, Murray, and Carvalho (2020); Kennedy (2023); Chernozhukov et al. (2025) |
| Gradient-boosted predictive model                | LightGBM; Optuna                          | Friedman (2001); Ke et al. (2017); Akiba et al. (2019)                                                |
| Predictive scoring                               | log score; game-level bootstrap           | Gneiting and Raftery (2007)                                                                           |
| Interpretation of the ML model                   | SHAP; ALE                                 | Lundberg et al. (2020); Apley and Zhu (2020)                                                          |

## References

- Abril-Pla, Oriol, Virgile Andreani, Colin Carroll, Larry Dong, Christopher J. Fonnesbeck, Maxim Kochurov, Ravin Kumar, et al. 2023. “PyMC: A Modern, and Comprehensive Probabilistic Programming Framework in Python.” *PeerJ Computer Science* 9: e1516.

- Adair, Robert K. 2002. *The Physics of Baseball*. 3rd ed. New York: HarperCollins.

- Aguilar, Javier Enrique, and Paul-Christian Bürkner. 2023. “Intuitive Joint Priors for Bayesian Linear Multilevel Models: The R2D2M2 Prior.” *Electronic Journal of Statistics* 17 (1): 1711–67. <https://doi.org/10.1214/23-EJS2136>.

- Akiba, Takuya, Shotaro Sano, Toshihiko Yanase, Takeru Ohta, and Masanori Koyama. 2019. “Optuna: A Next-Generation Hyperparameter Optimization Framework.” In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623–31.

- Apley, Daniel W., and Jingyu Zhu. 2020. “Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models.” *Journal of the Royal Statistical Society: Series B* 82 (4): 1059–86.

- Baseball Prospectus. 2024. “An Updated System of Park Factors and Volatility.” <https://www.baseballprospectus.com/news/article/64534/an-updated-system-of-park-factors-and-volatility/>.

- Betancourt, Michael, and Mark Girolami. 2015. “Hamiltonian Monte Carlo for Hierarchical Models.” In *Current Trends in Bayesian Methodology with Applications*, edited by Satyanshu K. Upadhyay, Umesh Singh, Dipak K. Dey, and Appaia Loganathan, 79–101. CRC Press.

- Callahan, Christopher W., Nathaniel J. Dominy, Jeremy M. DeSilva, and Justin S. Mankin. 2023. “Global Warming, Home Runs, and the Future of America’s Pastime.” *Bulletin of the American Meteorological Society* 104 (5). <https://doi.org/10.1175/BAMS-D-22-0235.1>.

- Cameron, A. Colin, and Pravin K. Trivedi. 2013. *Regression Analysis of Count Data*. 2nd ed. Cambridge: Cambridge University Press.

- Chernozhukov, Victor, Mert Demirer, Esther Duflo, and Iván Fernández-Val. 2025. “Fisher–Schultz Lecture: Generic Machine Learning Inference on Heterogeneous Treatment Effects in Randomized Experiments, with an Application to Immunization in India.” *Econometrica* 93 (4): 1121–64.

- Dell, Melissa, Benjamin F. Jones, and Benjamin A. Olken. 2014. “What Do We Learn from the Weather? The New Climate-Economy Literature.” *Journal of Economic Literature* 52 (3): 740–98.

- Efron, Bradley, and Carl Morris. 1975. “Data Analysis Using Stein’s Estimator and Its Generalizations.” *Journal of the American Statistical Association* 70 (350): 311–19.

- Friedman, Jerome H. 2001. “Greedy Function Approximation: A Gradient Boosting Machine.” *The Annals of Statistics* 29 (5): 1189–1232.

- Gabry, Jonah, Daniel Simpson, Aki Vehtari, Michael Betancourt, and Andrew Gelman. 2019. “Visualization in Bayesian Workflow.” *Journal of the Royal Statistical Society: Series A* 182 (2): 389–402.

- Gelman, Andrew. 2006. “Prior Distributions for Variance Parameters in Hierarchical Models.” *Bayesian Analysis* 1 (3): 515–34.

- Gelman, Andrew, John B. Carlin, Hal S. Stern, David B. Dunson, Aki Vehtari, and Donald B. Rubin. 2013. *Bayesian Data Analysis*. 3rd ed. Boca Raton, FL: CRC Press.

- Gelman, Andrew, and Jennifer Hill. 2007. *Data Analysis Using Regression and Multilevel/Hierarchical Models*. Cambridge: Cambridge University Press.

- Gelman, Andrew, Aki Vehtari, Daniel Simpson, Charles C. Margossian, Bob Carpenter, Yuling Yao, Lauren Kennedy, Jonah Gabry, Paul-Christian Bürkner, and Martin Modrák. 2020. “Bayesian Workflow.” *arXiv Preprint arXiv:2011.01808*.

- Gneiting, Tilmann, and Adrian E. Raftery. 2007. “Strictly Proper Scoring Rules, Prediction, and Estimation.” *Journal of the American Statistical Association* 102 (477): 359–78.

- Hahn, P. Richard, Jared S. Murray, and Carlos M. Carvalho. 2020. “Bayesian Regression Tree Models for Causal Inference: Regularization, Confounding, and Heterogeneous Effects.” *Bayesian Analysis* 15 (3): 965–1056. <https://doi.org/10.1214/19-BA1195>.

- Hersbach, Hans et al. 2020. “The ERA5 Global Reanalysis.” *Quarterly Journal of the Royal Meteorological Society* 146 (730): 1999–2049.

- Hoffman, Matthew D., and Andrew Gelman. 2014. “The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo.” *Journal of Machine Learning Research* 15: 1593–623.

- Jensen, Shane T., Blakeley B. McShane, and Abraham J. Wyner. 2009. “Hierarchical Bayesian Modeling of Hitting Performance in Baseball.” *Bayesian Analysis* 4 (4): 631–52. <https://doi.org/10.1214/09-BA424>.

- Ke, Guolin, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, and Tie-Yan Liu. 2017. “LightGBM: A Highly Efficient Gradient Boosting Decision Tree.” In *Advances in Neural Information Processing Systems*. Vol. 30.

- Kennedy, Edward H. 2023. “Towards Optimal Doubly Robust Estimation of Heterogeneous Causal Effects.” *Electronic Journal of Statistics* 17 (2): 3008–49. <https://doi.org/10.1214/23-EJS2157>.

- Kumar, Ravin, Colin Carroll, Ari Hartikainen, and Osvaldo Martin. 2019. “ArviZ: A Unified Library for Exploratory Analysis of Bayesian Models in Python.” *Journal of Open Source Software* 4 (33): 1143.

- Lewandowski, Daniel, Dorota Kurowicka, and Harry Joe. 2009. “Generating Random Correlation Matrices Based on Vines and Extended Onion Method.” *Journal of Multivariate Analysis* 100 (9): 1989–2001.

- Lundberg, Scott M., Gabriel Erion, Hugh Chen, Alex DeGrave, Jordan M. Prutkin, Bala Nair, Ronit Katz, Jonathan Himmelfarb, Nisha Bansal, and Su-In Lee. 2020. “From Local Explanations to Global Understanding with Explainable AI for Trees.” *Nature Machine Intelligence* 2 (1): 56–67.

- Lundberg, Scott M., and Su-In Lee. 2017. “A Unified Approach to Interpreting Model Predictions.” In *Advances in Neural Information Processing Systems*. Vol. 30.

- Major League Baseball. 2026. “Baseball Savant: Statcast Search.” <https://baseballsavant.mlb.com/statcast_search>.

- Modrák, Martin, Angie H. Moon, Shinyoung Kim, Paul Bürkner, Niko Huurre, Kateřina Faltejsková, Andrew Gelman, and Aki Vehtari. 2023. “Simulation-Based Calibration Checking for Bayesian Computation: The Choice of Test Quantities Shapes Sensitivity.” *Bayesian Analysis*. <https://doi.org/10.1214/23-BA1404>.

- Morris, Carl N. 1983. “Parametric Empirical Bayes Inference: Theory and Applications.” *Journal of the American Statistical Association* 78 (381): 47–55.

- Nathan, Alan M. 2008. “The Effect of Spin on the Flight of a Baseball.” *American Journal of Physics* 76 (2): 119–24.

- Open-Meteo. 2026. “Historical Weather API.” <https://open-meteo.com/en/docs/historical-weather-api>.

- Papaspiliopoulos, Omiros, Gareth O. Roberts, and Martin Sköld. 2007. “A General Framework for the Parametrization of Hierarchical Models.” *Statistical Science* 22 (1): 59–73.

- Riutort-Mayol, Gabriel, Paul-Christian Bürkner, Michael R. Andersen, Arno Solin, and Aki Vehtari. 2023. “Practical Hilbert Space Approximate Bayesian Gaussian Processes for Probabilistic Programming.” *Statistics and Computing* 33 (1).

- Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A Principled, Practical Approach to Constructing Priors.” *Statistical Science* 32 (1): 1–28.

- Talts, Sean, Michael Betancourt, Daniel Simpson, Aki Vehtari, and Andrew Gelman. 2018. “Validating Bayesian Inference Algorithms with Simulation-Based Calibration.” *arXiv Preprint arXiv:1804.06788*.

- Vehtari, Aki, Andrew Gelman, and Jonah Gabry. 2017. “Practical Bayesian Model Evaluation Using Leave-One-Out Cross-Validation and WAIC.” *Statistics and Computing* 27 (5): 1413–32.

- Vehtari, Aki, Andrew Gelman, Daniel Simpson, Bob Carpenter, and Paul-Christian Bürkner. 2021. “Rank-Normalization, Folding, and Localization: An Improved $\widehat{R}$ for Assessing Convergence of MCMC.” *Bayesian Analysis* 16 (2): 667–718.

- Wager, Stefan, and Susan Athey. 2018. “Estimation and Inference of Heterogeneous Treatment Effects Using Random Forests.” *Journal of the American Statistical Association* 113 (523): 1228–42.

- Zhang, Lu, Bob Carpenter, Andrew Gelman, and Aki Vehtari. 2022. “Pathfinder: Parallel Quasi-Newton Variational Inference.” *Journal of Machine Learning Research* 23 (306): 1–49.

- Zhang, Yan Dora, Brian P. Naughton, Howard D. Bondell, and Brian J. Reich. 2022. “Bayesian Regression Using a Prior on the Model Fit: The R2-D2 Shrinkage Prior.” *Journal of the American Statistical Association* 117 (538): 862–74.

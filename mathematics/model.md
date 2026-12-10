# Part II: Building blocks of the model

> **Note on outcomes.** The primary analysis now models whiffs per swing with a binomial likelihood and average pitch movement with a normal likelihood (see the framework document, Section 3.1). Strikeouts per batter faced are a secondary outcome. Idea 5 below still applies to that model, and the worked examples in this part use strikeouts and temperature because the arithmetic is easiest to follow there. The ideas carry over unchanged with air density as the weather variable.

## Idea 5: The negative binomial, and GLMs

**The question.** Strikeouts in a start are counts. Why the negative binomial, and why the log link?

**Step 1: the Poisson and its flaw.** $Y \sim \text{Poisson}(\mu)$ has $P(Y = y) = e^{-\mu}\mu^y/y!$, with $\mathbb{E}Y = \mathrm{Var}\,Y = \mu$. Real starts vary more than that.

**Step 2: add a random "day quality."** Let $G \sim \text{Gamma}(\phi, \phi)$, with density $\frac{\phi^\phi}{\Gamma(\phi)} g^{\phi-1}e^{-\phi g}$, mean 1 and variance $1/\phi$. Given $G$, let $Y \mid G \sim \text{Poisson}(\mu G)$.

**Step 3: integrate $G$ out exactly.**

```math
P(Y=y) = \int_0^\infty \frac{e^{-\mu g}(\mu g)^y}{y!}\cdot\frac{\phi^\phi g^{\phi-1}e^{-\phi g}}{\Gamma(\phi)}\,dg = \frac{\mu^y \phi^\phi}{y!\,\Gamma(\phi)}\int_0^\infty g^{y+\phi-1}e^{-(\mu+\phi)g}\,dg .
```

The integral is a Gamma integral, $\int_0^\infty g^{a-1}e^{-bg}\,dg = \Gamma(a)/b^a$, so

```math
P(Y = y) = \frac{\Gamma(y+\phi)}{y!\,\Gamma(\phi)}\left(\frac{\phi}{\mu+\phi}\right)^{\phi}\left(\frac{\mu}{\mu+\phi}\right)^{y}.
```

That's the negative binomial.

**Step 4: mean and variance (law of total expectation and variance).**

```math
\mathbb{E}Y = \mathbb{E}[\mathbb{E}(Y\mid G)] = \mathbb{E}[\mu G] = \mu,
```

```math
\mathrm{Var}\,Y = \mathbb{E}[\mathrm{Var}(Y\mid G)] + \mathrm{Var}(\mathbb{E}[Y \mid G]) = \mathbb{E}[\mu G] + \mathrm{Var}(\mu G) = \mu + \frac{\mu^2}{\phi}.
```

> **In plain words:** Poisson randomness plus day-to-day volatility. As $\phi \to \infty$ the volatility vanishes and you're back to Poisson.

**Step 5: why the log link (GLMs).** Rewrite the Poisson pmf as

```math
P(Y = y) = \exp\big(y\log\mu - \mu - \log y!\big).
```

This is **exponential-family form**, and the quantity multiplying $y$, here $\log\mu$, is the **natural parameter**. Setting the natural parameter equal to the linear predictor, $\log\mu = \eta = \mathbf{x}^\top\boldsymbol\beta$, is the **canonical link**. It has a big payoff. The log-likelihood

```math
\ell(\boldsymbol\beta) = \sum_i\big[y_i\,\mathbf{x}_i^\top\boldsymbol\beta - e^{\mathbf{x}_i^\top\boldsymbol\beta}\big] + \text{const}
```

has Hessian

```math
\nabla^2\ell = -\sum_i \mu_i\, \mathbf{x}_i\mathbf{x}_i^\top ,
```

which is negative semidefinite (since $\mathbf{v}^\top(\mathbf{x}\mathbf{x}^\top)\mathbf{v} = (\mathbf{x}^\top\mathbf{v})^2 \ge 0$). So the log-likelihood is **concave**: one peak, no local traps. The negated Hessian is the **Fisher information**, $I(\boldsymbol\beta) = \sum_i \mu_i\mathbf{x}_i\mathbf{x}_i^\top$.

**Step 6: the exposure offset.** With batters faced $E_i$: $\log\mu_i = \log E_i + \eta_i$. The term $\log E_i$ has coefficient fixed at 1, so $e^{\eta_i}$ is a **rate per batter**, and coefficients are approximately percentage changes ($e^{0.05} \approx 1.05$).

**Worked example.** A pitcher averages $\mu = 6$ strikeouts with $\phi = 4$. Poisson variance would be 6; negative binomial variance is $6 + 36/4 = 15$. The standard deviation goes from 2.4 to 3.9 strikeouts. That's the gap between "consistent" and "realistic".

**Why AtmosBall cares.** This is Equation 1 in the framework. With a Poisson likelihood, you'd understate game-to-game noise and overstate how much you know about each player's weather slope.

**Try it yourself.** Show that the negative binomial's variance-to-mean ratio is $1 + \mu/\phi$. For a pitcher averaging 8 strikeouts with $\phi = 8$, what is it? (Answer: 2.)

---

## Idea 6: The Frisch–Waugh–Lovell theorem, and the cost of controls

**The question.** In the framework, controlling for month means you only learn from *within-month* weather variation. Why exactly, and what does it cost?

**Setup.** A linear model with controls $X$ (month dummies, park, …) and one weather variable $\mathbf{w}$:

```math
\mathbf{y} = X\boldsymbol\gamma + \mathbf{w}\beta + \boldsymbol\varepsilon .
```

Define the **residual-maker** matrix $M = I - X(X^\top X)^{-1}X^\top$. Multiplying any vector by $M$ gives the residuals from regressing that vector on $X$. Key facts: $MX = 0$, $M^\top = M$, and $MM = M$.

**Theorem (FWL).** The least-squares coefficient on $\mathbf{w}$ equals the slope from regressing residualized $\mathbf{y}$ on residualized $\mathbf{w}$:

```math
\hat\beta = \frac{\tilde{\mathbf{w}}^\top\tilde{\mathbf{y}}}{\tilde{\mathbf{w}}^\top\tilde{\mathbf{w}}}, \qquad \tilde{\mathbf{w}} = M\mathbf{w},\;\; \tilde{\mathbf{y}} = M\mathbf{y}.
```

**Proof.** Fitted least squares gives $\mathbf{y} = X\hat{\boldsymbol\gamma} + \mathbf{w}\hat\beta + \mathbf{e}$, where the residual $\mathbf{e}$ is orthogonal to both $X$ and $\mathbf{w}$. Multiply by $M$:

```math
M\mathbf{y} = \underbrace{MX}_{0}\hat{\boldsymbol\gamma} + M\mathbf{w}\,\hat\beta + \underbrace{M\mathbf{e}}_{\mathbf{e}} \quad\Rightarrow\quad \tilde{\mathbf{y}} = \tilde{\mathbf{w}}\hat\beta + \mathbf{e}.
```

($M\mathbf{e} = \mathbf{e}$ because $\mathbf{e}$ is already orthogonal to $X$.) Now take the inner product with $\tilde{\mathbf{w}}$: since $\tilde{\mathbf{w}}^\top\mathbf{e} = \mathbf{w}^\top M\mathbf{e} = \mathbf{w}^\top\mathbf{e} = 0$, we get $\tilde{\mathbf{w}}^\top\tilde{\mathbf{y}} = \tilde{\mathbf{w}}^\top\tilde{\mathbf{w}}\,\hat\beta$. Done.

> **In plain words:** "controlling for month" means stripping out the part of temperature that month already explains, and learning only from what's left: each game's departure from its month's typical temperature.

**The cost, via variance.** With noise variance $\sigma^2$,

```math
\mathrm{Var}(\hat\beta) = \frac{\sigma^2}{\tilde{\mathbf{w}}^\top\tilde{\mathbf{w}}} = \frac{\sigma^2}{n\,\widehat{\mathrm{Var}}(\tilde w)} .
```

**Information** about $\beta$ is the reciprocal: $n\,\widehat{\mathrm{Var}}(\tilde w)/\sigma^2$. The **Cramér–Rao bound** says no unbiased estimator can have smaller variance than 1/information. Controls can only remove variation from $\mathbf{w}$, so they can only reduce information.

**Worked example (illustrative numbers).** Suppose temperature across a pitcher's starts has a standard deviation of 8°C overall, but only 4°C within months. With month controls, the slope's variance is $(8/4)^2 = 4$ times larger, so you'd need **4 times as many starts** for the same precision. In the pooling formula, $s_i^2$ quadruples and the shrinkage weight $w_i$ drops.

**Why AtmosBall cares.** This is the formal version of "information = games × weather variability". It also states the core trade-off of the project: more controls make confounding less likely but leave less signal, which means more shrinkage.

**Try it yourself.** If $X$ is just a column of ones (an intercept), what is $\tilde{\mathbf{w}}$? (Answer: $\mathbf{w}$ minus its mean. Controlling for an intercept means centering.)

---

## Idea 7: Variance decomposition and $R^2$

**The question.** How much of the difference between players' weather sensitivities can measurable traits (velocity, spin, age) explain?

**Step 1: the law of total variance.** For any random variables $Y$ and $X$:

```math
\mathrm{Var}(Y) = \underbrace{\mathrm{Var}\big(\mathbb{E}[Y\mid X]\big)}_{\text{explained by }X} + \underbrace{\mathbb{E}\big[\mathrm{Var}(Y\mid X)\big]}_{\text{left over}} .
```

*Proof:* Write $\mathrm{Var}(Y) = \mathbb{E}[Y^2] - (\mathbb{E}Y)^2$. Then

- $\mathbb{E}[\mathrm{Var}(Y\mid X)] = \mathbb{E}[Y^2] - \mathbb{E}\big[(\mathbb{E}[Y\mid X])^2\big]$
- $\mathrm{Var}(\mathbb{E}[Y\mid X]) = \mathbb{E}\big[(\mathbb{E}[Y\mid X])^2\big] - (\mathbb{E}Y)^2$

Add them and the middle terms cancel.

**Step 2: apply it to the trait model.** With $b_i = \boldsymbol\gamma^\top\mathbf{z}_i + u_i$, $u_i \sim \mathcal{N}(0, \tau_u^2)$ independent of traits, and traits with covariance $\Sigma_z$:

```math
\mathrm{Var}(b_i) = \boldsymbol\gamma^\top\Sigma_z\boldsymbol\gamma + \tau_u^2, \qquad R^2_{\text{traits}} = \frac{\boldsymbol\gamma^\top\Sigma_z\boldsymbol\gamma}{\boldsymbol\gamma^\top\Sigma_z\boldsymbol\gamma + \tau_u^2}.
```

Because $\boldsymbol\gamma$ and $\tau_u$ have posteriors, so does $R^2_{\text{traits}}$. You get an interval, not just a number.

**Step 3: a related quantity, the intraclass correlation.** For $y_{ig} = \alpha_i + \varepsilon_{ig}$ with $\alpha_i \sim \mathcal{N}(0, \sigma_\alpha^2)$ and $\varepsilon \sim \mathcal{N}(0, \sigma^2)$:

```math
\text{ICC} = \frac{\sigma_\alpha^2}{\sigma_\alpha^2 + \sigma^2} = \mathrm{Corr}(y_{ig}, y_{ig'}) .
```

That's the correlation between two games by the same player: how much of game-to-game variation is "who's pitching" vs. luck.

**Step 4: priors on $R^2$ itself (R2D2).** Instead of a prior for each variance separately, R2D2 priors:

- put a Beta prior on the model's overall $R^2$,
- convert it to a total signal-to-noise ratio $W = R^2/(1-R^2)$,
- split $W$ among model components with a Dirichlet distribution (weights that sum to 1).

You state your beliefs about the *whole* model's explanatory power, and the components share it.

**Worked example.** Suppose $\mathrm{Var}(b_i) = 0.0025$ (a typical sensitivity difference of 5%), and one standardized trait has $\gamma = 0.03$. Then explained variance $= 0.03^2 = 0.0009$, and $R^2_{\text{traits}} = 0.0009/0.0025 = 0.36$: traits explain about a third of the differences between players.

**Why AtmosBall cares.** This turns "which player characteristics explain sensitivity?" into one interpretable quantity with uncertainty.

**Try it yourself.** If $\sigma_\alpha = 0.1$ and $\sigma = 0.3$, what's the ICC? (Answer: $0.01/0.10 = 0.1$. Only 10% of game-to-game variation is about who's playing.)

# Part III: Computation and checking

## Idea 8: Hamiltonian Monte Carlo, and why the funnel breaks it

**The question.** How does PyMC's sampler explore a posterior with hundreds of dimensions, and why does it fail on funnels?

**Step 1: turn probability into physics.** Define **potential energy** $U(\theta) = -\log p(\theta \mid y)$: plausible values are low ground. Add an auxiliary **momentum** $p \sim \mathcal{N}(0, I)$. The total energy is

```math
H(\theta, p) = U(\theta) + \tfrac12\, p^\top p .
```

Hamilton's equations describe a frictionless puck sliding on the landscape:

```math
\frac{d\theta}{dt} = p, \qquad \frac{dp}{dt} = -\nabla U(\theta).
```

**Step 2: energy is conserved.**

```math
\frac{dH}{dt} = \nabla U\cdot\frac{d\theta}{dt} + p\cdot\frac{dp}{dt} = \nabla U\cdot p + p\cdot(-\nabla U) = 0 .
```

> **In plain words:** the puck can glide far across the landscape (big moves through parameter space) while staying in regions of similar plausibility. That's why HMC beats random-walk samplers.

**Step 3: simulate with the leapfrog integrator.** With step size $\varepsilon$:

```math
p_{1/2} = p - \tfrac{\varepsilon}{2}\nabla U(\theta), \qquad \theta' = \theta + \varepsilon\, p_{1/2}, \qquad p' = p_{1/2} - \tfrac{\varepsilon}{2}\nabla U(\theta').
```

Two properties make it right for MCMC:

- **Volume-preserving.** Each substep changes only one of $\theta$ or $p$, by an amount that depends only on the other. That's a "shear", whose Jacobian matrix is triangular with ones on the diagonal, so its determinant is 1.
- **Reversible.** Flip the sign of $p$ and run it again, and you return to the start.

Together these mean the Metropolis acceptance probability simplifies to

```math
\min\big(1,\; e^{-(H(\theta', p') - H(\theta, p))}\big).
```

Because leapfrog nearly conserves $H$, almost every proposal is accepted. (Simpler integrators like Euler's method drift steadily in energy and would be rejected constantly.)

**Step 4: the stability limit.** Take a 1-D Gaussian, $U = \theta^2/(2\sigma^2)$. One leapfrog step is a linear map whose matrix has trace $2 - \varepsilon^2/\sigma^2$. A 2×2 map with determinant 1 is stable only if $|\text{trace}| < 2$, which gives

```math
\varepsilon < 2\sigma .
```

**The step size must be smaller than (about twice) the narrowest width of the posterior.** Larger steps make the energy blow up exponentially, which is a **divergence**.

**Step 5: the funnel.** In the centered model $b_i \sim \mathcal{N}(0, \tau^2)$, the width of $b_i$ *is* $\tau$. When $\tau$ is small (the neck of the funnel), stability needs $\varepsilon < 2\tau$, which is tiny. When $\tau$ is large (the mouth), such tiny steps crawl. No single step size works, so the sampler either diverges in the neck or never explores it.

**The non-centered fix.** Write $b_i = \tau\,\xi_i$ with $\xi_i \sim \mathcal{N}(0, 1)$. Now the sampler moves in $\xi_i$, whose width is always 1, whatever $\tau$ is. Same model, friendlier geometry.

**Worked example.** If $\tau$ ranges over $[0.01, 1]$ in the posterior, the centered model needs $\varepsilon < 0.02$ in the neck, yet $\varepsilon \approx 1$ would be efficient at the mouth. That's a 50× mismatch. Non-centered: $\varepsilon \approx 1$ works everywhere.

**Why AtmosBall cares.** Game-level weather effects are small, so $\tau$ will probably sit near 0, right in the funnel's neck. Divergences are the warning sign; non-centering is the standard fix.

**Try it yourself.** If the narrowest posterior standard deviation in your model is 0.05, roughly what's the largest stable step size? (Answer: about 0.1.)

---

## Idea 9: Simulation-based calibration

**The question.** How do you know your sampler and code give the *right* posterior, not just *a* posterior?

**The key fact.** Generate data the way the model says:

```math
\theta' \sim p(\theta), \qquad y \sim p(y \mid \theta').
```

Then **$\theta'$ is a draw from the posterior $p(\theta \mid y)$**. Why: the pair $(\theta', y)$ comes from the joint distribution $p(\theta)\,p(y \mid \theta) = p(y)\,p(\theta \mid y)$, so given $y$, $\theta'$ is distributed exactly as the posterior.

**The rank test.** Now draw $L$ samples $\theta_1, \dots, \theta_L$ from the posterior your code computes. If your code is correct, $\theta'$ and the $\theta_l$ are $L+1$ independent draws from the same distribution. By symmetry, $\theta'$ is equally likely to land in any position among them:

```math
\text{rank}(\theta') = \#\{l : \theta_l < \theta'\} \;\sim\; \text{Uniform}\{0, 1, \dots, L\}.
```

Repeat for many simulated datasets and plot a histogram of ranks.

- **Flat:** correct.
- **U-shape:** the posterior is too narrow (overconfident).
- **∩-shape:** too wide.
- **Skewed:** biased.

> **In plain words:** if your model can't correctly recover parameters that you planted yourself, it can't be trusted on real data.

**The trap Modrák et al. fixed.** Suppose your code is broken and ignores the data, returning the prior. Then $\theta_l \sim p(\theta)$, and $\theta'$ was also drawn from $p(\theta)$, so the parameter ranks are *perfectly uniform*. The test passes. The fix is to also rank a **data-dependent quantity**, such as the log-likelihood $f(\theta) = \log p(y \mid \theta)$. The true $\theta'$ generated $y$, so it tends to have higher likelihood than random prior draws, and its rank piles up at the top. In simulation, the parameter ranks of a "posterior = prior" bug were flat, while the log-likelihood ranks were heavily skewed toward the maximum.

**Worked example.** In a simple normal model with three deliberate bugs: halving the posterior width gave a clear U-shape; shifting the posterior by 0.4 gave a skewed histogram; returning the prior passed the parameter check and failed the log-likelihood check.

**Why AtmosBall cares.** This formalizes the fake-data step. Before touching real data, run SBC on simulated datasets with $\tau > 0$ and with $\tau = 0$, and include the log-likelihood as a test quantity.

**Try it yourself.** With $L = 99$ posterior draws, what fraction of simulations should give rank 0 if everything is correct? (Answer: $1/100$.)

---

## Idea 10: Proper scoring rules, KL divergence, and leave-one-out

**The question.** How should competing models (hierarchical vs. boosted, with vs. without weather) be compared fairly, so that no model can win by being dishonest about its uncertainty?

**Step 1: scoring rules.** A model issues a predictive distribution $p$, then the outcome $y$ happens. The **log score** is $S(p, y) = \log p(y)$, so higher is better. A scoring rule is **proper** if, when the truth is $q$, you maximize your expected score by reporting $p = q$; **strictly proper** if that's the *only* way.

**Step 2: the log score is strictly proper.** The expected score gap between reporting $p$ and reporting the truth $q$ is

```math
\mathbb{E}_{y\sim q}[\log p(y)] - \mathbb{E}_{y\sim q}[\log q(y)] = \sum_y q(y)\log\frac{p(y)}{q(y)} = -\mathrm{KL}(q\,\Vert\,p).
```

**Gibbs' inequality** says $\mathrm{KL}(q\Vert p) \ge 0$, with equality only when $p = q$. Proof using Jensen's inequality ($\log$ is concave, so $\mathbb{E}\log Z \le \log\mathbb{E}Z$):

```math
-\mathrm{KL}(q\Vert p) = \mathbb{E}_q\left[\log\frac{p(y)}{q(y)}\right] \le \log \mathbb{E}_q\left[\frac{p(y)}{q(y)}\right] = \log\sum_y p(y) = \log 1 = 0 .
```

> **In plain words:** under the log score, the only way to win in the long run is to predict honestly, neither overconfident nor underconfident. "Accuracy" (counting how often you're right) is *not* proper; it rewards overconfidence.

**Step 3: expected log predictive density (elpd).** Score a model on data it didn't see:

```math
\text{elpd} = \sum_k \log p(y_k \mid y_{-k}),
```

where $y_{-k}$ is all the data except point $k$. Refitting the model $n$ times would be too slow, but there's an identity. Since $p(\theta \mid y_{-k}) \propto p(\theta\mid y)/p(y_k \mid \theta)$ (assuming observations are conditionally independent given $\theta$),

```math
\mathbb{E}_{\theta\sim p(\theta\mid y)}\!\left[\frac{1}{p(y_k\mid\theta)}\right] = \int\frac{p(y\mid\theta)\,p(\theta)}{p(y)\,p(y_k\mid\theta)}\,d\theta = \frac{p(y_{-k})}{p(y)} = \frac{1}{p(y_k\mid y_{-k})}.
```

So one posterior fit gives every leave-one-out prediction:

```math
p(y_k\mid y_{-k}) \approx \left(\frac1S\sum_{s=1}^S \frac{1}{p(y_k\mid\theta^{(s)})}\right)^{-1}.
```

**Step 4: why Pareto smoothing.** For an influential observation, the weights $1/p(y_k \mid \theta^{(s)})$ can have a heavy tail: a few draws dominate, and the estimate becomes unstable. PSIS fits a generalized Pareto distribution to the largest weights and smooths them. Its shape estimate $\hat k$ doubles as a diagnostic: $\hat k > 0.7$ flags observations where the approximation can't be trusted.

**Why AtmosBall cares.** Sections 6 and 8.2 of the framework rank every model by log score. This is why that's fair. One caveat: leave-one-*game*-out mixes past and future within a player, which is why the primary test is chronological (train on early seasons, score later ones).

**Try it yourself.** A model predicts heads with probability 0.9 for a fair coin. What's its expected log score per flip, compared with the honest 0.5? (Answer: $0.5\log 0.9 + 0.5\log 0.1 \approx -1.20$, vs. $\log 0.5 \approx -0.69$. Overconfidence loses.)

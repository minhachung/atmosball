# Part IV: Causality and the machine-learning track

## Idea 11: Potential outcomes, confounding, and negative controls

**The question.** When can a player's weather slope be called an **effect** of weather, rather than just a correlation?

**Step 1: potential outcomes.** Let $Y_{ig}(t)$ be player $i$'s outcome in game $g$ *had* the temperature been $t$. The causal effect of warmth is how $Y_{ig}(t)$ changes with $t$. We only ever see one value, $Y_{ig}(T_g)$ at the actual temperature; the others are counterfactuals. That's the "fundamental problem of causal inference."

**Step 2: the identifying assumption.** Conditional ignorability:

```math
Y_{ig}(t) \;\perp\; T_g \;\mid\; X_{ig} \qquad\text{for all } t .
```

> **In plain words:** among games with the same month, park, opponent, and so on, the temperature is "as good as random" with respect to how the player would have performed.

**Step 3: what goes wrong without it (omitted variable bias).** Suppose the truth is $y = \beta T + \delta M + \varepsilon$, where $M$ is a confounder (say, how late in the season it is, which affects fatigue), and temperature depends on it too: $T = \pi M + \nu$. If you regress $y$ on $T$ alone, the slope converges to

```math
\hat\beta \;\to\; \frac{\mathrm{Cov}(T, y)}{\mathrm{Var}(T)} = \beta + \delta\,\frac{\mathrm{Cov}(T, M)}{\mathrm{Var}(T)} .
```

The extra term is the bias. It vanishes only if the confounder doesn't affect the outcome ($\delta = 0$) or isn't related to temperature ($\mathrm{Cov}(T, M) = 0$).

**Step 4: causal diagrams and the backdoor criterion.** Draw arrows for causation:

- month → temperature, and month → (roster changes, fatigue, opponent quality) → outcome
- park → temperature, and park → outcome
- temperature → outcome (the effect you want)

A **backdoor path** is a non-causal route from temperature to outcome, here through month or park. The **backdoor criterion**: adjust for a set of variables that blocks every backdoor path, without adjusting for anything *caused by* temperature. Month and park satisfy it in this diagram. Something like "did the player get pulled early" would be a mistake to control for, since heat might cause it.

**Step 5: negative controls.** Find a comparison where temperature *can't* have an effect but the confounders are the same. The dome placebo does this: outdoor temperature can't affect play under a closed roof, yet dome games share the schedule (month, opponents). If outdoor temperature "predicts" dome performance, something other than weather is driving the association.

**Be careful.** A negative control can *detect* confounding but can't *prove* its absence. Some confounders might affect only outdoor games (e.g., teams resting players on brutally hot days). Passing the placebo is evidence, not proof.

**Why AtmosBall cares.** This is Section 2.3 of the framework. A front office will ask "is this weather or the schedule?" first, and this is the honest answer.

**Try it yourself.** If $\beta = 0$ (no real effect), $\delta = 0.1$, and $\mathrm{Cov}(T, M)/\mathrm{Var}(T) = 0.5$, what slope would the naive regression find? (Answer: 0.05, a fake effect from confounding alone.)

---

## Idea 12: Neyman orthogonality and double robustness

**The question.** Causal ML methods (DML, DR-learner) plug in machine-learning predictions that are never perfectly accurate. Why do they still give trustworthy answers?

**Setup.** Make weather binary: $D = 1$ for a "hot" game. Define:

- outcome models $m_d(X) = \mathbb{E}[Y \mid D = d, X]$,
- the **propensity** $e(X) = P(D = 1 \mid X)$: how likely a hot game is, given context.

The average effect is $\text{ATE} = \mathbb{E}[m_1(X) - m_0(X)]$.

**The doubly robust score.** Using estimated models $\hat\mu_d$ and $\hat e$:

```math
\psi = \hat\mu_1(X) - \hat\mu_0(X) + \frac{D\,(Y - \hat\mu_1(X))}{\hat e(X)} - \frac{(1-D)(Y - \hat\mu_0(X))}{1 - \hat e(X)} .
```

It's a prediction plus a correction based on how wrong the prediction was on the actual data.

**Property 1: correct if *either* model is right.** Look at the treated half, $\hat\mu_1 + D(Y - \hat\mu_1)/\hat e$, and take its expectation given $X$. Since $\mathbb{E}[D(Y - \hat\mu_1)\mid X] = e(X)\,(m_1(X) - \hat\mu_1(X))$:

```math
\mathbb{E}\!\left[\hat\mu_1 + \frac{D(Y-\hat\mu_1)}{\hat e}\,\Big|\,X\right] = \hat\mu_1 + \frac{e}{\hat e}(m_1 - \hat\mu_1).
```

- If the outcome model is right ($\hat\mu_1 = m_1$), the correction vanishes and you get $m_1$.
- If the propensity is right ($\hat e = e$), you get $\hat\mu_1 + (m_1 - \hat\mu_1) = m_1$.

Either way, the answer is correct. That's **double robustness**.

**Property 2: the error is a product.** Subtract $m_1$:

```math
\hat\mu_1 + \frac{e}{\hat e}(m_1 - \hat\mu_1) - m_1 = (m_1 - \hat\mu_1)\left(\frac{e}{\hat e} - 1\right) = \frac{(m_1 - \hat\mu_1)(e - \hat e)}{\hat e}.
```

The bias is (outcome-model error) × (propensity error). If each ML model's error shrinks like $n^{-1/4}$ (slow by statistical standards), their product shrinks like $n^{-1/2}$, fast enough for ordinary confidence intervals.

> **In plain words:** two mediocre ML models, combined this way, give a sharp answer, because their errors multiply instead of add.

**Neyman orthogonality** is the general name for this: the estimating equation's derivative with respect to the nuisance models is zero at the truth, so small errors in them have only second-order effects.

**Cross-fitting.** Fit $\hat\mu$ and $\hat e$ on one half of the data, evaluate $\psi$ on the other half, then swap. Using the same data for both would let ML overfitting leak into the estimate.

**From ATE to player-level effects (DR-learner).** Regress $\psi$ on player traits. Since $\mathbb{E}[\psi \mid X] \approx m_1(X) - m_0(X)$, the regression estimates how the weather effect varies with traits.

**Why AtmosBall cares.** This is Section 7 of the framework: the benchmarks that check whether the hierarchical model's heterogeneity holds up without its parametric assumptions.

**Try it yourself.** If the outcome model is off by 0.2 and the propensity by 0.1 (with $\hat e = 0.5$), what's the bias of the DR estimator for the treated mean? (Answer: $0.2 \times 0.1/0.5 = 0.04$, much smaller than 0.2.)

---

## Idea 13: Gradient boosting as gradient descent in function space

**The question.** How does LightGBM actually learn, and how does it connect to shrinkage?

**Step 1: optimize over functions.** We want a function $F$ minimizing the total loss $\sum_i \ell(y_i, F(\mathbf{x}_i))$. Treat the vector of predictions $(F(\mathbf{x}_1), \dots, F(\mathbf{x}_n))$ as the thing being optimized. Gradient descent says: move each prediction opposite its gradient,

```math
F_m(\mathbf{x}_i) = F_{m-1}(\mathbf{x}_i) - \nu\, g_i, \qquad g_i = \frac{\partial\ell(y_i, F)}{\partial F}\Big|_{F = F_{m-1}(\mathbf{x}_i)}.
```

But that only moves the training points. To generalize, **fit a regression tree $h_m$ to the negative gradients** and add it: $F_m = F_{m-1} + \nu\, h_m$. That's boosting (Friedman, 2001).

**Step 2: the Poisson case.** The negative Poisson log-likelihood (dropping constants), with exposure $E_i$ and $\mu_i = E_i e^{F_i}$, is

```math
\ell = \mu_i - y_i \log\mu_i = E_i e^{F_i} - y_i(\log E_i + F_i), \qquad \frac{\partial\ell}{\partial F_i} = E_ie^{F_i} - y_i = \mu_i - y_i .
```

So each new tree is fit to the **residuals** $r_i = y_i - \mu_i$: actual minus predicted strikeouts. Intuitive, and it falls straight out of calculus.

**Step 3: Newton steps and the shrinkage connection.** LightGBM and XGBoost also use the second derivative, $h_i = \partial^2\ell/\partial F_i^2 = \mu_i$. For a tree leaf containing a set of points, choose the leaf's value $w$ to minimize a second-order approximation plus a penalty:

```math
\sum_{i\in\text{leaf}}\Big(g_i w + \tfrac12 h_i w^2\Big) + \tfrac12\lambda w^2 \;\Rightarrow\; w^* = -\frac{\sum g_i}{\sum h_i + \lambda} = \frac{\sum_i (y_i - \mu_i)}{\sum_i \mu_i + \lambda}.
```

Compare with partial pooling. The leaf value is (total residual) / (total information + penalty). The penalty $\lambda$ pulls small leaves toward 0, exactly as $\tau$ pulls low-sample players toward the league mean. **Regularization in boosting is shrinkage again.** The learning rate $\nu$ is another layer of shrinkage.

**Worked example.** A leaf holds 3 starts with residuals $(+1, +2, -1)$ and predicted means $(5, 6, 4)$. With $\lambda = 0$: $w^* = 2/15 \approx 0.133$. With $\lambda = 15$: $w^* = 2/30 \approx 0.067$, shrunk by half.

**Why AtmosBall cares.** This is Section 8 of the framework. It also gives a great interview answer: "my Bayesian model and my boosted model both regularize by shrinkage; they just do it in different places."

**Try it yourself.** Using squared-error loss $\ell = \frac12(y - F)^2$, what are the gradient and Hessian? (Answer: $g = F - y$, $h = 1$, so the leaf value is $\sum(y - F)/(n_{\text{leaf}} + \lambda)$: a shrunken average residual.)

---

## Idea 14: Shapley values, and why correlation breaks them

**The question.** A boosted model predicts a pitcher's strikeouts. How much of that prediction is "because of" temperature vs. velocity vs. opponent?

**Step 1: a fair-division problem.** Game theory asks: if players form a coalition that produces value $v(S)$ for each subset $S$ of players, how should the total be split fairly? Shapley (1953) proposed four axioms:

- **Efficiency:** the shares add up to $v(\text{everyone}) - v(\emptyset)$.
- **Symmetry:** two players who contribute identically to every coalition get equal shares.
- **Dummy:** a player who never changes any coalition's value gets 0.
- **Additivity:** for two games added together, the shares add.

**Step 2: the unique answer.** Exactly one formula satisfies all four:

```math
\phi_j = \sum_{S \subseteq F\setminus\{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\Big[v(S\cup\{j\}) - v(S)\Big].
```

> **In plain words:** line the features up in a random order and add them one at a time. Feature $j$'s share is its *average marginal contribution* (how much the value jumps when it joins) over all possible orders.

Why the weights: the number of orderings in which exactly the set $S$ comes before $j$ is $|S|!\,(|F| - |S| - 1)!$. Dividing by $|F|!$ total orderings turns it into a probability.

**Proof sketch of uniqueness.** Any game $v$ can be written as a sum of "unanimity games" $u_T$, where $u_T(S) = 1$ if $S$ contains all of $T$ and 0 otherwise. In $u_T$:

- dummy gives 0 to players outside $T$;
- symmetry gives equal shares to players inside $T$;
- efficiency makes those shares sum to 1, so each gets $1/|T|$.

Additivity then pins down the answer for every game.

**Step 3: worked example.** Two features, with $v(\emptyset) = 0$, $v(\{1\}) = 4$, $v(\{2\}) = 2$, $v(\{1,2\}) = 10$.

- Order (1, 2): feature 1 adds 4, then feature 2 adds 6.
- Order (2, 1): feature 2 adds 2, then feature 1 adds 8.

Averaging: $\phi_1 = (4 + 8)/2 = 6$ and $\phi_2 = (6 + 2)/2 = 4$. Check efficiency: $6 + 4 = 10$. ✓

**Step 4: SHAP for ML models.** For a model $f$, define $v(S)$ as the expected prediction when only the features in $S$ are known. "Unknown" features must be filled in somehow:

- **interventional:** draw them from their overall (marginal) distribution;
- **observational:** draw them from their distribution *given* the known features.

**Step 5: why correlation breaks it.** Temperature and month are strongly correlated. The interventional approach can pair a 35°C temperature with an April game, a combination that never occurs in the data. The model has never seen such points, so its predictions there are arbitrary, and the attributions inherit that arbitrariness.

**The ALE alternative.** Accumulated local effects avoid unrealistic combinations by only asking about *small* changes within realistic data:

```math
f_{\text{ALE}}(t) = \int_{t_0}^{t} \mathbb{E}\!\left[\frac{\partial f}{\partial T}\,\Big|\,T = z\right] dz \;-\; \text{constant}.
```

At each temperature, it averages the model's local slope over games that actually had that temperature, then integrates the slopes. Since it never moves far from real data, it stays trustworthy when features are correlated.

**Why AtmosBall cares.** Section 8.3 of the framework compares SHAP interactions with the trait coefficients $\Gamma$. This explains why the overall weather curve is summarized with ALE instead of partial dependence plots.

**Try it yourself.** Three features where $v(S) = |S|$ for every subset (each feature adds 1 regardless). What are the Shapley values? (Answer: each gets 1, by symmetry and efficiency.)

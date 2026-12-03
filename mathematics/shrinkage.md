# Part I: Why shrinkage works

## Idea 1: Stein's paradox

**The question.** You want to estimate many unknown means at once, say every player's true weather sensitivity. The obvious approach is to use each player's own average. Can you do better?

**Setup.** Suppose you have $p$ unknown numbers $\theta_1, \dots, \theta_p$ and one noisy measurement of each:

```math
X_i \sim \mathcal{N}(\theta_i, 1), \quad \text{independent.}
```

The obvious estimate is $\hat\theta_i = X_i$. Measure quality by total squared error, called **risk**:

```math
R(\hat\theta) = \mathbb{E}\,\lVert \hat\theta - \theta \rVert^2 = \sum_i \mathbb{E}(\hat\theta_i - \theta_i)^2 .
```

For the obvious estimator, each term is $\mathrm{Var}(X_i) = 1$, so the risk is exactly $p$.

**The shocking claim (Stein, 1956).** If $p \ge 3$, the estimator

```math
\hat\theta^{\text{JS}} = \left(1 - \frac{p-2}{\lVert X\rVert^2}\right) X
```

has risk **strictly less than $p$ for every possible $\theta$**. It shrinks all the estimates toward 0 by a common factor, and the factor is larger when the measurements are collectively close to 0.

> **In plain words:** even if the $\theta_i$ have nothing to do with each other, estimating them *together* beats estimating them separately.

**The proof, in three steps.**

*Step 1: Stein's lemma.* If $X \sim \mathcal{N}(\theta, 1)$ and $g$ is differentiable (with mild growth conditions), then

```math
\mathbb{E}\big[(X - \theta)\, g(X)\big] = \mathbb{E}\big[g'(X)\big].
```

Proof: let $\varphi$ be the normal density. Its derivative is $\frac{d}{dx}\varphi(x-\theta) = -(x-\theta)\varphi(x-\theta)$. So

```math
\mathbb{E}[(X-\theta)g(X)] = \int g(x)(x-\theta)\varphi(x-\theta)\,dx = -\int g(x)\, d\varphi(x - \theta) = \int g'(x)\varphi(x-\theta)\,dx,
```

by integration by parts. The boundary terms vanish because $\varphi$ decays fast.

*Step 2: Expand the risk.* Write any estimator as $\hat\theta = X + g(X)$ for some vector function $g$. Then

```math
\mathbb{E}\lVert X + g(X) - \theta\rVert^2 = \underbrace{\mathbb{E}\lVert X - \theta\rVert^2}_{p} + \mathbb{E}\lVert g(X)\rVert^2 + 2\sum_i \mathbb{E}\big[(X_i - \theta_i)g_i(X)\big].
```

By Stein's lemma, the last sum is $2\sum_i \mathbb{E}\big[\partial g_i/\partial x_i\big]$.

*Step 3: Plug in James–Stein.* Here $g(x) = -\frac{(p-2)}{\lVert x\rVert^2}x$, so $\lVert g\rVert^2 = \frac{(p-2)^2}{\lVert x\rVert^2}$. For the derivatives:

```math
\frac{\partial g_i}{\partial x_i} = -(p-2)\left[\frac{1}{\lVert x\rVert^2} - \frac{2x_i^2}{\lVert x\rVert^4}\right] \quad\Rightarrow\quad \sum_i \frac{\partial g_i}{\partial x_i} = -\frac{(p-2)^2}{\lVert x\rVert^2}.
```

Putting it together:

```math
R(\hat\theta^{\text{JS}}) = p + (p-2)^2\,\mathbb{E}\!\left[\frac{1}{\lVert X\rVert^2}\right] - 2(p-2)^2\,\mathbb{E}\!\left[\frac{1}{\lVert X\rVert^2}\right] = p - (p-2)^2\,\mathbb{E}\!\left[\frac{1}{\lVert X\rVert^2}\right] < p .
```

The expectation is finite only when $p \ge 3$, and that's exactly where the $p - 2$ comes from.

**The Bayesian secret behind it.** Suppose the $\theta_i$ really were drawn from $\mathcal{N}(0, \tau^2)$. Then the best estimator (Idea 2) multiplies each $X_i$ by $\frac{\tau^2}{1+\tau^2} = 1 - \frac{1}{1+\tau^2}$. But we don't know $\tau$. Marginally $X_i \sim \mathcal{N}(0, 1+\tau^2)$, so $\lVert X\rVert^2 \sim (1+\tau^2)\chi^2_p$, and since $\mathbb{E}[1/\chi^2_p] = 1/(p-2)$:

```math
\mathbb{E}\!\left[\frac{p-2}{\lVert X\rVert^2}\right] = \frac{1}{1+\tau^2}.
```

**James–Stein estimates the unknown shrinkage factor from the data itself.** That's empirical Bayes, and it's the idea behind the hierarchical model.

**Worked example.** In a simulation with $p = 10$ and all $\theta_i = 0$, James–Stein's total error was about 2 instead of 10, an 80% reduction. As the true means move far from 0, the advantage shrinks toward zero, but it never turns into a disadvantage.

**Why AtmosBall cares.** Partial pooling isn't a Bayesian taste. Even by purely frequentist standards, estimating 300 players' weather slopes separately is provably worse in total error than shrinking them together. Efron & Morris (1975) showed this with baseball batting averages.

**Be careful.** James–Stein wins on *total* error. For one extreme player, shrinkage can make his particular estimate worse. That's the price of the collective gain.

**Try it yourself.** With $p = 3$ and measurements $X = (2, 1, 2)$, compute $\hat\theta^{\text{JS}}$. (Answer: $\lVert X\rVert^2 = 9$, factor $= 1 - 1/9 = 8/9$, so $\hat\theta^{\text{JS}} = (1.78, 0.89, 1.78)$.)

---

## Idea 2: Bias and variance in partial pooling

**The question.** Pooling pulls a player's estimate toward the league average, which is *biased* on purpose. Why would we accept bias?

**Setup.** Player $i$'s raw estimate is his true value plus noise: $\hat b_i = b_i + e_i$, with $e_i \sim \mathcal{N}(0, s_i^2)$. Players' true values vary: $b_i \sim \mathcal{N}(0, \tau^2)$. Consider estimators of the form $w\,\hat b_i$, with $0 \le w \le 1$.

**Derivation.** The expected squared error, averaging over both the player and the noise:

```math
\mathbb{E}\big[(w\hat b_i - b_i)^2\big] = \mathbb{E}\big[(w(b_i + e_i) - b_i)^2\big] = \mathbb{E}\big[\big((w-1)b_i + w e_i\big)^2\big].
```

Expand the square. The cross term $2(w-1)w\,\mathbb{E}[b_i e_i] = 0$, since signal and noise are independent:

```math
\mathbb{E}\big[(w\hat b_i - b_i)^2\big] = (1-w)^2\tau^2 + w^2 s_i^2 .
```

> **In plain words:** the first term is **bias** (you lose part of the real signal when you shrink). The second is **variance** (you copy part of the noise when you trust the data). Shrinking more reduces variance but adds bias.

**Find the best $w$.** Differentiate and set to zero:

```math
\frac{d}{dw}\Big[(1-w)^2\tau^2 + w^2s_i^2\Big] = -2(1-w)\tau^2 + 2ws_i^2 = 0 \;\Rightarrow\; w^* = \frac{\tau^2}{\tau^2 + s_i^2}.
```

This is the same weight Bayes' rule gives, derived here with no prior and no posterior, just minimizing error. Plug it back in:

```math
\text{minimum error} = \frac{\tau^2 s_i^2}{\tau^2 + s_i^2} = w^* s_i^2 ,
```

which is exactly the posterior variance. The Bayesian and frequentist answers coincide.

**Worked example.** Take $\tau^2 = 0.01$ and $s^2 = 0.0333$.

- Trust the data fully ($w = 1$): error $= 0.0333$.
- Ignore the data ($w = 0$): error $= 0.01$.
- Optimal ($w^* = 0.23$): error $= 0.0077$. That's better than both extremes.

**The frequentist view for a fixed player.** Hold $b_i$ fixed. Then

- bias $= (w - 1)\,b_i$,
- variance $= w^2 s_i^2$.

For a player with a truly extreme $b_i$, the bias term is large, so pooling hurts *him*. Pooling wins on average over players, not for every player.

**Why AtmosBall cares.** This is the cleanest justification for the partial-pooling formula (Equation 5 in the framework), and it explains why posterior intervals are narrower than raw ones without being "cheating".

**Try it yourself.** If $\tau^2 = s^2$, what is $w^*$, and by what fraction does the best error beat $w = 1$? (Answer: $w^* = 0.5$; error $s^2/2$, so half of $s^2$.)

---

## Idea 3: Exchangeability and de Finetti's theorem

**The question.** The model says each player's sensitivity is a draw from a common population: $b_i \sim \mathcal{N}(0, \tau^2)$. What justifies treating different people as draws from one distribution?

**Definition.** Random variables $X_1, \dots, X_n$ are **exchangeable** if their joint distribution doesn't change when you shuffle the labels:

```math
p(x_1, \dots, x_n) = p(x_{\pi(1)}, \dots, x_{\pi(n)}) \quad\text{for every permutation } \pi.
```

> **In plain words:** before seeing data, you have no reason to expect player #7 to differ from player #42 in any particular direction. Their labels carry no information.

**Exchangeable is not the same as independent.** Draw a hidden coin bias $\theta \sim \text{Uniform}(0, 1)$, then flip the coin twice. Each flip is heads with probability $\mathbb{E}[\theta] = 1/2$. But

```math
P(\text{both heads}) = \mathbb{E}[\theta^2] = \int_0^1 \theta^2\, d\theta = \tfrac13 \;\neq\; \tfrac14 = P(H)\,P(H).
```

The flips are exchangeable but correlated: seeing heads makes heads more likely next time, because it tells you $\theta$ is probably large. **That correlation is exactly "borrowing strength."** One player's data tells you something about the population, which tells you something about every other player.

**de Finetti's theorem (binary version).** If $X_1, X_2, \dots$ is an infinite exchangeable sequence of 0s and 1s, then there's a distribution $\mu$ on $[0, 1]$ such that

```math
P(X_1 = x_1, \dots, X_n = x_n) = \int_0^1 \theta^{k}(1-\theta)^{n-k}\, d\mu(\theta), \qquad k = \textstyle\sum x_i .
```

In words: **any exchangeable sequence behaves like i.i.d. draws given some hidden parameter, with uncertainty about that parameter.** Generalizations hold for real-valued variables.

This is why hierarchical models aren't an arbitrary choice. If you believe your players are exchangeable, you're *forced* (mathematically) into a structure of the form "draw a population parameter, then draw each player from it":

```math
p(b_1, \dots, b_J) = \int \prod_{i=1}^J p(b_i \mid \phi)\, p(\phi)\, d\phi .
```

**When exchangeability fails, and the fix.** Starters vs. relievers, or flamethrowers vs. soft-tossers: you may expect systematic differences. Then the players aren't exchangeable, but they can be **conditionally exchangeable given traits** $\mathbf{z}_i$. That's precisely the trait level of the framework, $\mathbf{b}_i = \Gamma\mathbf{z}_i + \mathbf{u}_i$: players are exchangeable *after* accounting for their traits.

**Be careful.** The theorem is for infinite sequences. For finite collections it holds approximately, with an error that shrinks as the collection grows. It's a justification, not a guarantee that a normal distribution is the right shape.

**Try it yourself.** In the coin example, compute $P(X_2 = H \mid X_1 = H)$. (Answer: $\frac{1/3}{1/2} = \frac23$.)

---

## Idea 4: Estimating $\tau$, and the boundary problem at zero

**The question.** Everything depends on $\tau$, the real spread between players. How do we estimate it, and what happens when the truth is "no spread at all"?

**Step 1: the marginal distribution.** Integrate out each $b_i$. Since $\hat b_i = b_i + e_i$ is a sum of independent normals:

```math
\hat b_i \sim \mathcal{N}(0,\; \tau^2 + s_i^2).
```

The observed spread of raw estimates is real spread plus noise.

**Step 2: empirical Bayes (maximize over $\tau$).** Take the equal-noise case, $s_i = s$, and write $v = \tau^2 + s^2$ and $m = \frac1J\sum_i \hat b_i^2$. The log-likelihood is

```math
\ell(v) = -\frac{J}{2}\left[\log v + \frac{m}{v}\right] + \text{const}, \qquad \frac{d\ell}{dv} = -\frac J2\left[\frac1v - \frac{m}{v^2}\right] = 0 \;\Rightarrow\; v = m .
```

So $\hat\tau^2 = m - s^2$. But $\tau^2$ can't be negative, so the actual estimate is

```math
\hat\tau^2 = \max(0,\; m - s^2).
```

> **In plain words:** if the raw estimates are less spread out than noise alone would make them, the best guess for real heterogeneity is exactly zero.

**Step 3: the surprise.** When the truth *is* $\tau = 0$, $m$ is an average of squared noise, which lands below $s^2$ about half the time. In a simulation with 200 players and $\tau = 0$, **51% of the estimates were exactly $\hat\tau = 0$**.

**Step 4: testing $H_0: \tau = 0$ is non-standard.** Normally a likelihood-ratio test of one parameter compares the statistic to $\chi^2_1$ (5% cutoff 3.84). Here $\tau^2 = 0$ sits on the **boundary** of the allowed values. Under $H_0$, the unconstrained estimate would be negative half the time; in those cases the constrained estimate is 0 and the statistic is 0. Self & Liang (1987) showed that the null distribution is a **50:50 mixture**:

```math
\text{LRT} \sim \tfrac12\chi^2_0 + \tfrac12\chi^2_1 ,
```

where $\chi^2_0$ is a point mass at 0. The correct 5% cutoff is therefore about **2.71** (the 90th percentile of $\chi^2_1$), not 3.84. In simulation, the statistic exceeded 2.71 4.7% of the time and 3.84 only 2.4% of the time. Using 3.84 would make the test too conservative.

**Step 5: full Bayes instead.** Put a prior on $\tau$ (e.g., half-normal) and get a whole posterior.

- **Advantage:** uncertainty about $\tau$ flows into every player's estimate. Empirical Bayes plugs in $\hat\tau$ as if it were known, which makes player intervals too narrow, especially when $\hat\tau$ is near 0.
- **Prior choice matters at the boundary.** A half-normal puts real mass near 0, so the model can say "probably no heterogeneity". Priors like inverse-gamma $(\epsilon, \epsilon)$ on $\tau^2$ push mass away from 0 and can manufacture heterogeneity (Gelman, 2006).

**Why AtmosBall cares.** "Is there any heterogeneity?" is literally the question $\tau = 0$ vs. $\tau > 0$, a boundary question. The project reports the posterior of $\tau$ and the predictive comparison against the $\tau = 0$ model.

**Try it yourself.** With $s = 1$ and 4 players whose raw estimates are $(1.5, -0.5, 1.0, -1.0)$, compute $\hat\tau^2$. (Answer: $m = (2.25 + 0.25 + 1 + 1)/4 = 1.125$, so $\hat\tau^2 = 0.125$ and $\hat\tau \approx 0.35$.)

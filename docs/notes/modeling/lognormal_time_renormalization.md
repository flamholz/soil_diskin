# Renormalizing time in the lognormal model

In the lognormal model the fraction of new carbon after a labeling duration $t$ depends on three numbers: $t$, $\mu$ and $\sigma$. This note derives a rescaled time

\[
\boxed{z=\frac{\ln t+\mu-\sigma^2+\gamma}{\sqrt{\sigma^2+\pi^2/6}}}
\]

in which $F_{\mathrm{new}}$ depends on $z$ and, only weakly, on $\sigma$. Here $\gamma\simeq0.5772$ is the Euler–Mascheroni constant. The dependence on $\mu$ is removed exactly. The remaining dependence on $\sigma$ is small for the fitted soils, so that $F_{\mathrm{new}}\simeq\Phi(z)$, the standard normal cumulative distribution, to within about 0.01.

Use years for time and numerical rates in $\mathrm{yr}^{-1}$ throughout, so $\ln t$ and $\ln k$ are logs of numerical values.

## 1. The fraction of new carbon is the age distribution of the stock

Carbon enters at a constant rate $I$ per year. Each incoming parcel receives a decomposition rate $K$, with $\ln K\sim N(\mu,\sigma^2)$, and keeps it. Of the carbon that entered $a$ years ago, the fraction still present is the survival function

\[
S(a)=\mathbb E\!\left[e^{-Ka}\right].
\]

The stock of age between $a$ and $a+da$ is $I\,S(a)\,da$, and the total stock is $C=I\,T$ with turnover time

\[
T=\int_0^\infty S(a)\,da=\mathbb E\!\left[\frac1K\right]=\exp\!\left(-\mu+\frac{\sigma^2}{2}\right).
\]

Dividing gives the probability density of the age $A$ of a randomly chosen unit of stored carbon, $f(a)=S(a)/T$.

Now switch the input to a labeled source and wait for a duration $t$. The labeled ("new") carbon is exactly the carbon younger than $t$, so

\[
F_{\mathrm{new}}(t)=\frac1T\int_0^t S(a)\,da=P(A\le t).
\]

The problem is therefore to find the distribution of $A$.

## 2. Age is a ratio of two independent random quantities

Choose a unit of stored carbon at random and ask two questions in turn.

**Which rate class is it in?** A class with rate $k$ stores its input times its mean lifetime $1/k$, so slow classes are over-represented in the stock. Weighting the incoming normal density of $u=\ln k$ by $e^{-u}$ and completing the square gives another normal density with the same width and a lower center ([derivation](lognormal_mu_sigma_correlation_theory.md)):

\[
\ln K_{\mathrm{stock}}\sim N(\mu-\sigma^2,\ \sigma^2).
\]

**How old is it, given its class?** Within one class the stock of age $a$ is proportional to $e^{-ka}$. Normalizing gives the age density $k e^{-ka}$, an exponential distribution with mean $1/k$. An exponential variable with mean $1/k$ can be written as $E/k$, where $E$ is exponential with mean one.

Putting the two answers together,

\[
\boxed{A=\frac{E}{K_{\mathrm{stock}}}},\qquad E\sim\mathrm{Exp}(1)\ \text{independent of}\ K_{\mathrm{stock}}.
\]

As a check, this reproduces section 1. The stock density of rates is $p(k)/(kT)$, where $p$ is the incoming density, so

\[
P(A>a)=\int_0^\infty e^{-ka}\,\frac{p(k)}{kT}\,dk
\quad\Longrightarrow\quad
f(a)=-\frac{d}{da}P(A>a)=\frac1T\int_0^\infty e^{-ka}p(k)\,dk=\frac{S(a)}{T}.
\]

## 3. On a log scale the two parts add

Taking the logarithm turns the ratio into a sum of two independent terms,

\[
\ln A=\underbrace{-\ln K_{\mathrm{stock}}}_{\text{which class}}+\underbrace{\ln E}_{\text{age within the class}} .
\]

Means add, and because the terms are independent, variances add as well.

**The class term** is normal, with mean $-\mu+\sigma^2$ and variance $\sigma^2$.

**The within-class term** has no parameters. Its moments follow from $\mathbb E[E^q]=\int_0^\infty x^q e^{-x}dx=\Gamma(1+q)$. Since $E^q=e^{q\ln E}$, the function $\ln\Gamma(1+q)$ generates the cumulants of $\ln E$, and its derivatives at $q=0$ are the digamma function $\psi$ and its derivative $\psi_1$ at one:

\[
\mathbb E[\ln E]=\psi(1)=-\gamma,\qquad
\operatorname{Var}[\ln E]=\psi_1(1)=\sum_{n=1}^\infty\frac1{n^2}=\frac{\pi^2}{6}.
\]

([NIST 5.4.12](https://dlmf.nist.gov/5.4.E12) for $\psi(1)$, [NIST §5.15](https://dlmf.nist.gov/5.15) for $\psi_1$.) The mean is negative because the exponential distribution has much of its mass below one. The standard deviation $\pi/\sqrt6\simeq1.28$ is the spread of log age inside a single pool.

Adding the two terms,

\[
\boxed{\mathbb E[\ln A]=-\mu+\sigma^2-\gamma},\qquad
\boxed{\operatorname{Var}[\ln A]=\sigma^2+\frac{\pi^2}{6}} .
\]

Both results are exact.

## 4. The renormalized time

Standardize log time with these two moments. Write

\[
t_c=\exp(-\mu+\sigma^2-\gamma),\qquad w=\sqrt{\sigma^2+\frac{\pi^2}{6}},
\]

for the geometric-mean age of the stock and the width of its log-age distribution. Then

\[
z=\frac{\ln t-\mathbb E[\ln A]}{\sqrt{\operatorname{Var}[\ln A]}}
 =\frac{\ln(t/t_c)}{w}
 =\frac{\ln t+\mu-\sigma^2+\gamma}{\sqrt{\sigma^2+\pi^2/6}},
\qquad t=t_c\,e^{wz}.
\]

So $z$ counts how many standard deviations of log age the labeling duration lies above or below the geometric-mean age.

It is often convenient to use the measured turnover time instead of $\mu$. Substituting $-\mu=\ln T-\sigma^2/2$ gives $t_c=T\,e^{\sigma^2/2-\gamma}$ and

\[
z=\frac{\ln(t/T)-\sigma^2/2+\gamma}{\sqrt{\sigma^2+\pi^2/6}} .
\]

The characteristic time is not $T$ itself. For $\sigma=2.6$, $t_c\simeq16.5\,T$: most of the stock is much older than the turnover time, and $t=T$ sits at $z\simeq-0.97$.

## 5. What the rescaling achieves exactly

Write the class term as $-\ln K_{\mathrm{stock}}=-\mu+\sigma^2+\sigma X$ with $X$ standard normal. For a fixed $X$, the age is exponential, so

\[
P(A\le t\mid X)=1-\exp\!\left(-t\,e^{\mu-\sigma^2-\sigma X}\right).
\]

Substituting $t=t_c e^{wz}$ gives $t\,e^{\mu-\sigma^2}=e^{-\gamma+wz}$, and $\mu$ drops out. Averaging over $X$,

\[
\boxed{F_{\mathrm{new}}(t;\mu,\sigma)=G_\sigma(z)=\int_{-\infty}^{\infty}
\left[1-\exp\!\left(-e^{-\gamma+wz-\sigma x}\right)\right]\frac{e^{-x^2/2}}{\sqrt{2\pi}}\,dx} .
\]

This is exact. Three parameters have become two: the rescaled time $z$ and the shape parameter $\sigma$. Every curve $G_\sigma$ is the cumulative distribution of a variable with mean zero and variance one, so the curves for different $\sigma$ agree in position and width and differ only in shape.

`standardized_age_cdf` in [plot_lognormal_age_collapse.py](../../../notebooks/plot_lognormal_age_collapse.py) evaluates this integral. For the 99 bulk records it matches the saved $F_{\mathrm{new}}$ predictions, computed directly from $\int_0^tS/T$, to $4\times10^{-14}$.

## 6. Why the curves nearly coincide

The standardized log age is

\[
\frac{\ln A-\mathbb E[\ln A]}{w}=\frac{\sigma X+(\ln E+\gamma)}{w},
\]

a normal part carrying a share $\sigma^2/w^2$ of the variance and a fixed non-normal part carrying the rest. Two limits bracket the family:

- $\sigma\to\infty$: the normal part dominates and $G_\sigma(z)\to\Phi(z)$.
- $\sigma\to0$: a single pool, $G_0(z)=1-\exp\!\left(-e^{-\gamma+\pi z/\sqrt6}\right)$.

The departure from normality is measured by the higher cumulants. The normal part has none, and those of $\ln E$ are $\psi_2(1)=-2\zeta(3)\simeq-2.404$ and $\psi_3(1)=\pi^4/15$, so

\[
\text{skewness}=-\frac{2\zeta(3)}{w^3},\qquad
\text{excess kurtosis}=\frac{\pi^4/15}{w^4}.
\]

Both fall quickly as $\sigma$ grows. The skewness is negative: log age has a longer tail towards young ages, inherited from the exponential.

| $\sigma$ | skewness | largest $G_\sigma-\Phi$ below | largest $G_\sigma-\Phi$ above |
|---|---|---|---|
| 0.5 | −0.92 | −0.057 at $z=-0.10$ | +0.034 at $z=1.41$ |
| 1 | −0.56 | −0.034 at $z=-0.17$ | +0.018 at $z=1.46$ |
| 1.81 (smallest fit) | −0.22 | −0.013 at $z=-0.19$ | +0.007 at $z=1.52$ |
| 2.61 (median fit) | −0.10 | −0.006 at $z=-0.18$ | +0.003 at $z=1.56$ |
| 3.14 (largest fit) | −0.06 | −0.004 at $z=-0.16$ | +0.002 at $z=1.58$ |

The 99 bulk fits have $1.81\le\sigma\le3.14$. Over that range and $-2.5\le z\le2.5$, the full curves differ from one another by at most 0.010 and from $\Phi$ by at most 0.013; at the observed durations the largest difference from $\Phi$ is 0.009. This gives the working approximation

\[
F_{\mathrm{new}}(t)\simeq\Phi\!\left(\frac{\ln(t/T)-\sigma^2/2+\gamma}{\sqrt{\sigma^2+\pi^2/6}}\right).
\]

## 7. Limits of the normal approximation

The absolute error is small everywhere, but the relative error is not small at very short durations. For $t\to0$ the exact curve is linear in time, $F_{\mathrm{new}}\to t/T=e^{wz+\sigma^2/2-\gamma}$, which decays exponentially in $z$, whereas $\Phi(z)$ decays like $e^{-z^2/2}$. For $\sigma=2.61$:

| $z$ | exact $G_\sigma(z)$ | $\Phi(z)$ | $t/T$ |
|---|---|---|---|
| −1 | 0.1571 | 0.1587 | 0.92 |
| −2 | 0.0253 | 0.0228 | 0.050 |
| −3 | 0.00229 | 0.00135 | 0.00275 |
| −4 | 0.000146 | 0.000032 | 0.000150 |

Use $G_\sigma$, not $\Phi$, when small fractions matter. The observed bulk records lie in $-1.43\le z\le1.07$, where the two agree closely.

The collapse concerns the model curves only. The horizontal position of each observation uses $\mu$ and $\sigma$ fitted to turnover and radiocarbon, and the observed $F_{\mathrm{new}}$ is not rescaled.

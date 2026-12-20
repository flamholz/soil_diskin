# Turnover and radiocarbon loss in the power-law and lognormal models

## Executive summary

**The relationship between the FL model timescale ratio $R=\tau_{\max}/\tau_{\min}$ and the lognormal spread $\sigma$ follows from requiring both models to predict the same bulk soil radiocarbon content at the same fixed turnover time.** 

In the $\alpha=1$ FL model, increasing $R$ extends the range of ages represented in the stock. More old carbon lowers the predicted bulk $^{14}\mathrm C/^{12}\mathrm C$ ratio. To reach that same ratio at the same turnover, the lognormal model needs a larger $\sigma$, which puts more of its stock in slow pools.

![Predicted lognormal spread versus the power-law timescale ratio. The orange analytical curve and dashed blue empirical regression overlay the 99 gray site records.](figures/sigma_vs_powerlaw_ratio_single_panel.png)

The orange curve holds turnover fixed at 14.1 years. Each gray point pairs the two model fits for a site record using that site's turnover and the historical atmospheric radiocarbon record. The dashed blue line is their empirical regression, $\sigma=0.5354+0.4669\log_{10}R$. 

**For both models, we have an approximation of the radiocarbon content at fixed turnover time $T$ and constant atmospheric radiocarbon**, the two models must predict the same fraction of activity lost.

$$
\boxed{\quad
\underbrace{\frac{\ln\!\left(1+\dfrac{\lambda T R}{\ln R-\gamma}\right)}{\ln R-\gamma}}_{\text{loss from power-law survival}}
\;\simeq\;
\underbrace{\Phi\!\left(\frac{\sigma^2/2-A}{\sqrt{\sigma^2+b}}\right)}_{\text{loss from lognormal stock timescales}}
\quad}
$$

Here $\gamma$ is Euler's constant. The isotope lifetime sets $A=\ln[1/(\lambda T)]$, with $\lambda^{-1}=8267$ years. $\Phi$ is the standard normal cumulative distribution, and $b=\pi^2/3$ comes from approximating the single-pool loss curve.

**Predicting $\sigma$ from $R$.** At fixed turnover time $T$, the power-law ratio $R$ determines the predicted radiocarbon loss. The function $q(R)$ is the standard normal quantile corresponding to that loss.

$$
q(R)=\Phi^{-1}\!\left[
\frac{\ln\!\left(1+\dfrac{\lambda T R}{\ln R-\gamma}\right)}
     {\ln R-\gamma}
\right].
$$

With $T$ fixed, $A$ and $b$ are constants, so the dependence of $\sigma$ on $R$ enters entirely through $q(R)$. Substituting it gives the orange curve above.

$$
\boxed{\displaystyle
\sigma(R)\simeq
\sqrt{\left(q(R)+\sqrt{q(R)^2+2A+b}\right)^2-b}.}
$$

Below we detail how the approximations for the FL and lognormal models are derived.

## The Fluctuation Limitaiton Model

### From a surviving cohort to the two areas

Under constant carbon input, the area under the survival function gives the steady-state turnover time. If atmospheric radiocarbon is also constant, weighting that same area by radioactive decay gives the bulk soil radiocarbon signal. For the power law, both areas can be evaluated with the same exponential integral. Radioactive decay changes its argument.

Let $F$ be the soil radiocarbon $^{14}C/^{12}C$ ratio divided by the constant atmospheric ratio at input. Carbon of age $a$ retains a fraction $e^{-\lambda a}$ of its input activity, where $\lambda=1/8267\ \mathrm{yr}^{-1}$ is the radioactive decay constant used here. Averaging over the resident ages gives

$$
F=\int_0^\infty p_A(a)e^{-\lambda a}\,da
  =\frac{1}{T}\int_0^\infty S(a)e^{-\lambda a}\,da.
$$

Thus the unweighted area is $T$, and the decay-weighted area is $TF$. Both have units of years. Their ratio $F$ is dimensionless.

### Turnover for the power-law survival function

For $\alpha=1$, the short and long characteristic timescales $\tau_{\min}$ and $\tau_{\max}$ enter the survival function as

$$
S(a)=\frac{e^{-a/\tau_{\max}}}{1+a/\tau_{\min}},
\qquad
R=\frac{\tau_{\max}}{\tau_{\min}}>1.
$$

To integrate $S(a)$, measure age in units of the short timescale. Set $u=a/\tau_{\min}$ and $x=\tau_{\min}/\tau_{\max}=1/R$. Then

$$
da=\tau_{\min}\,du,\qquad
1+a/\tau_{\min}=1+u,\qquad
a/\tau_{\max}=xu.
$$

As $a$ runs from zero to infinity, so does $u$. Substituting all three expressions gives

$$
T=\tau_{\min}\int_0^\infty\frac{e^{-xu}}{1+u}\,du
  =\tau_{\min}h(x),
\qquad
h(x)\equiv\int_0^\infty\frac{e^{-xu}}{1+u}\,du.
$$

The factor $\tau_{\min}$ comes from $da$. The remaining integral depends only on the dimensionless timescale ratio.

To express $h$ in a standard form, make a second substitution $v=x(1+u)$. Then $xu=v-x$, so $e^{-xu}=e^x e^{-v}$. Also $du=dv/x$ and $1+u=v/x$, so $du/(1+u)=dv/v$. The lower limit $u=0$ becomes $v=x$. This gives

$$
h(x)=e^x\int_x^\infty\frac{e^{-v}}{v}\,dv=e^xE_1(x).
$$

The last equality is the definition of the exponential integral $E_1$. The repository uses this expression to calculate turnover. [Power-law implementation](../../../soil_diskin/continuum_models.py#L406)

### Why radiocarbon shifts the argument of the same integral

In the integral for $TF$, apply the same substitution $a=\tau_{\min}u$. The two exponentials combine as

$$
e^{-a/\tau_{\max}}e^{-\lambda a}
=e^{-xu}e^{-\lambda\tau_{\min}u}
=e^{-(x+\lambda\tau_{\min})u}.
$$

The denominator is again $1+u$ and the integration element is again $\tau_{\min}\,du$. Consequently,

$$
TF=\tau_{\min}h(x+\lambda\tau_{\min}),\qquad
F=\frac{h(x+\lambda\tau_{\min})}{h(x)}.
$$

For a specified turnover $T$ and ratio $R$, the turnover identity fixes $\tau_{\min}=T/h(1/R)$. The **exact relative radiocarbon loss at fixed turnover** follows by substituting into $D=1-F$.

$$
D_{\rm PL}(R,T)
=1-\frac{h\!\left(R^{-1}+\lambda T/h(R^{-1})\right)}{h(R^{-1})}.
$$

In age units, the same shift shortens the exponential cutoff from $\tau_{\max}$ to $\tau_{\rm eff}=(1/\tau_{\max}+\lambda)^{-1}$. Setting $\lambda=0$ recovers $\tau_{\rm eff}=\tau_{\max}$, $F=1$, and $D=0$.

### The logarithmic approximation

When both $x=1/R$ and $x+\lambda\tau_{\min}$ are small compared with one, $h(z)=e^zE_1(z)\simeq-\gamma-\ln z$, where $\gamma\approx0.577216$ is Euler’s constant. All logarithms here are natural. [NIST expansion of the exponential integral](https://dlmf.nist.gov/6.6.E2)

Write the exact loss as $D=[h(x)-h(x+\lambda\tau_{\min})]/h(x)$. The constant $-\gamma$ cancels from the numerator, leaving

$$
h(x)-h(x+\lambda\tau_{\min})
\simeq\ln\!\frac{x+\lambda\tau_{\min}}{x}
=\ln(1+\lambda\tau_{\max}).
$$

The denominator is $h(x)\simeq\ln R-\gamma$. At fixed turnover, $T\simeq\tau_{\min}(\ln R-\gamma)$, hence $\tau_{\max}=R\tau_{\min}\simeq RT/(\ln R-\gamma)$. Together these give

$$
\boxed{D_{\rm PL}(R,T)\simeq
\frac{\ln\!\left(1+\dfrac{\lambda T R}{\ln R-\gamma}\right)}{\ln R-\gamma}.}
$$

### Physical interpretation on a logarithmic age scale

Between the two cutoffs, $S(a)\simeq\tau_{\min}/a$. Any tenfold age interval $[a,10a]$ well inside this range therefore contributes approximately the same stock, $I\tau_{\min}\int_a^{10a}dt/t=I\tau_{\min}\ln 10$. This explains why widths on a logarithmic age scale measure amounts of carbon here.

Radioactive decay shifts the upper cutoff of the activity-weighted curve from $\tau_{\max}$ to $\tau_{\rm eff}=(1/\tau_{\max}+\lambda)^{-1}$. Because the cutoff is gradual, the activity lost across ages corresponds to an **effective width** of $\ln(\tau_{\max}/\tau_{\rm eff})=\ln(1+\lambda\tau_{\max})$. The unweighted curve has an effective total width of $T/\tau_{\min}\simeq\ln R-\gamma$. The fraction of radiocarbon activity lost is therefore the ratio of these two widths.

$$
D_{\rm PL}=1-F
\simeq\frac{\ln(\tau_{\max}/\tau_{\rm eff})}{\ln R-\gamma}
=\frac{\ln(1+\lambda\tau_{\max})}{\ln R-\gamma}.
$$

![Resident stock and retained radiocarbon activity per age decade. The 10–100 and 100–1,000 year intervals hold 25.0% and 25.9% of the stock. The gap between the curves shows the activity lost at each age.](../../../figures/experimental/powerlaw_radiocarbon_log_age.png)

In the region where equal log ages bins contribute the same about of stock, this ratio is basically the width of the bins between  $\tau_{eff}$ and $\tau_{max}$ and the width of the bins between $\tau_{min}$ and $\tau_{max}$:

$$
D_{\rm PL}=1-F
\simeq\frac{\ln(\tau_{\max}/\tau_{\rm eff})}{\ln R-\gamma}
=\frac{\ln(1+\lambda\tau_{\max})}{\ln R-\gamma}\simeq\frac{\ln(\tau_{\max}/\tau_{\rm eff})}{\ln(\tau_{\max}/\tau_{\rm min})}.
$$

this is beacuse the ages that are between $\tau_{eff}$ and $\tau_{max}$ are "lost" due to radiocarbon decay.

### Worked power-law example

Fix $T=14.1$ years and $R=10{,}000$. Then $x=10^{-4}$ and $h(x)=8.63409$. The exact turnover identity gives $\tau_{\min}=1.63306$ years and $\tau_{\max}=16{,}330.6$ years. Radioactive decay shifts the argument of $h$ to $x+\lambda\tau_{\min}=0.00029754$. This makes $\tau_{eff} = 5489$

| Quantity | Value |
|---|---:|
| Area under $S(a)$ | $T=14.1000$ years |
| Area under $S(a)e^{-\lambda a}$ | $TF=12.3219$ years |
| Soil-to-atmosphere ratio | $F=12.3219/14.1000=0.87390$ |
| Exact loss | $D=0.12610$ |
| Logarithmic approximation | $D\simeq0.12631$ 
  ratio of widths $D\simeq\frac{ln(16,330.6/5489)}{ln(10,000)}=0.118$|

Direct numerical integration of the unweighted and decay-weighted survival function gives the areas in the table. In the comparison with the lognormal model, the matching $\sigma$ at this turnover is the one whose resident age distribution gives the same $F=0.87390$ under the same constant atmosphere.

## The lognormal model

The **pool lifetime** $\tau=1/k$ is the mean time carbon stays in a class with decomposition rate $k$. The **bulk turnover** $T$ is total stock divided by total input. All pools share the same radiocarbon decay constant as in the power-law model, $\lambda=(8267\,\mathrm{yr})^{-1}$. Define $Y=\ln(\lambda\tau)=\ln(\lambda/k)$. A pool with $Y=0$ has decomposition rate $k=\lambda$.

### Which pools are represented in a soil sample?

The model specifies a normal distribution of $\ln k$ **among incoming carbon**, with standard deviation $\sigma$. Expressing both rates in the same units gives $Y=\ln\lambda-\ln k$. Changing the sign of a normal variable and adding a constant preserves its standard deviation, so incoming $Y$ is also normal with standard deviation $\sigma$. Let $m_{\rm in}$ denote its mean.

A class receiving input $I_i$ holds stock $C_i=I_i\tau_i$ at steady state. Summing over classes gives $T=\mathbb E_{\rm in}[\tau]$. Since $e^Y=\lambda\tau$, the standard formula for the mean of a lognormal variable fixes $m_{\rm in}$.

$$
\lambda T=\mathbb E_{\rm in}[e^Y]=e^{m_{\rm in}+\sigma^2/2},
\qquad
m_{\rm in}=\ln(\lambda T)-\sigma^2/2.
$$

**From input share to stock share.** Choose a unit of newly arriving carbon. The probability that it belongs to class $i$ is the fraction of total input going to that class, $I_i/I$. Now choose a unit of carbon already in the soil. The probability of choosing that same class is its fraction of the total stock, $C_i/C$. At steady state, $C_i=I_i\tau_i$ for the class and $C=IT$ for the whole soil. Dividing gives

$$
\underbrace{\frac{C_i}{C}}_{\text{stock share}}
=\frac{I_i\tau_i}{IT}
=\underbrace{\frac{I_i}{I}}_{\text{input share}}
\,\underbrace{\frac{\tau_i}{T}}_{\text{lifetime weight}}.
$$

A class with $\tau_i>T$ therefore accounts for a larger share of the stock than of the input. The same rule applies to a continuous distribution. Consider a narrow interval of log lifetimes from $y$ to $y+dy$. The fraction of **incoming carbon** in this interval is $p_{\rm in}(y)\,dy$. If the total input rate is $I$, carbon enters pools in this interval at rate $dI=I\,p_{\rm in}(y)\,dy$.

**How much of that carbon is present in the soil?** At steady state, multiply the input rate $dI$ by the pool lifetime $\tau(y)$ to obtain the stock $dC$ in the interval. Its share of the **resident carbon** is $dC$ divided by the total soil stock $C=IT$.

$$
p_{\rm stock}(y)\,dy
=\frac{dC}{C}
=\frac{\tau(y)\,I\,p_{\rm in}(y)\,dy}{I T}
=\frac{\tau(y)}{T}\,p_{\rm in}(y)\,dy.
$$

Both fractions refer to the same interval, so dividing by its width $dy$ gives the density. The weight is simply the pool lifetime divided by the average lifetime of incoming carbon. Writing $\tau(y)=e^y/\lambda$ gives the two equivalent forms

$$
p_{\rm stock}(y)
=\frac{\tau(y)}{T}\,p_{\rm in}(y)
=\frac{e^y}{\lambda T}\,p_{\rm in}(y).
$$

Integrating over all log lifetimes adds up the stock shares. They sum to one because the input-weighted mean lifetime in the numerator equals $T$.

$$
\int_{-\infty}^{\infty} p_{\rm stock}(y)\,dy
=\frac{1}{T}\int_{-\infty}^{\infty}\tau(y)\,p_{\rm in}(y)\,dy
=\frac{T}{T}=1.
$$

**Why the normal mean shifts by $\sigma^2$.** Write $x=y-m_{\rm in}$, the signed distance from the input mean. The input density has exponential factor $\exp[-x^2/(2\sigma^2)]$. Since $\lambda T=\exp(m_{\rm in}+\sigma^2/2)$, the lifetime weight $e^y/(\lambda T)$ is $\exp(x-\sigma^2/2)$. Multiplying these exponentials gives the following exponent.

$$
\begin{aligned}
-\frac{x^2}{2\sigma^2}+x-\frac{\sigma^2}{2}
&=-\frac{x^2-2\sigma^2x+\sigma^4}{2\sigma^2}\\
&=-\frac{(x-\sigma^2)^2}{2\sigma^2}.
\end{aligned}
$$

Substituting $x=y-m_{\rm in}$ back in gives the normalized stock density

$$
p_{\rm stock}(y)=\frac{1}{\sigma\sqrt{2\pi}}
\exp\!\left[-\frac{(y-(m_{\rm in}+\sigma^2))^2}{2\sigma^2}\right].
$$

The center moves up by $\sigma^2$ because long-lived classes accumulate more stock. The variance stays $\sigma^2$. Consequently the distribution to use when averaging radiocarbon is exactly

$$
Y_{\rm stock}\sim N(m,\sigma^2),\qquad
\boxed{m=m_{\rm in}+\sigma^2=\ln(\lambda T)+\sigma^2/2.}
$$

There is a physical check on the plus sign. The mean decomposition rate in the stock is $\sum_i(C_i/C)(1/\tau_i)=\sum_i I_i/C=1/T$. The derived distribution gives that same rate, $\mathbb E_{\rm stock}[1/\tau]=\lambda e^{-m+\sigma^2/2}=1/T$.

### How much activity does one pool lose?

Within a pool of lifetime $\tau$, resident carbon has age density $e^{-a/\tau}/\tau$. Carbon of age $a$ retains activity $e^{-\lambda a}$ relative to the constant atmosphere. Averaging over ages gives the retained fraction $F_\tau$ and hence the loss $D_\tau=1-F_\tau$.

$$
F_\tau=\int_0^\infty \frac{1}{\tau}e^{-a/\tau}e^{-\lambda a}\,da
=\frac{1}{1+\lambda\tau},
\qquad
D_\tau=1-F_\tau=\frac{\lambda\tau}{1+\lambda\tau}.
$$

Substitute $\lambda\tau=e^y$. The lost fraction becomes the logistic function $g(y)=1/(1+e^{-y})$. It equals one half at $y=0$ and increases smoothly with pool lifetime. Averaging this loss across pools in proportion to their stocks gives the **exact bulk loss**.

$$
D_{\rm LN}=\mathbb E_{\rm stock}[g(Y)],\qquad Y\sim N(m,\sigma^2).
$$

### How to average the loss analytically

The approximation in the lognormal calculation is to replace $g(y)$ by $\Phi(y/s)$, where $\Phi$ is the standard normal cumulative distribution. Both curves are centered at zero. The logistic curve is the cumulative distribution of a variable with variance $\pi^2/3$, so choosing $s^2=\pi^2/3$ matches the variance of that reference distribution. The figure below shows the logistic equation and the normal CDF.

![Single-pool radiocarbon loss versus log lifetime. The solid logistic curve and dashed normal approximation both pass through 50% at zero.](figures/logistic_loss_normal_cdf.png)

**1. Use one variable to choose a pool.** Write $Y=m+\sigma Z_1$, where $Z_1$ is standard normal. For a particular value $z_1$, the pool's approximated loss is $\Phi((m+\sigma z_1)/s)$. We want the mean of that quantity as $z_1$ varies across the stock.

**2. Write out what $\Phi$ means.** Let $\phi$ be the standard normal density. For the fixed pool in step 1,

$$
\Phi\!\left(\frac{m+\sigma z_1}{s}\right)
=\int_{-\infty}^{(m+\sigma z_1)/s}\phi(z_2)\,dz_2.
$$

**This inner integral is where $z_2$ comes from.** The pool variable $z_1$ sets the upper limit. The integration variable $z_2$ runs along the reference bell curve up to that limit. Every pool uses the same reference density $\phi(z_2)$, so we can represent this integral by an independent standard normal variable $Z_2$. Its only role is to evaluate $\Phi$.

**3. Average the single-pool loss over the stock.** First hold $z_1$ fixed. This fixes the log lifetime of the pool at $m+\sigma z_1$ and the upper limit in step 2 at $c(z_1)=(m+\sigma z_1)/s$. The approximated fraction of activity lost in this pool is $\Phi(c(z_1))$. Pools in a narrow interval of width $dz_1$ account for a fraction $\phi(z_1)\,dz_1$ of the stock. Multiplying these two quantities gives that interval’s contribution to the bulk loss. Adding the contributions over all intervals gives

$$
D_{\rm LN}\simeq
\int_{-\infty}^{\infty}
\underbrace{\Phi(c(z_1))}_{\text{loss in this pool}}\,
\underbrace{\phi(z_1)\,dz_1}_{\text{share of stock}}.
$$

**Why is this average a probability?** Put $z_1$ on a horizontal axis and the reference value $z_2$ on a vertical axis. At a fixed horizontal position $z_1$, the inner integral $\Phi(c(z_1))$ counts the fraction of reference values **below the line** $z_2=c(z_1)$. The outer integral moves across all horizontal positions, weighting each vertical slice by its stock share. Together they give the probability that a pair of independent draws $(Z_1,Z_2)$ falls below the line.

$$
\int_{-\infty}^{\infty}\!
\left[\int_{-\infty}^{c(z_1)}\phi(z_2)\,dz_2\right]
\phi(z_1)\,dz_1
=\Pr\bigl(Z_2\le c(Z_1)\bigr).
$$

Substitute the definition of $c$, multiply by $s>0$, and subtract $\sigma Z_1$ from both sides. Each line describes exactly the same set of pairs.

$$
\begin{aligned}
Z_2 &\le (m+\sigma Z_1)/s\\
sZ_2 &\le m+\sigma Z_1\\
sZ_2-\sigma Z_1 &\le m.
\end{aligned}
$$

The benefit of the last form is that it compares a **single quantity**, $sZ_2-\sigma Z_1$, with the **fixed threshold** $m$. Step 4 evaluates that probability directly.

**4. Evaluate one normal probability.** The last inequality has a fixed upper limit $m$. Its left side is a linear combination of independent normal variables, hence also normal. Its mean is zero. Independence makes its variance $s^2+(-\sigma)^2=s^2+\sigma^2$. Dividing by its standard deviation gives a standard normal variable, so the probability is $\Phi(m/\sqrt{s^2+\sigma^2})$. Substituting the stock mean from above gives

$$
\boxed{
D_{\rm LN}(T,\sigma)\simeq
\Phi\!\left(
\frac{\ln(\lambda T)+\sigma^2/2}{\sqrt{\sigma^2+\pi^2/3}}
\right).}
$$

## From the two loss functions to the slope and offset

At fixed turnover $T$, each power-law ratio $R$ gives a radiocarbon loss $D_{\rm PL}(R,T)$. Let $q(R)$ be the standard normal quantile of that loss. Using the logarithmic approximation for the power-law loss gives

$$
q(R)=\Phi^{-1}\!\left[
\frac{\ln\!\left(1+\dfrac{\lambda T R}{\ln R-\gamma}\right)}
     {\ln R-\gamma}
\right].
$$

The lognormal model must give the same loss. Taking $\Phi^{-1}$ of its loss equation and writing $A=\ln[1/(\lambda T)]$ gives

$$
q(R)\sqrt{\sigma^2+s^2}=\sigma^2/2-A.
$$

Writing $u=\sqrt{\sigma^2+s^2}$ gives the quadratic $u^2-2q(R)u-(2A+s^2)=0$. For the turnovers here, $\lambda T<1$, so $A>0$ and the positive root is $u=q(R)+\sqrt{q(R)^2+2A+s^2}$. Substituting this root gives

$$
\boxed{\displaystyle
\sigma(R)\simeq\sqrt{\left(q(R)+\sqrt{q(R)^2+2A+s^2}\right)^2-s^2}.}
$$

The same inversion can use the exact power-law loss by setting $q(R)=\Phi^{-1}(D_{\rm PL}(R,T))$ with the exact $D_{\rm PL}$ derived above. Using the logarithmic approximation and $T=14.1$ years gives $\sigma=2.416$ at $R=10^4$ and $\sigma=2.881$ at $R=10^5$. Over this decade the analytical offset at $10^4$ is therefore **2.416**, and the rise per decade is **0.465**. Direct integration with the exact power-law and lognormal loss functions gives **2.425** and **2.887** at the same two ratios. For comparison, the 101 site fits give an offset of **2.407** and a slope of **0.459** per decade (the 99 October fits with historical atmospheric radiocarbon gave 2.403 and 0.467, which the figure at the top still shows; decision note 0005). [Site-level fit parameters](../../../figures/experimental/sigma_vs_powerlaw_ratio.csv)

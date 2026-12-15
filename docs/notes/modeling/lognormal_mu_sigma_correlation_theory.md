# Why fitted lognormal μ and σ are almost linear

In the 99 bulk-soil fits, regressing $\mu$ on $\sigma$ gives $\mu=3.979\,\sigma-9.594$. Both parameters describe the decomposition rates of **incoming** carbon. The measurements describe the **stored** carbon. A class that decomposes slowly accumulates more carbon and contains older material. To understand the fitted slope, we need to calculate how much each class contributes to the stock and how much radiocarbon it carries.

## 1. From carbon input to the stock in each rate class

Let $I$ be the total carbon input per year. An incoming parcel receives a decomposition rate $k$ that it keeps throughout its lifetime. We assume constant input, first-order decomposition, and enough time for the ordinary carbon stock to reach steady state. The incoming radiocarbon content can vary with calendar time. Use years for time and numerical rates in $\mathrm{yr}^{-1}$ throughout, so $u=\ln k$ denotes the log of the rate relative to $1\,\mathrm{yr}^{-1}$.

Write $p(u)$ for the probability density of incoming log rates, with $U=\ln K\sim N(\mu,\sigma^2)$. The input per year to the small interval $[u,u+du]$ is $I p(u)\,du$. Of the carbon that entered $a$ years ago, the fraction still present is $e^{-ka}$. The carbon currently present from inputs of ages $a$ to $a+da$ is therefore

\[
dC(a,u)=I p(u)\,du\, e^{-ka}\,da .
\]

Adding up all ages gives the present stock in that rate class,

\[
dC(u)=I p(u)\,du\int_0^\infty e^{-ka}\,da
     =I p(u)\,du\,\frac{1}{k}.
\]

For one rate class, dividing its stock by its input gives its mean lifetime, $1/k$. For example, a class with $k=0.1\,\mathrm{yr}^{-1}$ has a mean lifetime of $1/0.1=10$ years. We label the class by its log rate $u=\ln k$, so its numerical rate is $k=e^u$. Taking the reciprocal gives the minus sign,

\[
\frac{1}{k}=\frac{1}{e^u}=e^{-u}.
\]

To get the whole soil's turnover time, average these lifetimes over incoming carbon. The fraction of input in the small log-rate interval is $p(u)\,du$, and its mean lifetime in years is $e^{-u}$. Multiplying and summing over all classes gives

\[
T=\frac{C}{I}=\int_{-\infty}^{\infty} e^{-u}p(u)\,du.
\]

Here $u$ labels one class, and $\mu$ is the mean log rate across incoming carbon. To see where $e^{-\mu}$ enters, write each log rate as its mean plus its deviation, $u=\mu+(u-\mu)$. Then $e^{-u}=e^{-\mu}e^{-(u-\mu)}$. The factor $e^{-\mu}$ is common to all classes, so it comes outside the average. The remaining factor accounts for the spread in log rates.

The same integral tells us the distribution of rates in the stored carbon. The fraction of total stock in $[u,u+du]$ is $q(u)\,du=dC(u)/C$, so $q(u)=e^{-u}p(u)/T$. For a normal input density we can work out both $T$ and $q$ by completing the square in the exponent,

\[
-u-\frac{(u-\mu)^2}{2\sigma^2}
=-\frac{[u-(\mu-\sigma^2)]^2}{2\sigma^2}-\mu+\frac{\sigma^2}{2}.
\]

The first term on the right is the exponent of a normal density centered on $\mu-\sigma^2$, with the same normalizing factor as $p$. Its density integrates to one. The remaining constant gives $T$, and division by $T$ leaves the normalized stock density,

\[
T=\exp(-\mu+\sigma^2/2),\qquad
U_{\mathrm{stock}}\sim N(m,\sigma^2),\qquad m=\mu-\sigma^2 .
\]

Here $m$ is the mean **log rate of stored carbon**. It is lower than $\mu$ because slow classes have accumulated. For a measured $T$, rearrangement gives $\mu=\sigma^2/2-\ln T$. Differentiating while holding $T$ fixed gives the first slope, $d\mu/d\sigma=\sigma$. Around a reference $\sigma_0$, the exact change is $\Delta\mu=\sigma_0\Delta\sigma+(\Delta\sigma)^2/2$. This explains why a short stretch of the turnover curve looks straight. [Model definitions](../../../CONTEXT.md)

## 2. Where the radiocarbon response H comes from

Let $F_{\mathrm{atm}}(a)$ be the fraction modern of the input that entered $a$ years before sampling. We assume the input carries atmospheric radiocarbon at entry. Let $\lambda=1/8267\,\mathrm{yr}^{-1}$ be the radioactive decay constant used in the calibration. After $a$ years, the fraction of the original radiocarbon activity remaining through radioactive decay is $e^{-\lambda a}$.

Consider just one rate class. At sampling, the fraction of **its stock** having age between $a$ and $a+da$ is the carbon of that age divided by the class stock from section 1,

\[
\frac{dC(a,u)}{dC(u)}
=\frac{I p(u)\,du\, e^{-ka}\,da}{I p(u)\,du/k}
=k e^{-ka}\,da .
\]

This age density integrates to one. The factor $k$ in $H$ comes from this normalization. Among the surviving carbon of age $a$, fraction modern equals its value at entry times the radioactive survival factor, $F_{\mathrm{atm}}(a)e^{-\lambda a}$. Averaging that quantity over ages gives the fraction modern of the whole class,

\[
\begin{aligned}
H(u)
&=\int_0^\infty
  \underbrace{k e^{-ka}}_{\text{age density}}
  \underbrace{F_{\mathrm{atm}}(a)e^{-\lambda a}}_{\text{fraction modern}}
  \,da\\
&=k\int_0^\infty F_{\mathrm{atm}}(a)e^{-(k+\lambda)a}\,da,
\qquad k=e^u .
\end{aligned}
\]

There are two averages in a soil measurement. The age average above gives $H$ for a single class. The instrument measures the mixture of all classes, so we next average $H$ with the **stock fractions** $q(u)\,du$. Writing a normal draw from the stock as $U=m+\sigma Z$, where $Z$ is standard normal, gives

\[
F=\int_{-\infty}^{\infty}H(u)q(u)\,du
  =E[H(m+\sigma Z)] .
\]

This last quantity is the modeled bulk fraction modern. The calibration requires it to equal the observed soil fraction modern. [Radiocarbon implementation](../../../soil_diskin/experimental/lognormal.py)

## 3. An atmosphere whose radiocarbon content is constant

Suppose every input, at every past age, entered with the same fraction modern $F_a>0$. Then $F_{\mathrm{atm}}(a)=F_a$ comes outside the age integral. Since $k+\lambda>0$, the exponential vanishes at infinite age and is one at age zero. Consequently,

\[
\begin{aligned}
H(u)
&=F_a k\int_0^\infty e^{-(k+\lambda)a}\,da\\
&=F_a k\left[\frac{-e^{-(k+\lambda)a}}{k+\lambda}\right]_0^\infty\\
&=\boxed{F_a\,\frac{k}{k+\lambda}} .
\end{aligned}
\]

For a class with $k=\lambda$, this is $F_a/2$. For a faster class with $k=2\lambda$ it is $2F_a/3$, and for a slower class with $k=\lambda/2$ it is $F_a/3$. Carbon in a fast class is replaced sooner and retains more of its initial radiocarbon.

Now set $L(x)=1/(1+e^{-x})$. Dividing numerator and denominator of $k/(k+\lambda)$ by $k$ gives $1/(1+\lambda/k)=L(u-\ln\lambda)$. The bulk measurement becomes a one-dimensional normal average,

\[
\frac{F}{F_a}=E[L(m-\ln\lambda+\sigma Z)] .
\]

The age integral has disappeared. The stock still contains a distribution of rates, so this last average generally depends on both its center $m$ and its width $\sigma$.

### An entire constant-radiocarbon curve we can solve by hand

Choose $F=F_a/2$. Consider a stock whose log rates are centered at $m=\ln\lambda$. Take two log rates equally far from that center. Their rates are $k_+=\lambda e^x$ and $k_-=\lambda e^{-x}$. The corresponding responses, expressed relative to $F_a$, are

\[
\frac{H(\ln k_+)}{F_a}=\frac{e^x}{1+e^x},
\qquad
\frac{H(\ln k_-)}{F_a}=\frac{1}{1+e^x}.
\]

Their sum is one for every $x$. The normal **stock** distribution assigns equal weight to the two sides. Each pair therefore averages to one half, and widening the distribution preserves that average. Conversely, shifting $m$ upward at fixed width increases every $L(m-\ln\lambda+\sigma Z)$, so there is only one center giving one half.

It follows that $F=F_a/2$ holds precisely when $m=\ln\lambda$. Substituting $m=\mu-\sigma^2$ gives an exact curve and its tangent slope,

\[
\mu=\ln\lambda+\sigma^2,\qquad
\left.\frac{d\mu}{d\sigma}\right|_{F=F_a/2}=2\sigma .
\]

For example, at $\sigma=2.60$ the slope is $5.20$. Increasing $\sigma$ to $2.61$ requires an **exact** increase in $\mu$ of $2.61^2-2.60^2=0.0521$ to preserve the same bulk radiocarbon. This example explains the resident-mean curve in the figure. At half of a constant atmospheric value, holding the resident mean fixed preserves the full radiocarbon measurement exactly.

### A worked example at the observed reference values

The reference values for the 99 records are $T_0=14.574325$ years (geometric mean turnover) and $F_0=0.89544983$ (arithmetic mean fraction modern). Keep the atmosphere fixed at $F_a=1$ and ask which parameters reproduce these two values.

First impose turnover. It gives $\mu=\sigma^2/2-\ln T_0$, so the stock center is $m=-\ln T_0-\sigma^2/2$. Substitute this expression into the bulk radiocarbon equation. There is now only one unknown,

\[
E\left[L\left(-\ln(\lambda T_0)-\frac{\sigma^2}{2}+\sigma Z\right)\right]
=0.89544983 .
\]

Numerically averaging over a standard normal and solving this scalar equation gives $\sigma_0=2.315530$ and then $\mu_0=0.001579$. To find the slope of the constant-$F$ curve through this point, allow turnover to vary and impose $dF=0$.

Specifically, put $X=m-\ln\lambda+\sigma Z$ and $w(X)=L(X)[1-L(X)]$. Differentiating $L$ gives $L'=w$. If $G(m,\sigma)=F_aE[L(X)]$, its two derivatives are

\[
G_m=F_a E[w(X)],\qquad
G_\sigma=F_a E[Z w(X)] .
\]

The first derivative changes the center at fixed width. The second changes the width at fixed center. Differentiation inside the average is valid since $0<w\leq1/4$ and the normal distribution has finite $E|Z|$. Along a constant-$F$ curve, $0=G_m\,dm+G_\sigma\,d\sigma$. Also $dm=d\mu-2\sigma\,d\sigma$. Substitution and division by $G_m>0$ give

\[
B\equiv\left.\frac{d\mu}{d\sigma}\right|_F
=2\sigma-\frac{G_\sigma}{G_m}.
\]

At the solved point, $G_m=0.061150$ and $G_\sigma=-0.062066$. Increasing width at fixed resident center therefore lowers $F$. Restoring $F$ requires an additional increase in the resident center. The two contributions to the slope are

\[
B=2(2.315530)-\frac{-0.062066}{0.061150}
  =4.6311+1.0150=5.6460 .
\]

A finite change shows what the correction does. Increase $\sigma$ by $0.10$. Holding the resident mean fixed requires $\Delta\mu=0.47311$ and produces $F=0.88923$. Solving for the original $F=0.89545$ instead requires $\Delta\mu=0.57529$. The tangent calculation gives $5.6460(0.10)=0.56460$ for this change. The difference of $0.01069$ comes from curvature over the finite step.

## 4. Restoring the historical atmosphere

For the original fits we evaluate $H$ from section 2 using the atmospheric history. Its age dependence stays inside the integral. The stock distribution and the chain rule for $B$ are unchanged. The historical and constant atmospheres assign different radiocarbon contents to a given mixture, so we solve again for the reference parameters at the **same** $T_0$ and $F_0$.

| Atmosphere used for the reference fit | $\mu_0$ | $\sigma_0$ | Fixed $T$ slope | Fixed $F$ slope |
|---|---:|---:|---:|---:|
| Constant, $F_a=1$ | 0.00158 | 2.31553 | 2.31553 | 5.64605 |
| Historical atmospheric record | 0.69388 | 2.59736 | 2.59736 | 5.80236 |

For the historical calculation write $F(\mu,\sigma)=G(\mu-\sigma^2,\sigma)$. A change in $\mu$ at fixed $\sigma$ shifts the resident center one for one, giving $F_\mu=G_m$. A change in $\sigma$ at fixed $\mu$ affects the center and width together, giving $F_\sigma=G_\sigma-2\sigma G_m$. Evaluation of the historical response gives

\[
F_\mu=0.10038779,\qquad F_\sigma=-0.58248571 .
\]

For a small width increase of $0.01$ at fixed $\mu$, the predicted change in $F$ is about $-0.005825$. To restore the measured $F$, the required increase in $\mu$ is $0.005825/0.100388\approx0.0580$. Thus the historical slope is $B=-F_\sigma/F_\mu=5.80236$. Of this, $2\sigma_0=5.19472$ offsets the shift in the resident center and the remaining $0.60764$ offsets the effect of width at fixed center. The derivatives agree with centered finite differences at step sizes $10^{-3}$, $10^{-4}$, and $10^{-5}$. [Historical reference fit and derivatives](../../../figures/experimental/lognormal_constraint_slopes.json)

## 5. How the two measurements produce the across-soil slope

The slopes $\sigma_0$ and $B$ each hold one observation fixed. Across soils, turnover and fraction modern both vary. Approximate the mapping from observations to fitted parameters by its first derivatives at the reference fit. Define $t=\ln T$, and write $dt,dF,d\mu,d\sigma$ for small deviations from the reference point. Differentiating the turnover and radiocarbon equations gives

\[
dt=-d\mu+\sigma_0\,d\sigma,\qquad
dF=F_\mu(d\mu-B\,d\sigma).
\]

To solve the pair, put $y=dF/F_\mu$. The second equation gives $d\mu=y+B\,d\sigma$. Inserting this into the first gives $dt+y=-(B-\sigma_0)d\sigma$. When $B\ne\sigma_0$, the resulting parameter changes are

\[
d\sigma=-\frac{dt+y}{B-\sigma_0},\qquad
d\mu=-\frac{B\,dt+\sigma_0y}{B-\sigma_0}.
\]

Varying turnover alone ($y=0$) moves the fit along the constant-radiocarbon curve, with slope $B$. Varying radiocarbon alone ($dt=0$) moves the fit along the constant-turnover curve, with slope $\sigma_0$. This identifies the weight that belongs to each slope.

First suppose the input deviations are uncorrelated. Let $v_t=\operatorname{Var}(dt)$, $v_f=\operatorname{Var}(y)$, and $D=B-\sigma_0$. Using the two expressions above gives

\[
\begin{aligned}
D^2\operatorname{Var}(d\sigma)&=v_t+v_f,\\
D^2\operatorname{Cov}(d\mu,d\sigma)&=Bv_t+\sigma_0v_f,\\
D^2\operatorname{Var}(d\mu)&=B^2v_t+\sigma_0^2v_f .
\end{aligned}
\]

Ordinary least squares of $\mu$ on $\sigma$ divides the covariance by the variance of $\sigma$. Pearson correlation divides it by the product of the two standard deviations. The common $D^2$ factor cancels in both calculations,

\[
b=\frac{Bv_t+\sigma_0v_f}{v_t+v_f},\qquad
r=\frac{Bv_t+\sigma_0v_f}{\sqrt{(v_t+v_f)(B^2v_t+\sigma_0^2v_f)}} .
\]

In the historical data, $v_t=0.262735$ and $\operatorname{Var}(F)=0.002727485$. Dividing the latter by $F_\mu^2=0.10038779^2$ gives $v_f=0.270645$. The two weights are therefore $0.493$ and $0.507$. Substitution gives

\[
b\approx0.493(5.80236)+0.507(2.59736)\approx4.18,\qquad r\approx0.934 .
\]

Using unrounded values gives $b=4.17609$. The local line goes through the model reference point, so its intercept is $\mu_0-b\sigma_0=-10.15294$. In the constant-atmosphere illustration, the smaller $F_\mu=0.061150$ gives $v_f=0.72942$ for the same observed spread in $F$. Using its own reference slopes gives $b=3.20$. This last calculation compares local sensitivities at one feasible reference point. Some individual historical observations exceed $F=1$, outside the range of the constant unit atmosphere.

The observed input correlation is $-0.02850$. To include it, set $c=\operatorname{Cov}(dt,y)=-0.007599$. Expanding the same three moments adds $2c$ to the first expression, $(B+\sigma_0)c$ to the second, and $2B\sigma_0c$ to the third. The table compares this local calculation with the fitted parameters and with a full nonlinear evaluation using the historical atmosphere.

| Calculation | Slope | Intercept | Pearson $r$ | Residual SD in $\mu$ |
|---|---:|---:|---:|---:|
| Observed historical fits | 3.97915 | −9.59418 | 0.92817 | 0.37525 |
| Local model, independent inputs | 4.17609 | −10.15294 | 0.93363 | 0.36512 |
| Local model, observed input covariance | 4.17539 | −10.15112 | 0.93012 | 0.37029 |
| Full model, independent empirical inputs | 4.07208 | −9.83498 | 0.93220 | — |

For the last row, each of the 99 observed turnovers is paired with each of the 99 fraction-modern values. The resulting 9,801 combinations preserve record multiplicities. Each pair uses the historical atmosphere and the original fitter's preference for the higher-$\sigma$ exact solution. The original pairing gives a slope of $3.97915$, compared with $4.07208$ under independent pairing. Across 1,000 permutations the median slope is $4.07605$, with a central 95% range of $3.97483$–$4.14327$. The original slope sits near the lower end of that range. All comparisons here regress $\mu$ on $\sigma$. [Original fits](../../../results/experimental/bulk_log_rate_shuffle_completed/original_refits.csv) · [Pair fits](../../../results/experimental/bulk_log_rate_shuffle_completed/lognormal_pair_fits.csv) · [Shuffle experiment](bulk_log_rate_shuffle.md)

An exact check uses the stock identity on each fitted record. Regression is linear in its outcome, so the slope for $\mu=\sigma^2/2-\ln T$ equals the slope for $\sigma^2/2$ minus the slope for $\ln T$, both regressed on $\sigma$. In the historical fits these slopes are $2.47407$ and $-1.50508$, giving $3.97915$. The fitted line passes through the empirical mean $(\bar\sigma,\bar\mu)=(2.58328,0.68505)$, giving the intercept $0.68505-3.97915(2.58328)\approx-9.59418$. This check uses the fitted parameters. The local prediction above uses input moments and derivatives of the forward model.

## 6. Reading the slope figure

![Observed scatter, model constraints, and local slope comparison](../../../figures/experimental/lognormal_constraint_slopes.png)

The figure uses the **historical atmosphere**. On the left, each gray point is a bulk fit. The diamond is the model fit at geometric-mean turnover and mean fraction modern. Blue holds turnover fixed. Purple holds the resident mean log rate fixed. Orange holds the full radiocarbon measurement fixed. In the right panel, the orange–purple difference shows how much extra compensation is required when the resident spread changes. Green combines the blue and orange slopes using the observed input variances. Black is the regression across the 99 original fits. The figure refits those 99 turnover/fraction-modern pairs with main's atmosphere, which holds the last record value (1.5285) beyond the record, so its regression slope is $3.97914$; the shuffle run's fits above used the earlier constant (1.359) and give $3.97915$. [Figure PDF](../../../figures/experimental/lognormal_constraint_slopes.pdf) · [Plotting code](../../../notebooks/experimental/plot_lognormal_constraint_slopes.py)

A shared slow input-rate quantile is a possible physical interpretation of a straight line. The lognormal quantile satisfies $\ln k_p=\mu+\sigma\Phi^{-1}(p)$. If measurements independently establish that $k_p$ has a common value at the same $p<1/2$ across soils, then $\mu=\ln k_p-\Phi^{-1}(p)\sigma$ predicts a positive slope. The litter experiments of Forney and Rothman provide a precedent for comparatively stable slow rates as faster rates vary with composition. In these soil fits, the independent-pair calculation already accounts for much of the observed slope. [Forney and Rothman (2012)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3405759/)

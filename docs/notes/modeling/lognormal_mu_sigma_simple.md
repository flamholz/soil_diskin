# The μ–σ slope in the lognormal soil model

The incoming log decomposition rates have mean $\mu$ and standard deviation $\sigma$. The slope $d\mu/d\sigma$ tells us how much the mean must change as the spread increases.

## 1. Hold turnover time fixed

The lognormal model gives $T=\exp(-\mu+\sigma^2/2)$. Take the natural logarithm and solve for $\mu$,

\[
\ln T=-\mu+\frac{\sigma^2}{2}
\quad\Longrightarrow\quad
\mu=\frac{\sigma^2}{2}-\ln T .
\]

With $T$ fixed, the last term is constant. Differentiating with respect to $\sigma$ gives the **fixed-turnover slope** $b_T=\sigma$.

## 2. Hold soil radiocarbon fixed, assuming a constant atmosphere

### An atmosphere whose radiocarbon content is constant

Suppose carbon entering the soil has had the same fraction modern $F_a>0$ at every past age $a$. For a class with decomposition rate $k$, write $u=\ln k$ and let $H(u)$ be the fraction modern of the carbon stored in that class. We express rates in yr⁻¹ and ages in years. The radioactive decay rate is $\lambda=1/8267$ per year.

At steady state, carbon of age $a$ makes up a fraction $k e^{-ka}\,da$ of the class stock in the age interval $[a,a+da]$. Its radiocarbon content is its value at entry, $F_{\mathrm{atm}}(a)$, multiplied by the fraction $e^{-\lambda a}$ surviving radioactive decay. Averaging over ages gives

\[
H(u)=\int_0^\infty k e^{-ka}\,F_{\mathrm{atm}}(a)e^{-\lambda a}\,da .
\]

Since $F_{\mathrm{atm}}(a)=F_a$ at every age, we can take $F_a$ outside the integral. The two exponentials multiply to $e^{-(k+\lambda)a}$. Because $k+\lambda>0$, this exponential equals one at age zero and tends to zero at infinite age. Therefore

\[
\begin{aligned}
H(u)
&=F_a k\int_0^\infty e^{-(k+\lambda)a}\,da\\
&=F_a k\left[-\frac{e^{-(k+\lambda)a}}{k+\lambda}\right]_{0}^{\infty}\\
&=F_a k\left(0+\frac{1}{k+\lambda}\right)
=\boxed{F_a\,\frac{k}{k+\lambda}} .
\end{aligned}
\]

For a class with $k=\lambda$, this gives $H=F_a/2$. For a faster class with $k=2\lambda$, it gives $2F_a/3$. For a slower class with $k=\lambda/2$, it gives $F_a/3$. Carbon in the faster class is replaced sooner and retains more of its initial radiocarbon.

### From one rate class to the whole soil

Write $L(x)=1/(1+e^{-x})$. Dividing the numerator and denominator of $k/(k+\lambda)$ by $k$ gives a convenient expression for the class response on the log-rate axis,

\[
\frac{H(u)}{F_a}=\frac{1}{1+\lambda/k}
=\frac{1}{1+e^{-(u-\ln\lambda)}}=L(u-\ln\lambda).
\]

The measured $F$ averages the class responses over **stored carbon**. Let $m$ be its mean log rate. The stored log rates have a normal distribution with center $m$ and width $\sigma$, as derived below. Write a draw from this distribution as $U=m+\sigma Z$, where $Z$ is standard normal. Substituting $U$ into $H(U)/F_a$ and averaging gives

\[
\boxed{\frac{F}{F_a}=E\left[L(m-\ln\lambda+\sigma Z)\right]} .
\]

The age integral has been evaluated. This remaining one-dimensional average runs over **log rates** and generally depends on both their center $m$ and their width $\sigma$.

### When the soil retains half the atmospheric radiocarbon

Consider any pair of rates $\lambda/r$ and $\lambda r$, with $r>1$. As in the example $r=2$ above, their radiocarbon contents add to $F_a$,

\[
H(\ln(\lambda/r))=\frac{F_a}{1+r},\qquad
H(\ln(\lambda r))=\frac{r F_a}{1+r}.
\]

Their log rates are $\ln\lambda-\ln r$ and $\ln\lambda+\ln r$. If the stored log rates are centered at $\ln\lambda$, matching intervals on the two sides contain equal carbon. Each pair then averages to $F_a/2$, and so does the whole stock, at any width. At fixed width, shifting the center higher raises every class response, and shifting it lower reduces every response. Thus $m=\ln\lambda$ is the unique center giving $F=F_a/2$.

**How does $m$ relate to the incoming rates?** The incoming log rate $u$ is normally distributed with center $\mu$ and width $\sigma$. Each class stores its annual input times its mean lifetime $1/k=e^{-u}$. Multiplying the incoming density by this weight adds $-u$ to its logarithm, so the log of the stored density is

\[
\ln p_{\mathrm{stored}}(u)=C-\frac{(u-\mu)^2}{2\sigma^2}-u ,
\]

where $C$ is constant across rates. This parabola has its peak where $-(u-\mu)/\sigma^2-1=0$, giving the center $m=\mu-\sigma^2$. Its quadratic coefficient is still $-1/(2\sigma^2)$, so the stored log rates are normal with the same width $\sigma$.

Substituting the stored-carbon center $m=\mu-\sigma^2$ and differentiating along this curve gives

\[
\mu-\sigma^2=\ln\lambda
\quad\Longrightarrow\quad
\boxed{\mu=\ln\lambda+\sigma^2}
\quad\Longrightarrow\quad
\left.\frac{d\mu}{d\sigma}\right|_{F=F_a/2}=2\sigma .
\]

### Why the slope is 5.65 at the reference soil

**1. Locate the reference soil.** Keep the atmosphere at $F_a=1$. Our 99 soils give a reference turnover time $T_0=14.574325$ years and a reference fraction modern $F_0=0.89544983$, or $0.89545$ rounded. Substituting $m=\mu-\sigma^2$ into the normal average gives

\[
F(\mu,\sigma)=E[L(\mu-\sigma^2-\ln\lambda+\sigma Z)] .
\]

Here $E$ means averaging over $z$ with the standard normal density, so $E[f(Z)]=\int_{-\infty}^{\infty} f(z)e^{-z^2/2}\,dz/\sqrt{2\pi}$. To find the point that reproduces both measurements, use the turnover equation from section 1, $\mu=\sigma^2/2-\ln T_0$. Substituting for $\mu$ leaves one unknown, the width $\sigma$,

\[
E\left[L\left(-\ln(\lambda T_0)-\frac{\sigma^2}{2}+\sigma Z\right)\right]=0.89544983 .
\]

Solving this equation numerically gives $\sigma_0=2.315530$. At this width the average is $E[L(3.659925+2.315530Z)]\approx0.89545$. The turnover equation gives the corresponding $\mu_0=0.001579$.

**2. Read the slope from two nearby fits.** From here on, allow turnover to vary. Choose a width just below or above $\sigma_0$. At each width, adjust $\mu$ in the normal average until it gives the same $F_0$.

| Width $\sigma$ | Mean $\mu$ giving the target | Soil fraction modern $F$ |
|---:|---:|---:|
| 2.314530 | −0.004066 | 0.89545 |
| 2.315530 | 0.001579 | 0.89545 |
| 2.316530 | 0.007226 | 0.89545 |

Across the two outer rows, $\sigma$ increases by $0.002$ and $\mu$ increases by $0.011292$. The slope through these points is $0.011292/0.002=5.646$, which rounds to **5.65**.

**3. Derive the tangent from the same average.** Fix one normal draw $Z$. Its class response is $L(x)$, where $x=\mu-\sigma^2-\ln\lambda+\sigma Z$. Each parameter changes the response through $x$. The chain rule multiplies the change in $x$ per unit change in the parameter by the slope of $L$ at that $x$. For $L(x)=1/(1+e^{-x})$, this slope is $L'(x)=e^{-x}/(1+e^{-x})^2=L(x)[1-L(x)]$. Write $w=L'(x)$.

**Change $\mu$ with $\sigma$ fixed.** Only the term $\mu$ in $x$ changes, so $\partial x/\partial\mu=1$. The chain rule gives

\[
\frac{\partial L(x)}{\partial\mu}
=\frac{dL}{dx}\,\frac{\partial x}{\partial\mu}
=w\cdot 1=w .
\]

**Change $\sigma$ with $\mu$ fixed.** Two terms in $x$ change. The derivative of $-\sigma^2$ is $-2\sigma$, and the derivative of $\sigma Z$ is $Z$ because we are holding the draw fixed. Therefore

\[
\frac{\partial x}{\partial\sigma}=-2\sigma+Z,\qquad
\frac{\partial L(x)}{\partial\sigma}
=\frac{dL}{dx}\,\frac{\partial x}{\partial\sigma}
=w(Z-2\sigma).
\]

**Average over the draws.** Since $F=E[L(x)]$ and the standard normal weights stay fixed, each bulk derivative is the average of the corresponding class derivatives,

\[
\begin{aligned}
\frac{\partial F}{\partial\mu}
&=E\left[\frac{\partial L(x)}{\partial\mu}\right]=E[w],\\
\frac{\partial F}{\partial\sigma}
&=E\left[\frac{\partial L(x)}{\partial\sigma}\right]
=E[w(Z-2\sigma)]=E[Zw]-2\sigma E[w].
\end{aligned}
\]

In the last step, $2\sigma$ is the same for every draw and comes outside the average. The slope $w$ depends on $Z$ through $x$, so $Zw$ is averaged as a product.

At the reference point, $x=3.659925+2.315530Z$. Using this $x$ to calculate $w$ and averaging over the standard normal gives $E[w]=0.06114956$ and $E[Zw]=-0.06206596$. The sensitivity to $\mu$ is therefore $0.06114956$. The sensitivity to $\sigma$ at fixed $\mu$ is $-0.06206596-2(2.315530)(0.06114956)=-0.34525327$.

To keep $F=F_0$, the two changes in $F$ must cancel. Setting their sum to zero and solving for the slope gives

\[
0=dF\approx 0.06114956\,d\mu-0.34525327\,d\sigma
\quad\Longrightarrow\quad
\boxed{\left.\frac{d\mu}{d\sigma}\right|_{F_0}\approx
\frac{0.34525327}{0.06114956}=5.64605\approx 5.65}.
\]

Of the $5.64605$, $2\sigma_0=4.63106$ keeps the mean stored log rate $m=\mu-\sigma^2$ fixed. The remaining $1.01499$ raises $m$ just enough to compensate for the drop in $F$ caused by widening the distribution at this soil.

## 3. Combine the slopes using the observed spread across soils

Across the 99 soils, the observed variances are $\operatorname{Var}(\ln T)=0.262735$ and $\operatorname{Var}(F)=0.002727485$. At the reference soil, the historical-atmosphere fit gives $\partial F/\partial\mu=0.10038779$ at fixed $\sigma$. To put the two spreads on the same scale, we divide each change in $F$ by this sensitivity. Its variance is therefore divided by the sensitivity squared, giving $v_T=0.262735$ and $v_F=0.002727485/(0.10038779)^2\approx0.270645$.

Treating turnover and radiocarbon changes as uncorrelated, turnover accounts for $v_T/(v_T+v_F)=49.3\%$ of the local variance in fitted $\sigma$. Radiocarbon accounts for the remaining $50.7\%$. Turnover variation alone follows the fixed-$F$ slope $b_F$, while radiocarbon variation alone follows the fixed-$T$ slope $b_T$.

Applying these historical weights to the two **constant-atmosphere slopes** derived above gives

\[
\frac{v_T}{v_T+v_F}\,b_F+\frac{v_F}{v_T+v_F}\,b_T
\approx 0.492585(5.64605)+0.507415(2.31553)\approx\mathbf{3.96}.
\]

For comparison, regressing $\mu$ on $\sigma$ in the 99 original fits gives an observed slope of **3.98**. [Numerical details and original fits](lognormal_mu_sigma_correlation_theory.md)

## 4. Turnover and radiocarbon isolines on the fitted soils

Each colored curve joins pairs of $\sigma$ and $\mu$ that give the same value of the labeled measurement. Both panels show the same 99 soil fits obtained with the historical atmospheric record. In panel B, the orange curves show what soil radiocarbon would be at those parameter values if the atmosphere had always been $F_a=1$.

![Turnover-time and soil-radiocarbon isolines over the fitted log rates.](../../../figures/experimental/lognormal_constraint_isolines.png)

The diamond marks the fixed-atmosphere reference soil in both panels. Starting at the diamond and moving a little to the right, follow the thick blue curve to keep $T=14.57$ years or the thick orange curve to keep $F=0.89545$. Their local slopes are **2.32** and **5.65**, respectively. The dashed line shows the observed slope of **3.98** across the soils.

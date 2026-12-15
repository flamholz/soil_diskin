# Mean and standard deviation of log rate in the bulk models

The plotted distribution is the **input-rate distribution**, defined by

\[
S(t)=\mathbb E[e^{-Kt}]=\int_0^\infty e^{-kt}p(k)\,dk.
\]

Thus \(p=\mathcal L^{-1}[S]\), as requested. It is not the steady-state
resident-carbon rate distribution, which is proportional to \(p(k)/k\).
Use natural logarithms and numerical rates in yr⁻¹ throughout; formally the
logarithm is \(\ln(K/k_{\rm ref})\), with \(k_{\rm ref}=1\;\mathrm{yr}^{-1}\).
Times in the expressions below are numerical values in years.

The survival definitions come directly from `PowerLawDisKin.s` and
`WeibullDisKin.s` in [continuum_models.py](../../../soil_diskin/continuum_models.py).
Write \(m=\mathbb E[\ln K]\) and \(s=\operatorname{SD}(\ln K)\), so that
the lognormal model has \(m=\mu\), \(s=\sigma\).

For either model, define the Mellin moment and log-rate cumulant generator

\[
M(q)=\mathbb E[K^q]=\mathbb E[e^{q\ln K}],\qquad C(q)=\ln M(q).
\]

Then \(m=C'(0)\) and \(s^2=C''(0)\). No numerical inverse Laplace transform
is needed to obtain these moments.

## Power law with exponent 1

Let \(a=t_{\min}>0\), \(b=t_{\max}>a\), and \(z=a/b\). The repository uses

\[
S(t)=e^{-t/b}\frac{a}{a+t}.
\]

The factor \(a/(a+t)\) is the Laplace transform of an exponential rate
distribution with density \(a e^{-ak}\). The factor \(e^{-t/b}\) shifts
that distribution to the right by \(1/b\). Consequently

\[
\boxed{p(k)=a e^{-a(k-1/b)}\mathbf 1_{k\ge 1/b}},
\qquad K=\frac1b+\frac Xa,\quad X\sim\operatorname{Exp}(1).
\]

This is a shifted exponential rate distribution, even though its survival
has a power-law regime in time.

Substituting \(u=ak\) gives

\[
M(q)=a^{-q}e^z\int_z^\infty u^q e^{-u}\,du
    =a^{-q}e^z\Gamma(1+q,z),
\]

where \(\Gamma(v,z)\) is the upper incomplete gamma function, using the
[NIST definition](https://dlmf.nist.gov/8.2.E2). Therefore the exact answers are

\[
\boxed{m=-\ln b+e^z E_1(z)},\qquad
\boxed{s=\left[\left.\frac{\partial^2}{\partial v^2}
                 \ln\Gamma(v,z)\right|_{v=1}\right]^{1/2}}.
\]

Here \(E_1(z)=\int_z^\infty e^{-u}\,du/u\), consistent with the
[NIST exponential-integral convention](https://dlmf.nist.gov/8.19).
For the mean, integration by parts gives
\(\partial_v\Gamma(v,z)|_{v=1}=e^{-z}\ln z+E_1(z)\).

An explicit form of the variance without shape derivatives is useful for
evaluation. Put \(R(z)=e^z E_1(z)\). Integration by parts of the second
log moment gives

\[
s^2=2e^z J(z)-R(z)^2,\qquad
J(z)=\int_z^\infty \frac{e^{-u}}u\ln\!\left(\frac uz\right)du.
\]

Expanding the lower incomplete gamma function around shape zero, or
integrating the exponential series, yields

\[
J(z)=\frac12\left[(\ln z+\gamma_E)^2+\frac{\pi^2}{6}\right]
       +\sum_{n=1}^{\infty}\frac{(-z)^n}{n!\,n^2}.
\]

Thus a fully explicit convergent-series expression is

\[
\boxed{s=\left\{
e^z\left[(\ln z+\gamma_E)^2+\frac{\pi^2}{6}
              +2\sum_{n=1}^{\infty}\frac{(-z)^n}{n!\,n^2}\right]
-\left[e^zE_1(z)\right]^2\right\}^{1/2}}.
\]

The script evaluates 24 series terms. Since this model requires \(0<z<1\),
the series remainder is less than \(1/(25!\,25^2)<1.1\times10^{-28}\);
floating-point roundoff dominates that truncation error. Independent density
integration checks the implementation, including ratios much smaller and
larger than those in the fitted data.

For \(z\to0\), the rate offset becomes negligible:

\[
m\longrightarrow-\ln a-\gamma_E,\qquad
s\longrightarrow\frac{\pi}{\sqrt6}\simeq1.28255.
\]

Moreover, adding a positive offset to an exponential variable contracts
pairwise differences of its logarithm, so the log variance cannot exceed
\(\pi^2/6\). The fitted ratios are only
\(2.32\times10^{-6}\le z\le1.525\times10^{-3}\), explaining why their
standard deviations are close to this upper limit.

## Hockey stick / stretched-exponential survival

To avoid confusing the fitted scale with the random rate, denote the CSV
column `k` by \(k_0\). The survival function is

\[
S(t)=\exp[-(k_0t)^\alpha],\qquad k_0>0,\quad0<\alpha\le1.
\]

For \(0<\alpha<1\) its inverse Laplace transform is a positive stable
rate distribution. The rate distribution itself is not Weibull; Weibull
describes the survival as a function of time. At \(\alpha=1\), the
distribution is a point mass at \(K=k_0\). Values \(\alpha>1\) do not
admit a nonnegative rate-mixture representation: their survival is not
completely monotone (its second derivative is negative near zero).
All 99 saved fits satisfy the valid domain: \(0.14048\le\alpha\le0.30481\).

For \(r>0\), use the gamma integral for \(K^{-r}\):

\[
\begin{aligned}
\mathbb E[K^{-r}]
&=\frac1{\Gamma(r)}\int_0^\infty t^{r-1}S(t)\,dt\\
&=k_0^{-r}\frac{\Gamma(r/\alpha)}{\alpha\Gamma(r)}
 =k_0^{-r}\frac{\Gamma(1+r/\alpha)}{\Gamma(1+r)}.
\end{aligned}
\]

Equivalently, near \(q=0\),

\[
M(q)=k_0^q\frac{\Gamma(1-q/\alpha)}{\Gamma(1-q)},\qquad
C(q)=q\ln k_0+\ln\Gamma(1-q/\alpha)-\ln\Gamma(1-q).
\]

Differentiating, with \(\psi(1)=-\gamma_E\) and
\(\psi_1(1)=\pi^2/6\), gives

\[
\boxed{m=\ln k_0+\gamma_E\left(\frac1\alpha-1\right)},\qquad
\boxed{s=\frac{\pi}{\sqrt6}\sqrt{\frac1{\alpha^2}-1}}.
\]

Here \(\gamma_E\simeq0.5772156649\) is the Euler–Mascheroni constant.
The derivative constants follow from the
[NIST digamma series](https://dlmf.nist.gov/5.7.E4).
Both moments of log rate are finite even though the ordinary mean rate
\(\mathbb E[K]\) diverges for \(\alpha<1\).

## Bulk results and interpretation

Use the saved central fits from `results/03_calibrate_models/`:

- Lognormal: `03b_lognormal_predictions_calcurve_python.csv` (current direct fits).
- Power law: `powerlaw_model_optimization_results.csv` (exponent 1).
- Hockey stick: `weibull_model_optimization_results.csv`.

These contain 99 matching bulk records at 74 distinct coordinates. The script
checks row counts and matching turnover/Fm, and coordinates where present,
against `results/all_sites_14C_turnover.csv`. All central parameter sets are
valid; no rows are excluded, no location averaging is performed, and no model
is refitted. The older experimental lognormal notebook reads the legacy
`03b_lognormal_predictions_calcurve.csv`; this comparison uses the current
Python calibration output consistently with the current bulk pipeline.

| Model | Pearson r | Spearman rho | Mean log-rate range | SD log-rate range |
|---|---:|---:|---:|---:|
| Lognormal | 0.9282 | 0.8716 | −2.720 to 3.715 | 1.807 to 3.142 |
| Power law, exponent 1 | 0.6939 | 0.6635 | −3.141 to 0.720 | 1.254 to 1.282 |
| Hockey stick | 0.9827 | 0.9700 | −0.881 to 11.077 | 4.007 to 9.039 |

The hockey-stick log moments show an even stronger positive association than
the lognormal parameters. The power-law correlation accompanies very little
variation in width. The panels therefore use separate axis limits and state
the power-law SD range explicitly; a similar-looking scatter slope does not
imply a similar magnitude of variation.

The current three-panel figure puts SD on the horizontal axis and mean on
the vertical axis, as requested. Its displayed OLS equations regress mean
on SD. The separate shuffle figure and report retain their original
SD-on-mean orientation; OLS slopes in opposite directions are not generally
reciprocals. The moment-comparison correlation CSV records both directions.

Color denotes each model's own mean age of resident carbon, using one common
logarithmic color scale. The ages are the saved lognormal `pred`, saved
hockey-stick `modeled_age`, and power-law \(A=b/R(z)-a\).

These are descriptive correlations of fitted parameters, not independent
evidence of a mechanistic relationship. Repeated locations and shared
calibration constraints matter. For example, at a fixed turnover time \(T\),

\[
m_{\rm LN}=\frac{s_{\rm LN}^2}{2}-\ln T,
\]

and for the hockey stick,

\[
m_{\rm H}=\ln\Gamma(1+1/\alpha)-\ln T
            +\gamma_E(1/\alpha-1).
\]

Thus fitting a relatively narrow range of turnover times already couples
mean and spread in those models. This comparison does not assume that their
rate distributions have the same shape just because their log moments can
be plotted on the same coordinates.

## Reproduction and outputs

```sh
.venv/bin/python notebooks/experimental/plot_bulk_log_rate_moments.py
.venv/bin/python -m pytest -q tests/test_bulk_log_rate_moments.py
```

The test checks the power-law moments and survival against direct integrals
of the exponential density, the zero-offset limit and scaling, the
hockey-stick moments against the explicit Levy density at \(\alpha=1/2\),
the single-rate limit at \(\alpha=1\), and invalid parameter domains.

- [Scatter plots (PNG)](../../../figures/experimental/bulk_log_rate_moments.png)
- [Vector figure (PDF)](../../../figures/experimental/bulk_log_rate_moments.pdf)
- [Vector figure (SVG)](../../../figures/experimental/bulk_log_rate_moments.svg)
- [Per-record moments and fitted parameters (CSV)](../../../figures/experimental/bulk_log_rate_moments.csv)
- [Correlation summary (CSV)](../../../figures/experimental/bulk_log_rate_moments_correlations.csv)
- [Reproduction script](../../../notebooks/plot_bulk_log_rate_moments.py)

The subsequent [1,000-shuffle refitting experiment](bulk_log_rate_shuffle.md)
tests whether the strong lognormal and hockey-stick correlations and their
slopes require the original turnover–radiocarbon pairing.

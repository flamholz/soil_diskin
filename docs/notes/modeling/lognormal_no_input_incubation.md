# Constraining the lognormal Diskin model with a no-input incubation

Date: 2026-09-24. This is a derivation for the existing model, not a fit to incubation observations.

## Model and assumptions

The repository defines `mu` and `sigma` for the **input** distribution of first-order rates, not the distribution of rates in resident carbon. See [lognormal.py](../../../soil_diskin/experimental/lognormal.py), [layered_lognormal.py](../../../soil_diskin/layered_lognormal.py), and [CONTEXT.md](../../../CONTEXT.md).

Let the pre-incubation input be constant, I0, and let p(k) be a lognormal density with ln(k) ~ N(mu, sigma²). Rates k and all times must use the same units (years in the repository). Assume carbon stocks were at steady state, all modeled losses are CO₂ respiration, external carbon inputs stop at t=0, and rates initially remain unchanged. Carbon stock steady state does **not** imply radiocarbon steady state: the atmospheric bomb history must still be propagated.

For density of carbon stock per unit k,

$$
c(k,0)=\frac{I_0p(k)}{k},\qquad
c(k,t)=\frac{I_0p(k)}{k}e^{-kt}.
$$

Consequently,

$$
C(t)=I_0\int_0^\infty\frac{p(k)}{k}e^{-kt}\,dk,
\qquad R(t)=I_0\int_0^\infty p(k)e^{-kt}\,dk.
$$

Writing tau = C0/I0 = exp(-mu + sigma²/2), this gives

$$
R(0)=I_0,\qquad \frac{R(t)}{C_0}=\frac{1}{\tau}E_p[e^{-kt}].
$$

Thus the normalized respiration curve is the Laplace transform of the input-rate distribution. The resident log-rate distribution instead has mean mu - sigma² and standard deviation sigma.

## Exact connection to the existing new-carbon prediction

The cumulative carbon respired after shutting off inputs is

$$
Q(0,t)=C_0-C(t)
=I_0\int_0^\infty\frac{p(k)}{k}(1-e^{-kt})\,dk.
$$

This equals the stock accumulated from an empty system with the same constant input, already computed by `diskin_C_of_t`. Therefore

$$
\frac{Q(0,t)}{C_0}=f_{\rm new}(t),\qquad
\frac{R(t)}{C_0}=\frac{d f_{\rm new}}{dt}.
$$

The first equality follows from steady state and linearity. The experimental interpretation differs: incubation measures loss of initially resident carbon, whereas the existing f_new calculation measures replacement under continued input.

## What respiration alone could identify in the ideal limit

With measured C0 and a perfectly resolved initial flux and slope,

$$
\tau=\frac{C_0}{R(0)},\qquad
s=-\frac{R'(0)}{R(0)}=E_p[k]=e^{\mu+\sigma^2/2},
$$

so

$$
\sigma^2=\ln(\tau s),\qquad
\mu=\frac{\ln s-\ln\tau}{2},\qquad
\bar a_{\rm stock}=\tau e^{\sigma^2}=\tau^2s.
$$

These are structural-identifiability statements under the assumed model, not promises of precise experimental estimates. The instantaneous initial slope emphasizes the very fast tail and can be missed by finite sampling or confounded with handling transients. Fit the measured interval responses rather than estimating a noisy derivative. Short incubations poorly resolve classes with k*T much less than one. A fitted lognormal slow tail can look precise because its shape is imposed, even when it is weakly observed.

## Respired radiocarbon

Let T0 be the collection date and A(T0-a) the fraction-modern history of carbon entering the modeled soil. A may include an independently specified delay between atmospheric fixation and soil entry. For the simplest immediate-input model, it is the atmospheric history in a consistent isotope convention. With lambda = 1/8267 yr⁻¹ as in this repository, the initial fraction modern of rate class k is

$$
q_0(k)=k\int_0^\infty A(T_0-a)e^{-(k+\lambda)a}\,da.
$$

This is the existing `LayerLognormal.radio_response` when its atmosphere is aligned to T0. After input cessation,

$$
F_R(t)=e^{-\lambda t}
\frac{\int_0^\infty p(k)e^{-kt}q_0(k)\,dk}
{\int_0^\infty p(k)e^{-kt}\,dk}.
$$

Bulk-soil radiocarbon has a different weighting:

$$
F_{\rm bulk}(0)=\frac{1}{\tau}\int_0^\infty\frac{p(k)}{k}q_0(k)\,dk.
$$

Do not use `lognormal_radiocarbon` directly as an efflux prediction; it predicts the bulk stock. Respiration and bulk radiocarbon are complementary because slow classes accumulate stock while faster classes contribute disproportionately to flux. The bomb curve also means isotope values and their incubation trajectories need not be monotonic functions of carbon age.

## Fit collection intervals, not midpoints

For a collection interval [a,b], fit total evolved carbon

$$
Q_{a,b}=I_0\int_0^\infty\frac{p(k)}{k}(e^{-ka}-e^{-kb})\,dk
$$

and the flux-weighted radiocarbon result

$$
\overline F_{a,b}\simeq
\frac{\int_a^b R(t)F_R(t)\,dt}{Q_{a,b}}.
$$

This last approximation neglects radioactive decay between gas emission and a common collection/measurement time, negligible over ordinary incubation windows. If needed, the exact numerator at collection time b is the integral of R(t) F_R(t) exp[-lambda(b-t)]. Correct all samples to a consistent reporting convention and measurement date.

The approximate window calculation still includes decay in the soil via F_R(t). If samples are collected to a fixed carbon-mass threshold, the stopping time becomes informative; predict accumulated carbon at each actual recorded boundary. A plain average of fraction-modern values, or evaluation at the midpoint, need not match the trapped sample. Avoid counting both a flux series and its cumulative sum as independent data without their covariance.

## Laboratory rate changes

The least elaborate extension is a common rate multiplier alpha, with field k mapped to alpha*k in the lab:

$$
R_{\rm lab}(t)=\alpha I_0\int_0^\infty p(k)e^{-\alpha kt}\,dk,
$$

$$
F_{R,\rm lab}(t)=e^{-\lambda t}
\frac{\int p(k)e^{-\alpha kt}q_0(k)\,dk}
{\int p(k)e^{-\alpha kt}\,dk}.
$$

Retain field k in q0: the initial isotope composition reflects field history. Respiration alone then constrains mu + ln(alpha), rather than separately identifying field mu and alpha; C0/R_lab(0) = tau_field/alpha. Initial and subsequent isotope observations can supply independent information on field history, but identifiability must be checked with the actual noise and atmospheric curve. Pool-specific accessibility changes cannot generally be represented by one alpha.

The proposed paper is direct evidence for this issue: drying and rewetting can alter the carbon sources contributing to respiration, with effects persisting beyond the first flush. Its control/treatment design should guide interpretation, rather than treating all laboratory fluxes as field rates. [Beem-Miller et al., 2021](https://doi.org/10.1029/2020JG006119)

Pre-incubation or refrigerated storage is also part of the initial-condition problem. If inputs have already stopped before the first measurement, propagate depletion from that earlier time. Do not reset to steady state after discarding a flush.

## Practical inference and connection to this repository

- Measure initial organic carbon, a respiration time series, and radiocarbon of successive collection windows. Add initial bulk-soil radiocarbon to constrain carbon contributing weakly to the short-term flux.
- Compare predictions under plausible parameter sets with full procedural isotope uncertainty and gas-mass requirements before selecting windows. Use profile likelihood or synthetic recovery to check whether mu, sigma, and any alpha are distinguishable. A good fit alone does not establish this.
- Current `load_atm14c` filters to years before 2000 and the inspected CSV extends only to 2013. A fit to 2011, 2019, or a new incubation needs a collection-date-aligned atmospheric/input history, including the intervening years. Do not silently reuse the 2000 curve.
- For the active independent-layer model, fit depth-resolved samples. For a composite core, sum layer fluxes and use their flux-weighted isotope mixture; a mixture of layer lognormals is not generally one lognormal.
- Laboratory rates from other soils can size an experiment but cannot calibrate the user's specific cores without their own observations and initial carbon stocks.

Rate-based collection calculations are recorded separately in [the paper data note](../beem_miller_2021_incubation_rates.md).

The short-window isotope contrast may be small: Beem-Miller et al. reported an overall first-to-second enclosure difference of about 2 per mil (95% CI -1 to 5), excluding one outlier, with a larger significant change in one grassland control group. Such contrasts can be difficult to resolve on individual samples at typical SCAR precision of approximately 5–10 per mil. This does not make the isotope observation uninformative: its absolute level, its contrast with bulk soil, and longer-term evolution can still add constraints. It does mean that prospective recovery should use realistic small temporal contrasts, not assume a large age signal appears simply because respiration declines. [Paper, section 3.2](https://doi.org/10.1029/2020JG006119), [SCAR October 2025 datasheet](https://www.ppqsense.com/downloads/C14-SCAR-Datasheet.pdf)

## Numerical check

Using existing helpers, the Q/C0 = f_new identity was checked at 1, 10, and 100 days for (mu,sigma) = (-3,1), (0,2), and (2,3). Maximum absolute discrepancy was 1.6e-15. A central difference of `diskin_C_of_t` agreed with an independent Gaussian-space integral for respiration to relative error below 2.8e-10. The moment formulas recovered all three input parameter pairs. These checks verify the derivation's connection to the code; they do not establish parameter recovery under measurement noise.

## What radiocarbon adds when incubation is limited to one year

For an individual component of a mixture, R_k(t)/R_k(0) = exp(-kt). Over an experiment of length T, classes with kT much less than one contribute almost constant flux. Their amplitudes can constrain products of stock and rate, but their weak curvature offers little leverage to separate those quantities or distinguish rates within the slow tail.

Radiocarbon uses the history preceding the experiment. As a deliberately simplified illustration, assume carbon input always had fraction modern one, no bomb pulse, unchanged rates, and steady stocks. A rate class with characteristic time tau_k = 1/k then has

$$
F_k(0)=\frac{k}{k+\lambda}=\frac{1}{1+\tau_k/8267}.
$$

| Component characteristic time | Decline of its respiration in one year | Initial fraction modern in this simplified history |
|---|---:|---:|
| 100 years | 0.995% | 0.9880 |
| 1,000 years | 0.09995% | 0.8921 |
| 10,000 years | 0.01000% | 0.4526 |

These are calculated illustrations for components, not predictions for an actual modern soil, and not a demonstration that single-pool models with known stock and flux are ambiguous. Real inversion must use the actual atmospheric/input history. In particular, bomb radiocarbon changes the relationship for decadal-to-centennial components.

The 100-year and 1,000-year components differ by about 96 per mil in F*1000 despite both having little one-year curvature. Thus isotope information need not vary during the incubation to add a constraint. Radioactive decay over the incubation year itself is only about 0.121 per mil; the useful contrast is primarily inherited.

Flux dilution limits the benefit. Holding the contribution of all other components fixed, a component supplying a fraction w of the collected carbon produces only w times its endmember isotope contrast in the mixture. A 96-per-mil endmember difference becomes 9.6 per mil at w=0.10, or 0.96 per mil at w=0.01. These are sensitivity examples, not detection thresholds: uncertainty in young endmembers, mixing fractions, isotope measurement, and preparation all matter. SCAR's typical 5–10-per-mil precision does not guarantee resolution of the smaller examples.

For the lognormal model, an extra independent isotope observation can narrow mu and sigma and thereby narrow predictions for the slow tail. How much it helps cannot be calculated from the one-year duration alone. Tight slow-tail intervals obtained under a two-parameter lognormal can partly reflect the assumed link between fast and slow rates. Evaluate the improvement in target quantities such as C(100 yr)/C0, C(1000 yr)/C0, or resident mass in classes with tau_k > 100 yr, with the same initial-stock information, laboratory-rate assumptions, and realistic observation errors in both rate-only and joint fits.

Bulk and respired radiocarbon complement each other: in a two-pool Bayesian calibration, Ahrens et al. found the old pool primarily constrained by bulk-SOC radiocarbon and the young pool primarily by respiration radiocarbon. That result is not a one-year incubation comparison or a test of this lognormal model, but supports including initial bulk radiocarbon when the goal is long-term persistence. [Ahrens et al., 2014](https://bg.copernicus.org/articles/11/2147/2014/)

Late incubation windows can increase the relative contribution of slower classes as faster classes diminish, although extremely slow classes can remain a negligible fraction of flux throughout the year. Use longer late collection intervals if needed for gas mass, while preserving the interval-integrated observation model. No numerical posterior-recovery experiment has yet established the size of the uncertainty reduction for the user's samples.

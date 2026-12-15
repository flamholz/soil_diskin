# Radiocarbon information beyond a one-year respiration record

Research date: 24 September 2026. Question: does natural-abundance radiocarbon of respired CO₂ improve inference about slow decomposition, beyond respiration rates measured for at most one year?

**Assessment:** published inversions support the additional information in radiocarbon, but neither study below directly tests a one-year, no-input incubation with an input-lognormal distribution of decay rates. They support the principle and the distinction between stock and flux constraints; the benefit for this model requires its own sensitivity/identifiability calculation.

## 1. Ahrens et al. (2014): distinguish what stock and flux radiocarbon constrain

Use the **final publication**, not its 2013 discussion preprint: [Bayesian calibration of a soil organic carbon model using Δ¹⁴C measurements of soil organic carbon and heterotrophic respiration as joint constraints](https://bg.copernicus.org/articles/11/2147/2014/), DOI 10.5194/bg-11-2147-2014.

Their two-pool model was calibrated at three forests. The sequence was SOC stock → add stock Δ¹⁴C → add respiration Δ¹⁴C → add respiration flux (Table 2). Therefore, this is not a respiration-only versus respiration-plus-radiocarbon experiment.

Stock plus stock Δ¹⁴C reduced the old-pool decomposition-rate interquartile range by **88–95% relative to its prior**. Adding respiration Δ¹⁴C chiefly improved the young-pool rate; the reported **20–96%** reduction also uses a prior-relative IQR definition (Eq. 23), not an incremental reduction against the preceding fit. Old-pool information chiefly came from stock Δ¹⁴C.

With all constraints, inferred old-pool turnover times were **377 ± 61**, **313 ± 66**, and **184 ± 42 years** (mean ± SD; Coulissenhieb, Solling, Howland). The young pool contributed most respiration but less than 10% of SOC stock. These final-paper values differ from the preprint.

Evidence locations: Table 2; Eq. 23; §3.1; §3.3; conclusions 4–5. [Final PDF](https://bg.copernicus.org/articles/11/2147/2014/bg-11-2147-2014.pdf)

## 2. Braakhekke et al. (2014): quantitative comparison with and without radiocarbon

[The use of radiocarbon to constrain current and future soil organic matter turnover and transport in a temperate forest](https://doi.org/10.1002/2013JG002420) estimated eleven SOMPROF parameters using stock, profile, respiration, and transport observations, with versus without **both bulk and respiration radiocarbon**.

Adding radiocarbon changed the mean slowest-pool decomposition coefficient from **5.7 × 10⁻³ to 4.4 × 10⁻⁴ yr⁻¹**. The coefficient of variation of that rate and its formation-transfer coefficient decreased by about **a factor of two** (§3.1.1). Thus, stock/flux data could fit a substantially faster slow pool until radiocarbon supplied an independent constraint.

The comparison cannot attribute this improvement to respired radiocarbon alone: 112 bulk-soil radiocarbon observations and four respiration-radiocarbon observations were added together (Table 1). Predictive uncertainty did not uniformly decrease: total future-stock uncertainty decreased only slightly, while uncertainty for individual depth compartments increased. These results support complementary information, not a guaranteed precision gain for every model output.

## Implication for the proposed experiment — inference

A short experiment can measure carbon carrying a long pre-incubation isotope history. However, the measured gas weights that history by **carbon actually respired**, so a slowly decomposing component with little measurable contribution remains difficult to identify. A fitted lognormal family may connect its observable region to its slow tail; tail constraints then partly depend on that imposed shape.

For a long-timescale objective, measure initial SOC mass and bulk-soil Δ¹⁴C alongside repeated flux and respired Δ¹⁴C. Evaluate their incremental information separately: rate-only; rate + respired Δ¹⁴C; then add bulk Δ¹⁴C. Compare uncertainty in scientifically relevant tail quantities and predictions, as well as in the two lognormal parameters. Neither cited paper supplies a numerical uncertainty reduction transferable to the user's one-year design.

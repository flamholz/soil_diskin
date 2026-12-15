# C14-SCAR for natural-abundance radiocarbon in soil-incubation CO₂

Research date: 24 September 2026. Scope: measuring the radiocarbon composition of emitted CO₂ to constrain the ages/sources of respired carbon, without an enriched tracer.

## Feasibility and present limits

**Feasible in principle, provided enough respired CO₂ can be collected and purified.** C14-SCAR measures radiocarbon in CO₂; respiration already supplies that chemical form. The manufacturer's environmental workflow accepts externally extracted CO₂ followed by purification. This supports a collection-and-analysis workflow, rather than assuming that raw incubation headspace can be continuously fed into the instrument. [ppqSense environmental application](https://www.ppqsense.com/solutions/radiocarbon/applications/environment/)

The **1 October 2025 datasheet** specifies these values for the current commercial instrument:

| Parameter | Published value |
|---|---|
| Carbon mass | 1.5 mg minimum; 2 mg typical |
| Precision at 15 minutes | 2 pMC typical; 1 pMC minimum listed |
| Precision at 60 minutes | 1 pMC typical; 0.5 pMC minimum listed |
| Precision at 240 minutes | 0.5 pMC typical; 0.3 pMC minimum listed |
| Best overall accuracy | 0.5 pMC typical; 1 pMC maximum |
| N₂O in sample | 5 ppb typical; 10 ppb maximum |

These are manufacturer specifications, not demonstrated full-procedure uncertainties for soil incubations. Earlier 6–8 mg descriptions should not be treated as the current requirement. Carbon mass means carbon in the collected CO₂, not soil mass or CO₂ mass. [Current C14-SCAR datasheet](https://www.ppqsense.com/downloads/C14-SCAR-Datasheet.pdf)

As a planning calculation, a core emitting 1 mg CO₂–C per day requires two days to supply 2 mg C at 100% recovery; at lower recovery it takes longer. Such collection integrates respiration across the interval. The optical measurement time does not determine the experiment's achievable time resolution.

A 2025 original study demonstrates SCAR on externally collected ambient-air CO₂ after purification, including removal of water and N₂O. The laboratory configuration can operate with about 1 mg C; an atmospheric example used 4.5 mg C and 90-minute integration for approximately 0.5 pMC precision. Independent δ¹³C measurement is needed for conventional fractionation-normalized reporting. The experimental configuration and commercial datasheet must remain distinct. [Guan et al., 2025](https://www.cambridge.org/core/journals/radiocarbon/article/laser-spectroscopy-a-potential-versatile-solution-for-radiocarbon-analyses/1F947A0A2AA8F51A3B9B62F092F16039)

**Unknown:** focused searches did not identify a published C14-SCAR demonstration specifically on soil-incubation respired CO₂. Therefore, this is a supported adaptation to validate, not an established soil-specific SCAR protocol. Ordinary stable-isotope CRDS and two-color radiocarbon CRDS are not evidence of a C14-SCAR deployment.

## Established soil sampling methods

Scheibe et al. incubated soil in 1,050 mL jars, flushed with synthetic air to remove initial atmospheric CO₂, and monitored accumulation. They transferred headspace to a 400 mL evacuated sampling canister once approximately 1 mg CO₂–C accumulated; samples with about 0.5 mg C were extracted directly from the jar. CO₂ was trapped using liquid nitrogen and graphitized for AMS. This is direct precedent for the biological experiment and gas collection, although SCAR would require its own validated purification and inlet handling. Their soils were carbonate-free. [Scheibe et al., 2023, section 2.7](https://bg.copernicus.org/articles/20/827/2023/)

Molecular-sieve cartridges are another demonstrated means of collecting soil-respired CO₂. A passive sampling study recovered representative radiocarbon samples despite a small stable-isotope fractionation that must be accounted for in normalization. Compatibility with SCAR purification, quantitative recovery, and cartridge blanks still needs testing. [Garnett et al., 2009](https://doi.org/10.1016/j.soilbio.2009.03.024)

Atmospheric CO₂ remaining in the headspace, leaks, and collection-line carbon mix with the respired signal. A primary soil study explicitly corrected atmospheric mixing, propagated the correction uncertainty, tested canisters for leakage, and passed standards through its preparation line. This supports CO₂-free starting air, blank chambers, leak tests, and process standards for a SCAR pilot. Report both CO₂ flux and the radiocarbon composition over the same collection interval. [Vaughn and Torn, 2018, sections 3.4–4.1](https://essd.copernicus.org/articles/10/1943/2018/essd-10-1943-2018.html)

## What the radiocarbon result means

The output constrains a mixture of carbon sources and ages. It is not automatically the average age of the entire soil carbon stock, nor a uniquely determined mean age of emitted carbon. Atmospheric bomb radiocarbon and mixed source pools require an atmospheric input history and explicit turnover/mixing assumptions. Trumbore's original comparison shows respiration disproportionately samples faster-cycling carbon compared with the bulk stock. [Trumbore, 2000](https://doi.org/10.1890/1051-0761(2000)010[0399:AOSOMA]2.0.CO;2)

Carbonate-bearing soils need particular care: inorganic carbon exchange can influence emitted CO₂ and its isotopic signature. A 2026 incubation experiment measured biotic and abiotic CO₂ exchange and identified potential inorganic-carbon effects. It used **AMS for ¹⁴C and Picarro CRDS for ¹³C**, not C14-SCAR. Characterize carbonate content and account for abiotic contributions before assigning radiocarbon-depleted CO₂ entirely to old organic matter. [OASIS study, 2026](https://pubs.acs.org/doi/10.1021/acs.est.5c10776)

## AMS benchmark and recommended pilot

NOSAMS recommends 1 mg extracted C, routinely accepts 0.020–1 mg C, and cautions that small samples incur greater blank/counting uncertainty. Its routine precision is 3–4‰ for near-modern samples above 250 µg C. Thus AMS can provide a useful lower-mass, higher-precision benchmark; approximately 1 pMC is 10‰ in fraction-modern units. [Sample requirements](https://www2.whoi.edu/site/nosams/sample-requirements/standard-ams-analysis/), [reported precision](https://www2.whoi.edu/site/nosams/about/)

**Practical inference:** run a small paired SCAR–AMS pilot before designing the whole study around SCAR. Determine recovered C per core per interval, blank contributions, δ¹³C normalization, repeatability, and the smallest biologically meaningful difference. Confirm the actual instrument's gas purity, dead volume, sample recovery, throughput, and validated uncertainty. These presently remain unknown for the user's soils and intended time resolution.

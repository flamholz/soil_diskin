# Barré et al. (2010), Table 1

`table1.csv` is Table 1 ("Selected site characteristics") of Barré et al. (2010),
Quantifying and isolating stable soil organic carbon using long-term bare fallow
experiments, Biogeosciences 7, 3839-3850, https://doi.org/10.5194/bg-7-3839-2010
(CC BY 3.0). Transcribed on 2026-12-16 from the text of the published PDF (SHA-256
24193330908c455cb7e1203ede2aa0f4ef409dfb72ab233770c939732700f118) and transposed to
one row per site. `experiment_start_year` and `first_sample_year` are not in Table 1;
they come from the text (below). The paper has no supplement.

- Other values are as printed. Coordinates are kept as text because the notation is not
  consistent (Rothamsted's 51°82 cannot be degrees and minutes) and its longitude is
  printed as E; the field is west of Greenwich. Use the coordinates of the
  Fujisaki et al. (2026) dataset instead.
- `dates_as_printed` is the table's "Dates" row, which the paper does not define and
  which is not consistent: it is the first sample at Kursk (1965; the experiment
  started in 1964) but the start of the experiment at Versailles (1928; sampled since
  1929). `end_year` is the end of that range, blank where it is open.
- `experiment_start_year` and `first_sample_year` (blank: not stated) are from the site
  descriptions, section 2.1, pp. 3840-3843:

  | Site | Experiment start | First sample |
  |---|---|---|
  | Askov B3, B4 (2.1.1) | 1956, bare fallow "initiated in 1956" | not stated; sampled every spring |
  | Grignon (2.1.2) | 1959, 36-plot experiment "started in 1959" | 1959, from a later mention of samples taken "at Grignon in 1959" |
  | Kursk (2.1.3) | 1964, "start of the experiment in 1964" | 1965, samples "collected in 1965 and 1970" |
  | Rothamsted (2.1.4) | 1959, bare fallow "started in December 1959" | 1959, December, "immediately before the site was first ploughed" |
  | Ultuna (2.1.5) | 1956, experiment "started in 1956" | 1956, soil C analyzed "from 1956 to 1983" |
  | Versailles (2.1.6) | 1928, 42-plot experiment "initiated in 1928" | 1929, "sampled regularly since 1929" |

  At Grignon, Ultuna and Versailles the start is that of the whole experiment; the
  paper does not date the bare-fallow plots separately. For Versailles the paper also
  gives a bulk density "in 1928" that it elsewhere says was measured in 1929.
- `*_bulk_density_source`: measured (footnote a) or estimated (footnote b).
- `soil_mass_t_ha`: soil mass used for the C stocks. Stocks are on an equivalent soil
  mass; `*_uncertainty` is the printed ± value (none for Kursk), which the paper says
  derives from the uncertainty of the SOC concentrations.
- `p_over_pe`: annual precipitation / potential evaporation.

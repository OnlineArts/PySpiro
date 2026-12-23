# pyspiro (R)

R interface to the Python package
[**pyspiro**](https://github.com/OnlineArts/PySpiro): lung function reference
equations for spirometry, static lung volumes, diffusion capacity,
oscillometry and multiple breath washout, together with severity classifiers
and physiological quotients.

> [!WARNING]
> **For research use only.** pyspiro must not be used as a clinical decision
> support tool, for diagnosis or for any medical purpose.

* **Complete:** all reference equations (GLI 2012, GLI global/Bowerman 2022,
  GLI 2017 DLCO, GLI 2021 volumes, NHANES III, and about 30 more), all
  classifiers (ATS/ERS 2022, GOLD, BODE, GAP, ...) and quotients of pyspiro.
* **Fast:** a whole cohort, and several parameters at once, go to pyspiro's
  vectorised implementation in a single call. 100 000 patients take well
  under a second.
* **R-friendly:** data frames in and out, column names or vectors as
  inputs, sex labels such as `"male"`, missing values handled row by row,
  results appended to your data if you like.
* **No Python setup:** the Python dependency is provisioned automatically by
  [reticulate](https://rstudio.github.io/reticulate/) on first use.

## Installation

```r
install.packages("pyspiro")
```

That is all. The first call that needs Python creates a cached environment
with the matching version of the Python package pyspiro (internet access is
needed once). For a persistent environment, servers, Shiny/Posit Connect,
Docker, HPC, offline machines, proxies and troubleshooting, see
`vignette("setup")`.

## Documentation

* `vignette("pyspiro")`: getting started
* `vignette("workflows")`: use cases: from raw laboratory data to ATS/ERS
  interpretation, race-specific vs. race-neutral equations, sensitivity
  analyses across equations, lung volumes and diffusion, patients outside an
  equation's age range, reproducible reporting
* `vignette("setup")`: installation and Python configuration
* `?spiro_compute` and the other help pages; `spiro_doc("GLI_2012")` for the
  population, units, codes and citation of each equation

## Usage

```r
library(pyspiro)

cohort <- data.frame(
  sex = c(1, 0, 1), age = c(45, 62, 30), height = c(175, 162, 181),
  ethnicity = 1, fev1 = c(2.8, 1.9, 4.1), fvc = c(3.9, 2.6, 5.0)
)

# % predicted, z-scores, LLN and ULN for two parameters in one call
spiro_compute(cohort, "GLI_2012", c(FEV1 = "fev1", FVC = "fvc"),
              ethnicity = "ethnicity")
#>   FEV1_percent FEV1_zscore FEV1_lln FEV1_uln FVC_percent FVC_zscore  FVC_lln  FVC_uln
#> 1        71.12  -2.2239923 3.104178 4.734513       78.99 -1.6413842 3.897730 5.988075
#> 2        78.41  -1.4293751 1.819269 3.004287       84.38 -1.0288914 2.318979 3.878738
#> 3       102.90   0.2167818 3.085620 4.848494      104.01  0.3108525 3.795094 5.830931

# Race-neutral GLI global, predicted values, appended to the data
spiro_compute(cohort, "BOWERMAN_2022", c(FEV1 = "fev1"),
              metrics = c("zscore", "predicted"), append = TRUE)

# The same parameter across all equations that define it
spiro_compare(cohort, "FEV1", value = "fev1")

# ATS/ERS 2022 interpretation from z-scores
spiro_classify(classifier = "ATS_ERS_2022",
               FEV1_z = c(-2.5, 0.2), FVC_z = c(-2.0, 0.1), FEV1FVC_z = c(-2.2, 0.3))

# Physiological quotients
spiro_quotient(cohort, c(FEV1 = "fev1"), metrics = c("quotient", "band"))

# Centile curves
plot(spiro_centiles("GLI_2012", "FEV1", sex = 1, height = 175, ethnicity = 1))
```

| Function | Purpose |
|---|---|
| `spiro_compute()` | percent predicted, z-score, LLN, ULN, predicted value |
| `spiro_compare()` | one parameter across many equations |
| `spiro_classify()` | severity classifiers and clinical scores |
| `spiro_quotient()` | physiological quotients (Knox-Brown 2026, Miller 2010) |
| `spiro_centiles()` | centile curves across age, with `plot()` method |
| `spiro_lms()` | L, M, S of LMS equations |
| `spiro_equations()`, `spiro_parameters()`, `spiro_classifiers()`, `spiro_doc()` | what is available, conventions, citations |
| `spiro_object()`, `pyspiro_module()` | the underlying Python objects |

## Versioning

Version numbers are shared with the Python package: R **pyspiro 1.0.2** uses
exactly Python **pyspiro 1.0.2** from PyPI, and so on. Fixes to the R side
only are released as `X.Y.Z.N` (e.g. 1.0.2.1) and keep using Python X.Y.Z.
`pyspiro_version()` reports the Python version in use.

## Conventions

Sex 0 = female, 1 = male; age in years; height in cm; weight in kg; measured
values in their natural units. Ethnicity codes are equation-specific (see
`spiro_doc("GLI_2012")`). FEV1/FVC is a fraction (0–1) for the LMS
equations and a percentage for some regression equations, as documented per
equation.

## Citation

```r
citation("pyspiro")
```

Hendrik Pott, Roman Martin. pyspiro. doi:10.5281/zenodo.15519193

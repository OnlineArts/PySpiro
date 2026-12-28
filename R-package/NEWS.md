# pyspiro 1.0.3
* Uses Python pyspiro 1.0.3, which corrects several reference equations:
  * `DESAI_2016`: coefficients for FEF25-75 and FEF50.
  * `WARWICK_1980`: FEF75 coefficient for females.
  * `ECCS_1993`: ages 18-25 now use the prediction for age 25 for all
    parameters in both sexes.
  * `HANKINSON_1999`: minimum height for African American women is 136 cm.

# pyspiro 1.0.2

* Initial CRAN release: R interface to the Python package pyspiro 1.0.2.
* `spiro_compute()` evaluates several parameters of a reference equation for
  whole cohorts in one vectorised call (percent predicted, z-score, LLN, ULN,
  predicted value), with tolerant handling of missing values.
* `spiro_compare()` compares a parameter across equations for a cohort.
* `spiro_classify()` applies the severity classifiers and scores row-wise.
* `spiro_quotient()` computes physiological quotients.
* `spiro_centiles()` and its `plot()` method draw centile curves.
* `spiro_lms()`, `spiro_sats_correct()`, catalogue functions
  (`spiro_equations()`, `spiro_parameters()`, `spiro_classifiers()`,
  `spiro_quotients()`, `spiro_doc()`) and direct access to the Python objects
  (`pyspiro_module()`, `spiro_object()`).
* `spiro_equations()` reports the units of the parameters, the parameters
  that need body weight and the age range of every equation;
  `spiro_parameters(equation, units = TRUE)` lists the units of one equation.
  `spiro_classifiers()` marks experimental classifiers.
* A ratio that looks like the wrong scale (e.g. RV/TLC as 0.42 where a
  percentage is expected) gives a warning.
* The Python dependency is declared with `reticulate::py_require()` and
  provisioned automatically.
* Versions correspond: R pyspiro X.Y.Z pins Python `pyspiro==X.Y.Z`; R-only
  fixes are released as X.Y.Z.N. A different Python version in a
  user-managed environment gives a warning.
* Three vignettes: getting started, use cases (`vignette("workflows")`) and
  installation/Python setup (`vignette("setup")`).

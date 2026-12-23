# Tests that need Python never run on CRAN (no network, no Python
# provisioning on check machines) and are skipped where pyspiro is missing.
skip_if_no_pyspiro <- function() {
  testthat::skip_on_cran()
  if (!pyspiro_available(initialize = TRUE)) {
    testthat::skip("Python package 'pyspiro' not available")
  }
}

cohort <- function() {
  data.frame(
    sex = c(1, 0, 1, 0, 1),
    age = c(45, 62, 30, 25, 70),
    height = c(175, 162, 181, 168, 170),
    ethnicity = c(1, 1, 2, 3, 4),
    weight = c(80, 65, 90, 58, 75),
    fev1 = c(2.8, 1.9, 4.1, 3.2, 2.1),
    fvc = c(3.9, 2.6, 5.0, 3.8, 3.2)
  )
}

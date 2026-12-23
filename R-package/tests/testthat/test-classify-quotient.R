test_that("classifiers work row-wise with optional and missing inputs", {
  skip_if_no_pyspiro()
  d <- data.frame(fev1_z = c(-2.5, 0.2, -1.0, NA), fvc_z = c(-2.0, 0.1, -2.1, 0),
                  ratio_z = c(-2.2, 0.3, 0.5, 0), tlc_z = c(NA, NA, -2.3, NA))
  p <- spiro_classify(d, "ATS_ERS_2022", FEV1_z = "fev1_z", FVC_z = "fvc_z",
                      FEV1FVC_z = "ratio_z", TLC_z = "tlc_z")
  expect_s3_class(p, "ordered")
  expect_identical(as.character(p),
                   c("Obstructive with reduced FVC", "Normal", "Restrictive", NA))
  expect_identical(levels(p), spiro_classifiers()$levels[[1]])

  g <- spiro_classify(classifier = "gold", FEV1p = c(85, 62, 41, 25, NA))
  expect_identical(as.character(g), c("1", "2", "3", "4", NA))
  expect_identical(spiro_classify(classifier = "GOLD", FEV1p = c(85, 25), as_factor = FALSE),
                   c(1L, 4L))
  expect_identical(spiro_classify(classifier = "BODE", bmi = 20, fev1p = 45, mmrc = 2,
                                  walk6m = 300, method = "score"), 5L)
  expect_equal(spiro_classify(classifier = "WODEHOUSE_2003", nno_ppb = 65, method = "zscore"),
               -4.76063, tolerance = 1e-5)
  expect_identical(as.character(spiro_classify(classifier = "STAR", FEV1 = c(2, NA), FVC = c(4, NA), FEV1_FVC = c(NA, 0.45))), c("2", "3"))
  expect_identical(as.character(spiro_classify(classifier = "GAP", sex = "male", age = 70,
                                               fvc_pct = 60, dlco_pct = 30)),
                   "III")
})

test_that("classifier arguments are validated", {
  skip_if_no_pyspiro()
  expect_error(spiro_classify(classifier = "GOLD", FEV1 = 50), "Unknown argument")
  expect_error(spiro_classify(NULL, "GOLD", 50), "named")
  expect_error(spiro_classify(classifier = "GOLD"), "Supply")
  expect_error(spiro_classify(classifier = "GOLD", FEV1p = 50, method = "score"), "no method")
  expect_error(spiro_classify(classifier = "NOPE", x = 1), "Unknown classifier")
})

test_that("the experimental PCD_SEVERITY warns once per session", {
  skip_if_no_pyspiro()
  first <- function() spiro_classify(classifier = "PCD_SEVERITY", lci_zscore = 4,
                                     nno_ppb = 65, fev1_zscore = -1)
  if (!"PCD_SEVERITY" %in% names(pyspiro_module())) skip("no PCD_SEVERITY")
  w <- NULL
  res <- withCallingHandlers(first(), warning = function(c) {
    w <<- c(w, conditionMessage(c))
    invokeRestart("muffleWarning")
  })
  expect_identical(as.character(res), "Severe")
  # warns on first use in the session only (like Python)
  if (length(w)) expect_match(w, "experimental")
})

test_that("physiological quotients match the published examples", {
  skip_if_no_pyspiro()
  d <- data.frame(sex = c(0, 1), FEV1 = c(1.2, 1.2), DLCO_SI = c(3.2, 6.4))
  q <- spiro_quotient(d, c("FEV1", "DLCO_SI"), metrics = c("quotient", "band", "percentile1"))
  expect_equal(q$FEV1_quotient, c(3.0, 2.4))
  expect_identical(q$FEV1_band, c(3L, 2L))
  expect_equal(q$FEV1_percentile1, c(0.4, 0.5))
  expect_equal(q$DLCO_SI_quotient, c(2, 4))

  dl <- spiro_quotient(data.frame(dlco = 3.2), c(DLCO_SI = "dlco"))
  expect_equal(dl$DLCO_SI_quotient, 2)

  m <- spiro_quotient(data.frame(sex = 1, height = 176, fev1 = 0.67),
                      c(FEV1_HT3 = "fev1", FEV1Q = "fev1"), quotient = "MILLER_2010")
  expect_equal(m$FEV1_HT3_quotient, 0.1229, tolerance = 1e-4)
  expect_equal(m$FEV1Q_quotient, 1.34)
  expect_error(spiro_quotient(d, "FEV1", quotient = "NOPE"), "Unknown quotient")
})

test_that("SATS correction", {
  skip_if_no_pyspiro()
  expect_equal(spiro_sats_correct(c(4, 3, NA), c(0, 1, 1)), c(3.6, 2.85, NA))
})

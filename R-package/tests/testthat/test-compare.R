test_that("spiro_compare matches the pyspiro README example", {
  skip_if_no_pyspiro()
  patient <- data.frame(sex = 1, age = 45, height = 175, ethnicity = 1, FEV1 = 2.8)
  cmp <- spiro_compare(patient, "FEV1",
                       equations = c("GLI_2012", "BOWERMAN_2022", "HANKINSON_1999"))
  expect_identical(cmp$equation, c("GLI_2012", "BOWERMAN_2022", "HANKINSON_1999"))
  expect_equal(cmp$percent, c(71.12, 75.41, 71.13))
  expect_equal(cmp$zscore, c(-2.223992, -1.685500, -2.450593), tolerance = 1e-6)
  expect_true(all(cmp$applicable))
})

test_that("spiro_compare handles cohorts, defaults and failures", {
  skip_if_no_pyspiro()
  d <- cohort()
  d$ethnicity <- NULL
  cmp <- spiro_compare(d, "FEV1", value = "fev1")
  eqs <- spiro_equations(parameter = "FEV1")$equation
  expect_setequal(unique(cmp$equation), eqs)
  expect_equal(nrow(cmp), nrow(d) * length(eqs))
  expect_identical(cmp$row, rep(seq_len(nrow(d)), each = length(eqs)))
  expect_true(all(cmp$status[cmp$equation == "GLI_2012"] == "ethnicity required"))
  expect_false(any(cmp$applicable[cmp$equation == "GLI_2012"]))
  ok <- cmp[cmp$equation == "BOWERMAN_2022", ]
  ref <- spiro_compute(d, "BOWERMAN_2022", c(FEV1 = "fev1"), metrics = c("percent", "zscore"))
  expect_equal(ok$percent, ref$FEV1_percent)

  expect_identical(spiro_compare(d, "FEV1", value = "fev1", equations = "GLI_2021")$status,
                   rep("parameter not available", nrow(d)))
  expect_error(spiro_compare(d, "FEV1"), "No measured values")
  lln <- spiro_compare(d, "FEV1", metrics = "lln", equations = "BOWERMAN_2022")
  expect_false(anyNA(lln$lln))
})

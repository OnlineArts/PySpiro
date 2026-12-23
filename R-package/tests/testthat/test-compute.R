test_that("spiro_compute reproduces the published GLI/Bowerman examples", {
  skip_if_no_pyspiro()
  patient <- data.frame(sex = 1, age = 45, height = 175, ethnicity = 1, FEV1 = 2.8)
  gli <- spiro_compute(patient, "GLI_2012", "FEV1", ethnicity = "ethnicity")
  expect_equal(gli$FEV1_percent, 71.12)
  expect_equal(gli$FEV1_zscore, -2.223992, tolerance = 1e-6)
  bow <- spiro_compute(patient, "BOWERMAN_2022", "FEV1")
  expect_equal(bow$FEV1_percent, 75.41)
  expect_equal(bow$FEV1_zscore, -1.6855, tolerance = 1e-5)
})

test_that("spiro_compute matches pyspiro's scalar methods", {
  skip_if_no_pyspiro()
  d <- cohort()
  res <- spiro_compute(d, "GLI_2012", c(FEV1 = "fev1", FVC = "fvc"),
                       ethnicity = "ethnicity",
                       metrics = c("percent", "zscore", "lln", "uln", "predicted"))
  gli <- spiro_object("GLI_2012")
  for (i in seq_len(nrow(d))) {
    args <- list(as.integer(d$sex[i]), d$age[i], d$height[i], as.integer(d$ethnicity[i]),
                 gli$Parameters$FEV1, d$fev1[i])
    expect_equal(res$FEV1_percent[i], do.call(gli$percent, args))
    expect_equal(res$FEV1_zscore[i], do.call(gli$zscore, args))
    expect_equal(res$FEV1_lln[i], do.call(gli$lln, args))
    expect_equal(res$FEV1_uln[i], do.call(gli$uln, args))
    expect_equal(res$FEV1_predicted[i], do.call(gli$lms, args)[[2]])
  }

  han <- spiro_object("HANKINSON_1999")
  d$ethnicity <- c(1, 2, 3, 1, 2)
  res <- spiro_compute(d, "HANKINSON_1999", c(FVC = "fvc"), ethnicity = "ethnicity")
  for (i in seq_len(nrow(d))) {
    expect_equal(res$FVC_percent[i],
                 han$percent(as.integer(d$sex[i]), d$age[i], d$height[i],
                             as.integer(d$ethnicity[i]), han$Parameters$FVC, d$fvc[i]))
  }
})

test_that("missing inputs give NA rows without failing", {
  skip_if_no_pyspiro()
  d <- cohort()
  d$sex[2] <- NA
  d$fev1[3] <- NA
  d$age[4] <- 120   # out of range
  res <- spiro_compute(d, "BOWERMAN_2022", c(FEV1 = "fev1"))
  expect_equal(nrow(res), nrow(d))
  expect_true(all(is.na(res[2, ])))
  expect_true(is.na(res$FEV1_percent[3]) && !is.na(res$FEV1_lln[3]))
  expect_true(all(is.na(res[4, ])))
  expect_false(anyNA(res[c(1, 5), ]))
  expect_false(any(is.nan(as.matrix(res)), na.rm = TRUE))

  clamped <- spiro_compute(d, "BOWERMAN_2022", c(FEV1 = "fev1"), strategy = "closest")
  expect_false(is.na(clamped$FEV1_lln[4]))

  all_na <- spiro_compute(d[2, ], "BOWERMAN_2022", c(FEV1 = "fev1"))
  expect_true(all(is.na(all_na)))
})

test_that("inputs can be vectors, labels and custom column names", {
  skip_if_no_pyspiro()
  a <- spiro_compute(equation = "GLI_2021", parameters = list(TLC = c(6.1, 5.0)),
                     sex = c("male", "female"), age = 50, height = c(180, 165))
  b <- spiro_compute(data.frame(g = c(1, 0), a = 50, h = c(180, 165), tlc = c(6.1, 5.0)),
                     "gli_2021", c(TLC = "tlc"), sex = "g", age = "a", height = "h")
  expect_equal(a, b)
  expect_named(a, c("TLC_percent", "TLC_zscore", "TLC_lln", "TLC_uln"))

  named <- spiro_compute(cohort(), "BOWERMAN_2022", c(FEV1 = "fev1"),
                         metrics = "zscore", names = "z_{parameter}")
  expect_named(named, "z_FEV1")
  appended <- spiro_compute(cohort(), "BOWERMAN_2022", c(FEV1 = "fev1"),
                            metrics = "lln", append = TRUE)
  expect_identical(names(appended), c(names(cohort()), "FEV1_lln"))

  lln_only <- spiro_compute(cohort(), "BOWERMAN_2022", "FVC", metrics = "lln")
  expect_false(anyNA(lln_only$FVC_lln))
})

test_that("weight is optional where pyspiro declares it optional", {
  skip_if_no_pyspiro()
  d <- cohort()
  d$age <- c(40, 50, 30, 25, 60)
  with_w <- spiro_compute(d, "CHHABRA_2014", c(FVC = "fvc", FEV1 = "fev1"),
                          weight = "weight", metrics = c("percent", "predicted"))
  expect_warning(
    no_w <- spiro_compute(d, "CHHABRA_2014", c(FVC = "fvc", FEV1 = "fev1"),
                          metrics = c("percent", "predicted")),
    "CHHABRA_2014 FVC uses body weight")
  # FEV1 does not use weight: identical with and without
  expect_equal(with_w$FEV1_percent, no_w$FEV1_percent)
  expect_equal(with_w$FEV1_predicted, no_w$FEV1_predicted)
  # male FVC needs weight: NA without it, female FVC does not
  expect_true(all(is.na(no_w$FVC_percent[d$sex == 1])))
  expect_equal(no_w$FVC_percent[d$sex == 0], with_w$FVC_percent[d$sex == 0])

  ch <- spiro_object("CHHABRA_2014")
  expect_equal(with_w$FVC_percent[1],
               ch$percent(1L, 40, 175, parameter = ch$Parameters$FVC, value = 3.9, weight = 80))

  # SCHULZ_2013 requires weight for its limits
  s <- spiro_compute(data.frame(sex = 1, age = 50, height = 175, weight = 80),
                     "SCHULZ_2013", "R10", metrics = c("lln", "uln", "predicted"),
                     weight = "weight")
  expect_false(anyNA(s))
  expect_true(s$R10_lln < s$R10_predicted && s$R10_predicted < s$R10_uln)
})

test_that("weight, units, published limits and errors follow pyspiro", {
  skip_if_no_pyspiro()
  # KUSTER_2008 publishes the LLN as separate *_LLN equations
  k <- spiro_compute(cohort(), "KUSTER_2008", c(FVC = "fvc"))
  k_lln <- spiro_compute(cohort(), "KUSTER_2008", c(FVC_LLN = "fvc"), metrics = "lln")
  expect_equal(k$FVC_lln, k_lln$FVC_LLN_lln)
  expect_false(anyNA(k$FVC_percent))

  # a missing weight only affects the parameters that need it
  d <- data.frame(sex = 1, age = 45, height = 175, fev1 = 3.2, weight = c(80, NA))
  p <- spiro_compute(d, "PEREIRA_2007", c(FEV1 = "fev1"), weight = "weight")
  expect_equal(p[1, ], p[2, ], ignore_attr = TRUE)
  expect_true(is.na(spiro_compute(d, "SCHULZ_2013", "R15", metrics = "predicted",
                                  weight = "weight")$R15_predicted[2]))

  # a ratio on the wrong scale warns
  expect_warning(spiro_compute(equation = "GLI_2021", parameters = list(RV_TLC = 0.42),
                               sex = 1, age = 45, height = 175, metrics = "zscore"),
                 "RV_TLC is expected in percent")
  expect_silent(spiro_compute(equation = "GLI_2021", parameters = list(RV_TLC = 42),
                              sex = 1, age = 45, height = 175, metrics = "zscore"))

  expect_error(spiro_compute(cohort(), "GLI_2012", c(FEV1 = "fev1")), "ethnicity")
  expect_error(spiro_compute(cohort(), "HANKINSON_1999", c(FEV1 = "fev1")),
               "supply `ethnicity`")
  expect_error(spiro_compute(cohort(), "GLI_2012", c(PEF = "fev1"), ethnicity = "ethnicity"),
               "no parameter 'PEF'")
  expect_error(spiro_compute(cohort(), "GLI_2012", "FEV1", ethnicity = "ethnicity"),
               "No measured values")
  expect_error(spiro_compute(cohort(), "NOPE_2000", "FEV1"), "Unknown equation")
  expect_error(spiro_compute(cohort(), "GLI_2012", "FEV1", metrics = "median"), "Unknown metric")
  expect_error(spiro_compute(cohort(), "BOWERMAN_2022", c(FEV1 = "nope")), "not found")
})

test_that("constructor options and Python objects are accepted", {
  skip_if_no_pyspiro()
  d <- data.frame(sex = 1, age = 40, height = 175, ethnicity = 0, fvc = 4)
  auto <- spiro_compute(d, "LOUW_1996", c(FVC = "fvc"), ethnicity = "ethnicity",
                        metrics = "predicted")
  vita <- spiro_compute(d, "LOUW_1996", c(FVC = "fvc"), ethnicity = "ethnicity",
                        metrics = "predicted", options = list(spirometer = 2))
  expect_false(isTRUE(all.equal(auto, vita)))

  obj <- spiro_object("BOWERMAN_2022")
  expect_equal(spiro_compute(cohort(), obj, c(FEV1 = "fev1")),
               spiro_compute(cohort(), "BOWERMAN_2022", c(FEV1 = "fev1")))
})

test_that("predicted values are available across model types", {
  skip_if_no_pyspiro()
  d <- data.frame(sex = c(1, 0), age = c(45, 50), height = c(175, 160))
  for (eq in c("GLI_2017", "KUBOTA_2014", "AGARWAL_2020", "CRAPO_1981",
               "SLIMAN_1981", "PEREIRA_2007")) {
    p <- spiro_parameters(eq)[1]
    res <- spiro_compute(d, eq, p, metrics = "predicted")
    expect_true(all(res[[1]] > 0), info = eq)
  }
})

test_that("spiro_lms returns L, M, S", {
  skip_if_no_pyspiro()
  l <- spiro_lms(equation = "BOWERMAN_2022", parameter = "FEV1",
                 sex = c(0, 1, NA), age = 40, height = c(165, 180, 170))
  expect_named(l, c("L", "M", "S"))
  expect_true(all(is.na(l[3, ])))
  bow <- spiro_object("BOWERMAN_2022")
  ref <- bow$lms(1L, 40, 180, bow$Parameters$FEV1, 0)
  expect_equal(unlist(l[2, ]), c(L = ref[[1]], M = ref[[2]], S = ref[[3]]))
  expect_true(all(is.na(spiro_lms(equation = "CRAPO_1981", parameter = "FEV1",
                                  sex = 1, age = 40, height = 175))))
})

test_that("large cohorts are evaluated quickly", {
  skip_if_no_pyspiro()
  set.seed(1)
  n <- 50000
  big <- data.frame(sex = rbinom(n, 1, 0.5), age = runif(n, 20, 80),
                    height = runif(n, 150, 195), fev1 = runif(n, 2, 4))
  elapsed <- system.time(
    res <- spiro_compute(big, "BOWERMAN_2022", c(FEV1 = "fev1"))
  )[["elapsed"]]
  expect_equal(nrow(res), n)
  expect_lt(elapsed, 10)
})

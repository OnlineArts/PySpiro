test_that("catalogue functions describe the installed pyspiro", {
  skip_if_no_pyspiro()
  eqs <- spiro_equations()
  expect_s3_class(eqs, "data.frame")
  expect_true(all(c("GLI_2012", "BOWERMAN_2022", "GLI_2021") %in% eqs$equation))
  expect_true(is.list(eqs$parameters))
  expect_true(eqs$ethnicity[eqs$equation == "GLI_2012"])
  expect_identical(eqs$model[eqs$equation == "GLI_2012"], "LMS")
  expect_true(all(vapply(spiro_equations(parameter = "TLC")$parameters,
                         function(p) "TLC" %in% p, logical(1))))
  expect_identical(unique(spiro_equations(domain = "volumes")$domain), "volumes")
  expect_identical(spiro_parameters("gli_2021"),
                   c("FRC", "TLC", "RV", "RV_TLC", "ERV", "IC", "VC"))
  expect_true("FEV1Q" %in% spiro_parameters("MILLER_2010"))
  expect_true("ATS_ERS_2022" %in% spiro_classifiers()$classifier)

  # metadata from pyspiro's info() and age_range()
  expect_false(anyNA(eqs$age_min) || anyNA(eqs$age_max))
  expect_true(all(eqs$age_min < eqs$age_max))
  expect_identical(lengths(eqs$units), lengths(eqs$parameters))
  expect_identical(sort(eqs$equation[eqs$ethnicity]),
                   c("GLI_2012", "HANKINSON_1999", "HSU_1979", "LOUW_1996", "WANG_1993"))
  expect_true("R15" %in% eqs$weight_parameters[[match("SCHULZ_2013", eqs$equation)]])
  u <- spiro_parameters("GLI_2021", units = TRUE)
  expect_identical(u$unit[u$parameter %in% c("TLC", "RV_TLC")], c("L", "%"))
  expect_error(spiro_parameters("MILLER_2010", units = TRUE), "reference equations only")
  cl <- spiro_classifiers()
  expect_identical(cl$classifier[cl$experimental], "PCD_SEVERITY")
  expect_identical(cl$levels[[match("GOLD", cl$classifier)]], c("1", "2", "3", "4"))
  expect_silent(txt <- spiro_doc("GLI_2012"))
  expect_s3_class(txt, "spiro_doc")
  expect_match(txt, "Quanjer")
  expect_type(as.character(txt), "character")
  expect_null(attributes(as.character(txt)))
  expect_output(print(txt), "^GLI_2012")
  expect_match(pyspiro_version(), "^[0-9]+\\.[0-9]+")
  expect_true(inherits(pyspiro_module(), "python.builtin.module"))
})

test_that("centile curves for LMS and other equations", {
  skip_if_no_pyspiro()
  cc <- spiro_centiles("GLI_2012", "FEV1", sex = 1, height = 175, ethnicity = 1,
                       ages = c(20, 40, 60))
  expect_s3_class(cc, "spiro_centiles")
  expect_identical(sort(unique(cc$centile)), c(5, 25, 50, 75, 95))
  wide <- split(cc$value, cc$centile)
  expect_true(all(wide[["5"]] < wide[["50"]] & wide[["50"]] < wide[["95"]]))
  ref <- spiro_compute(equation = "GLI_2012", parameters = "FEV1",
                       metrics = c("lln", "predicted"), sex = 1, age = c(20, 40, 60),
                       height = 175, ethnicity = 1)
  expect_equal(wide[["50"]], ref$FEV1_predicted)
  expect_equal(wide[["5"]], ref$FEV1_lln, tolerance = 1e-3)  # LLN uses z = -1.645

  cr <- spiro_centiles("SLIMAN_1981", "FEV1", sex = 1, height = 175)
  expect_identical(sort(unique(cr$centile)), c(5, 50, 95))
  # default ages: the range of the parameter for this sex
  fef <- spiro_centiles("GLI_2012", "FEF75", sex = 1, height = 175, ethnicity = 1)
  expect_equal(range(fef$age), c(3, 90))
  ra <- spiro_centiles("RAMSEY_2024", "LCI", sex = 1, height = 150)
  expect_equal(range(ra$age), c(2, 80))

  pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_invisible(plot(cc, age = 40, value = 3.5))
  expect_invisible(plot(cr))
})

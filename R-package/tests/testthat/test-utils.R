test_that("as_spiro_sex recodes labels and rejects unknown codings", {
  expect_identical(as_spiro_sex(c(0, 1, NA)), c(0, 1, NA))
  expect_identical(as_spiro_sex(c("Male", "female", " M ", "w", NA)), c(1, 0, 1, 0, NA))
  expect_identical(as_spiro_sex(factor(c("m", "f"))), c(1, 0))
  expect_identical(as_spiro_sex(c(1, 2, 2), female = 2, male = 1), c(1, 0, 0))
  expect_identical(as_spiro_sex(NA), NA_real_)
  expect_null(as_spiro_sex(NULL))
  expect_error(as_spiro_sex(c(1, 2)), "coded 0 = female, 1 = male")
  expect_error(as_spiro_sex("x"), "Unknown sex label")
  expect_error(as_spiro_sex(c(1, 3), female = 2, male = 1), "Unknown sex code")
  expect_error(as_spiro_sex(1, female = 2), "both")
})

test_that("inputs resolve to columns or vectors and recycle", {
  d <- data.frame(a = 1:3)
  expect_identical(pyspiro:::resolve_column("a", d, "x"), 1:3)
  expect_identical(pyspiro:::resolve_column(4:6, d, "x"), 4:6)
  expect_null(pyspiro:::resolve_column(NULL, d, "x"))
  expect_error(pyspiro:::resolve_column("b", d, "x"), "not found")
  expect_error(pyspiro:::resolve_column("age", NULL, "age"), "must be a vector")
  expect_identical(pyspiro:::recycle(5, 3, "x"), c(5, 5, 5))
  expect_error(pyspiro:::recycle(1:2, 3, "x"), "length 2")
  expect_error(pyspiro:::as_number("a", "x"), "numeric")
  expect_identical(pyspiro:::as_number(TRUE, "x"), 1)
})

test_that("parameter specifications are parsed", {
  d <- data.frame(FEV1 = c(1, 2), fvc = c(3, 4))
  p <- pyspiro:::parse_parameters(c("FEV1", "FVC"), d)
  expect_identical(names(p), c("FEV1", "FVC"))
  expect_identical(p$FEV1, c(1, 2))
  expect_null(p$FVC)
  p <- pyspiro:::parse_parameters(c(FVC = "fvc"), d)
  expect_identical(p$FVC, c(3, 4))
  p <- pyspiro:::parse_parameters(list(FEV1 = c(9, 8), TLC = NULL), NULL)
  expect_identical(p$FEV1, c(9, 8))
  expect_null(p$TLC)
  expect_error(pyspiro:::parse_parameters(list(1, 2), d), "named")
  expect_error(pyspiro:::parse_parameters(c(FEV1 = "fev1", FEV1 = "fvc"), d), "duplicated")
  expect_error(pyspiro:::parse_parameters(character(), d), "at least one")
})

test_that("helpers validate arguments", {
  expect_identical(pyspiro:::make_names("{parameter}_{metric}", "FEV1", "zscore"), "FEV1_zscore")
  expect_error(pyspiro:::check_metrics("foo"), "Unknown metric")
  expect_identical(pyspiro:::check_metrics(c("lln", "lln")), "lln")
  expect_identical(pyspiro:::match_name("gli_2012", c("GLI_2012", "X"), "e"), "GLI_2012")
  expect_error(pyspiro:::match_name("nope", c("GLI_2012"), "equation"), "Unknown equation")
  expect_identical(pyspiro:::n_rows(NULL, list(1:3, 1)), 3L)
  expect_identical(pyspiro:::n_rows(data.frame(a = 1:2), list()), 2L)
  expect_error(pyspiro:::finish_output(list(a = 1), NULL, TRUE), "needs `data`")
  expect_match(pyspiro:::clean_python_error(
    "ValueError: x; pass weight_col='<column_name>' to compute().\nRun `reticulate::py_last_error()` for details."),
    "^ValueError: x; supply the `weight` argument\\.$")
})

test_that("pyspiro_available() does not start Python when told not to", {
  skip_if(reticulate::py_available(initialize = FALSE), "Python already running")
  expect_false(pyspiro_available(initialize = FALSE))
  expect_false(reticulate::py_available(initialize = FALSE))
})

test_that("the Python pin follows the R package version", {
  v <- unlist(utils::packageVersion("pyspiro"))
  expect_identical(pyspiro:::pyspiro_python_version(), paste(v[1:3], collapse = "."))
  expect_identical(pyspiro:::pyspiro_requirement(),
                   paste0("pyspiro==", paste(v[1:3], collapse = ".")))
  expected <- pyspiro:::pyspiro_python_version()
  expect_silent(pyspiro:::check_python_version(expected))
  expect_silent(pyspiro:::check_python_version(paste0(expected, ".post1")))
  expect_warning(pyspiro:::check_python_version("0.9.4"), "built and tested for pyspiro")
})

test_that("the Python package in use matches the pinned version", {
  skip_if_no_pyspiro()
  expect_identical(sub("^([0-9]+\\.[0-9]+\\.[0-9]+).*", "\\1", pyspiro_version()),
                   pyspiro:::pyspiro_python_version())
})

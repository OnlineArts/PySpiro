#' Evaluate a reference equation for a cohort
#'
#' Computes percent predicted, z-scores, lower and upper limits of normal and
#' predicted values for one or more parameters of a lung function reference
#' equation. The whole cohort is evaluated in one call to the vectorised
#' `compute()` of the Python package \pkg{pyspiro} (100 000 rows take well
#' under a second for most equations), and several parameters are handled in
#' the same call.
#'
#' @section Inputs:
#' `sex`, `age`, `height`, `ethnicity` and `weight` are each either the name
#' of a column of `data` or a vector (of length 1 or the number of rows).
#' Units: age in years, height in cm, weight in kg; measured values in the
#' units of the parameter (L, L/s, mmol/min/kPa, ...), listed by
#' `spiro_parameters(equation, units = TRUE)`. Ratios such as FEV1/FVC are
#' fractions (0--1) for the LMS equations but percentages for some
#' regression equations; a ratio that looks like the wrong scale (e.g. 0.42
#' where a percentage is expected) gives a warning.
#'
#' Rows with a missing `sex`, `age`, `height` or (when supplied)
#' `ethnicity` get `NA` for all metrics. A missing measured value gives `NA`
#' for `percent` and `zscore` only. Some parameters need the body weight
#' (column `weight_parameters` of [spiro_equations()], e.g. in
#' `PEREIRA_2007` or `SCHULZ_2013`); where `weight` is missing, the results
#' that need it are `NA`. Without `weight` at all, a warning names such
#' parameters. All other parameters ignore `weight`.
#'
#' @section Metrics:
#' \describe{
#'   \item{`percent`}{measured value as % of predicted}
#'   \item{`zscore`}{z-score of the measured value}
#'   \item{`lln`, `uln`}{lower/upper limit of normal (5th/95th centile)}
#'   \item{`predicted`}{predicted value: the median (M) of LMS equations, the
#'     regression prediction otherwise}
#' }
#' Metrics that an equation does not define (e.g. z-scores of the classic
#' equations that published no residual SD) are `NA`. If a metric is not
#' available for a parameter at all, it is `NA` with a warning.
#'
#' @param data A data frame (or tibble/data.table), or `NULL` when all inputs
#'   are given as vectors.
#' @param equation Name of the reference equation, e.g. `"GLI_2012"`
#'   (case-insensitive; see [spiro_equations()]), or a \pkg{pyspiro} equation
#'   object from [spiro_object()].
#' @param parameters The parameters to evaluate, either a character vector of
#'   parameter names (measured values are then read from the columns of the
#'   same name, if present) or a named character vector/list mapping parameter
#'   names to the measured values, given as column names or vectors, e.g.
#'   `c(FEV1 = "fev1", FVC = "fvc")`. See [spiro_parameters()].
#' @param metrics Any of `"percent"`, `"zscore"`, `"lln"`, `"uln"`,
#'   `"predicted"`.
#' @param sex Sex, 0 = female, 1 = male; character labels such as `"male"`
#'   are recognised (see [as_spiro_sex()]).
#' @param age Age in years.
#' @param height Height in cm.
#' @param ethnicity Equation-specific ethnicity code (e.g. `GLI_2012`:
#'   1 = Caucasian, 2 = African-American, 3 = NE Asian, 4 = SE Asian,
#'   5 = other/mixed). Required by ethnicity-stratified equations.
#' @param weight Body weight in kg, for equations that use it.
#' @param strategy Handling of inputs outside the equation's range:
#'   `"ignore"` returns `NA`, `"closest"` clamps age (and other range-checked
#'   inputs) to the nearest boundary.
#' @param names Template for the result column names, with placeholders
#'   `{parameter}` and `{metric}`.
#' @param append If `TRUE`, return `data` with the result columns added.
#' @param quiet If `TRUE` (default), suppress the messages that \pkg{pyspiro}
#'   prints, e.g. about clamped ages.
#' @param options Named list of constructor arguments of the equation, e.g.
#'   `list(spirometer = 2)` for `LOUW_1996`.
#' @return A data frame with one row per input row and one column per
#'   parameter and metric (or `data` with these columns added).
#' @seealso [spiro_lms()], [spiro_compare()], [spiro_classify()]
#' @examplesIf pyspiro_available()
#' cohort <- data.frame(
#'   sex = c(1, 0, 1), age = c(45, 62, 30), height = c(175, 162, 181),
#'   ethnicity = 1, fev1 = c(2.8, 1.9, 4.1), fvc = c(3.9, 2.6, 5.0)
#' )
#'
#' # GLI 2012, two parameters at once
#' spiro_compute(cohort, "GLI_2012", c(FEV1 = "fev1", FVC = "fvc"),
#'               ethnicity = "ethnicity")
#'
#' # Race-neutral GLI global, added to the data
#' spiro_compute(cohort, "BOWERMAN_2022", c(FEV1 = "fev1"),
#'               metrics = c("zscore", "lln"), append = TRUE)
#'
#' # Vectors instead of a data frame
#' spiro_compute(equation = "GLI_2021", parameters = list(TLC = 6.1),
#'               sex = "male", age = 50, height = 180)
#' @export
spiro_compute <- function(data = NULL, equation, parameters,
                          metrics = c("percent", "zscore", "lln", "uln"),
                          sex = "sex", age = "age", height = "height",
                          ethnicity = NULL, weight = NULL,
                          strategy = c("ignore", "closest"),
                          names = "{parameter}_{metric}", append = FALSE,
                          quiet = TRUE, options = list()) {
  check_data(data)
  strategy <- match.arg(strategy)
  metrics <- check_metrics(metrics)
  check_string(names, "names")
  check_flag(quiet, "quiet")
  eq <- resolve_equation(equation)

  inputs <- reference_inputs(data, sex, age, height, ethnicity, weight)
  values <- parse_parameters(parameters, data)
  n <- n_rows(data, c(inputs, values))
  inputs <- recycle_inputs(inputs, n)
  values <- Map(recycle, values, n, names(values))

  needs_value <- intersect(metrics, c("percent", "zscore"))
  no_value <- names(values)[vapply(values, is.null, logical(1))]
  if (length(needs_value) && length(no_value)) {
    stop(sprintf("No measured values for %s; metrics %s need them. Map parameters to values, e.g. c(%s = \"column\"), or restrict `metrics`.",
                 paste(no_value, collapse = ", "), paste(needs_value, collapse = "/"),
                 no_value[1]), call. = FALSE)
  }

  ok <- complete_rows(inputs, n)
  value_keys <- ifelse(vapply(values, is.null, logical(1)), "",
                       paste0("v", seq_along(values)))
  res <- NULL
  if (any(ok)) {
    columns <- input_columns(inputs, ok)
    for (i in seq_along(values)) {
      if (!is.null(values[[i]])) columns[[value_keys[i]]] <- np_double(values[[i]][ok])
    }
    res <- with_ethnicity_hint(
      bridge_call("compute", eq$key, as_kwargs(options), columns,
                  py_list(names(values)), py_list(unname(value_keys)),
                  py_list(metrics), strategy, quiet),
      eq$name, is.null(inputs$ethnicity))
    res <- res$values
  }

  out <- list()
  for (i in seq_along(values)) {
    for (m in metrics) {
      col <- rep(NA_real_, n)
      if (!is.null(res)) col[ok] <- from_py_double(res[[paste0(i - 1L, "|", m)]])
      out[[make_names(names, names(values)[i], m)]] <- col
    }
  }
  finish_output(out, data, append)
}

#' L, M and S of an LMS reference equation
#'
#' Returns the Box-Cox (L), median (M) and coefficient-of-variation (S)
#' parameters of LMS equations such as `GLI_2012`, `BOWERMAN_2022`,
#' `GLI_2017` and `GLI_2021`. For equations that are not LMS-based all three
#' are `NA`.
#'
#' @inheritParams spiro_compute
#' @param parameter A single parameter name.
#' @return A data frame with columns `L`, `M` and `S`.
#' @examplesIf pyspiro_available()
#' spiro_lms(equation = "BOWERMAN_2022", parameter = "FEV1",
#'           sex = c(0, 1), age = 40, height = c(165, 180))
#' @export
spiro_lms <- function(data = NULL, equation, parameter, sex = "sex",
                      age = "age", height = "height", ethnicity = NULL,
                      strategy = c("ignore", "closest"), quiet = TRUE,
                      options = list()) {
  check_data(data)
  strategy <- match.arg(strategy)
  check_string(parameter, "parameter")
  check_flag(quiet, "quiet")
  eq <- resolve_equation(equation)
  inputs <- reference_inputs(data, sex, age, height, ethnicity, NULL)
  n <- n_rows(data, inputs)
  inputs <- recycle_inputs(inputs, n)
  ok <- complete_rows(inputs, n)
  out <- list(L = rep(NA_real_, n), M = rep(NA_real_, n), S = rep(NA_real_, n))
  if (any(ok)) {
    res <- with_ethnicity_hint(
      bridge_call("lms", eq$key, as_kwargs(options), input_columns(inputs, ok),
                  parameter, strategy, quiet),
      eq$name, is.null(inputs$ethnicity))
    for (k in c("L", "M", "S")) out[[k]][ok] <- from_py_double(res$values[[k]])
  }
  as.data.frame(out)
}

# ── Internals ────────────────────────────────────────────────────────────────

# Errors about ethnicity codes get a pointer to the `ethnicity` argument.
with_ethnicity_hint <- function(expr, name, no_ethnicity) {
  tryCatch(expr, error = function(e) {
    msg <- conditionMessage(e)
    if (no_ethnicity && grepl("ethnicity", msg, ignore.case = TRUE) &&
        !grepl("supply the `ethnicity`", msg, fixed = TRUE)) {
      msg <- sprintf("%s\n%s needs an ethnicity code: supply `ethnicity` (codes: see spiro_doc(\"%s\")).",
                     msg, name, name)
    }
    stop(msg, call. = FALSE)
  })
}

all_metrics <- c("percent", "zscore", "lln", "uln", "predicted")

check_metrics <- function(metrics, allowed = all_metrics) {
  if (!is.character(metrics) || !length(metrics)) {
    stop("`metrics` must be a character vector.", call. = FALSE)
  }
  bad <- setdiff(metrics, allowed)
  if (length(bad)) {
    stop(sprintf("Unknown metric(s) %s; choose from %s.",
                 paste(bad, collapse = ", "), paste(allowed, collapse = ", ")),
         call. = FALSE)
  }
  unique(metrics)
}

reference_inputs <- function(data, sex, age, height, ethnicity, weight) {
  list(
    sex = as_spiro_sex(resolve_column(sex, data, "sex")),
    age = as_number(resolve_column(age, data, "age"), "age"),
    height = as_number(resolve_column(height, data, "height"), "height"),
    ethnicity = as_number(resolve_column(ethnicity, data, "ethnicity"), "ethnicity"),
    weight = as_number(resolve_column(weight, data, "weight"), "weight")
  )
}

recycle_inputs <- function(inputs, n) {
  for (k in names(inputs)) inputs[k] <- list(recycle(inputs[[k]], n, k))
  for (k in c("sex", "age", "height")) {
    if (is.null(inputs[[k]])) stop(sprintf("`%s` is required.", k), call. = FALSE)
  }
  inputs
}

# Rows that pyspiro can evaluate: demographic inputs present.
complete_rows <- function(inputs, n) {
  ok <- rep(TRUE, n)
  for (k in c("sex", "age", "height", "ethnicity")) {
    if (!is.null(inputs[[k]])) ok <- ok & !is.na(inputs[[k]])
  }
  ok
}

input_columns <- function(inputs, ok) {
  cols <- list(sex = np_double(inputs$sex[ok]), age = np_double(inputs$age[ok]),
               height = np_double(inputs$height[ok]))
  if (!is.null(inputs$ethnicity)) cols$ethnicity <- np_double(inputs$ethnicity[ok])
  if (!is.null(inputs$weight)) cols$weight <- np_double(inputs$weight[ok])
  cols
}

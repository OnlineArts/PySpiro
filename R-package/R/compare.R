#' Compare reference equations
#'
#' Evaluates the same parameter with several reference equations, for one
#' patient or a whole cohort, e.g. for sensitivity analyses of the choice of
#' equation. Parameters are matched by name (`"FEV1"`), as in
#' \pkg{pyspiro}'s `compare_equations()`, but each equation evaluates the
#' whole cohort at once.
#'
#' @inheritParams spiro_compute
#' @param parameter A single parameter name, e.g. `"FEV1"`.
#' @param value Measured values: a column name of `data` or a vector.
#'   Defaults to the column named like `parameter`. May be `NULL` if
#'   `metrics` needs no measured value.
#' @param equations Character vector of equation names; default all
#'   equations that define `parameter`.
#' @param ethnicity Equation-specific ethnicity code. If not given and
#'   `data` has a column `ethnicity`, that column is used, as in
#'   \pkg{pyspiro}'s `compare_equations()`. Equations that require a code
#'   are reported as `"ethnicity required"` without one. Note that the codes
#'   are not harmonised across equations.
#' @param metrics Any of `"percent"`, `"zscore"`, `"lln"`, `"uln"`,
#'   `"predicted"`.
#' @return A data frame in long format with columns `row` (row of the
#'   input), `equation`, one column per metric, `applicable` (the first
#'   metric is available for this row) and `status` (`"ok"`, or why the
#'   equation could not be evaluated, e.g. `"ethnicity required"`).
#'   Equations that fail with an error are reported in `status` rather than
#'   stopping the comparison.
#' @examplesIf pyspiro_available()
#' patient <- data.frame(sex = 1, age = 45, height = 175, ethnicity = 1,
#'                       FEV1 = 2.8)
#' spiro_compare(patient, "FEV1",
#'               equations = c("GLI_2012", "BOWERMAN_2022",
#'                             "HANKINSON_1999", "KUSTER_2008"))
#'
#' # All equations defining FEV1, lower limits of normal only
#' cmp <- spiro_compare(patient, "FEV1", metrics = "lln")
#' cmp[cmp$applicable, ]
#' @export
spiro_compare <- function(data = NULL, parameter, value = parameter,
                          equations = NULL, metrics = c("percent", "zscore"),
                          sex = "sex", age = "age", height = "height",
                          ethnicity = NULL, weight = NULL,
                          strategy = c("ignore", "closest"), quiet = TRUE) {
  check_data(data)
  check_string(parameter, "parameter")
  strategy <- match.arg(strategy)
  metrics <- check_metrics(metrics)
  check_flag(quiet, "quiet")
  if (!is.null(equations)) {
    equations <- vapply(equations, match_name, character(1),
                        choices = equation_names(), what = "equation",
                        USE.NAMES = FALSE)
  }

  if (missing(ethnicity) && !is.null(data) && "ethnicity" %in% names(data)) {
    ethnicity <- "ethnicity"
  }
  inputs <- reference_inputs(data, sex, age, height, ethnicity, weight)
  if (missing(value) && (is.null(data) || !parameter %in% names(data))) {
    value <- NULL
  }
  values <- as_number(resolve_column(value, data, "value"), "value")
  n <- n_rows(data, c(inputs, list(values)))
  inputs <- recycle_inputs(inputs, n)
  values <- recycle(values, n, "value")
  if (is.null(values) && length(intersect(metrics, c("percent", "zscore")))) {
    stop("No measured values: supply `value`, or restrict `metrics` to lln/uln/predicted.",
         call. = FALSE)
  }

  ok <- complete_rows(inputs, n)
  if (!any(ok)) {
    stop("No row has complete sex, age, height (and ethnicity) values.", call. = FALSE)
  }
  columns <- input_columns(inputs, ok)
  if (!is.null(values)) columns$value <- np_double(values[ok])
  res <- bridge_call("compare", if (is.null(equations)) NULL else py_list(equations),
                     columns, parameter, if (is.null(values)) "" else "value",
                     py_list(metrics), strategy, quiet)

  eq_names <- as.character(unlist(res$equations))
  status <- as.character(unlist(res$status))
  k <- length(eq_names)
  out <- data.frame(row = rep(seq_len(n), each = k),
                    equation = rep(eq_names, times = n),
                    stringsAsFactors = FALSE)
  for (m in metrics) {
    mat <- matrix(NA_real_, nrow = k, ncol = n)
    for (j in seq_len(k)) {
      v <- res$values[[paste0(eq_names[j], "|", m)]]
      if (!is.null(v)) mat[j, ok] <- from_py_double(v)
    }
    out[[m]] <- as.vector(mat)
  }
  out$status <- rep(status, times = n)
  out$applicable <- out$status == "ok" & !is.na(out[[metrics[1]]])
  out <- out[c("row", "equation", metrics, "applicable", "status")]
  rownames(out) <- NULL
  out
}

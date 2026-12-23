#' Physiological quotients
#'
#' Expresses measurements as multiples of a fixed 1st percentile
#' ("minimally survivable") value, Q = measured / 1st percentile
#' (`KNOX_BROWN_2026`, `MILLER_2010`). A quotient needs no age, height or
#' ethnicity and is defined where reference equations are not, but it is
#' not a replacement for reference equation-based metrics; see
#' `spiro_doc("KNOX_BROWN_2026")`.
#'
#' @inheritParams spiro_compute
#' @param parameters Parameters as in [spiro_compute()], e.g.
#'   `c(FEV1 = "fev1", DLCO_SI = "dlco")`; see `spiro_parameters(quotient)`.
#'   Ratios such as FEV1/FVC must be fractions (0--1).
#' @param quotient `"KNOX_BROWN_2026"` (default) or `"MILLER_2010"`.
#' @param metrics Any of `"quotient"`, `"band"` (whole-quotient band 0--6
#'   of the published survival curves) and `"percentile1"` (the
#'   denominator). For the height-standardised `MILLER_2010` parameters
#'   (`FEV1_HT3`, `FEV1_HT2`), `"quotient"` holds FEV1 / height^p (height in
#'   m).
#' @param sex Sex (0 = female, 1 = male), needed for the sex-specific
#'   parameters (FEV1, FVC, VA, TLC). If the default column `"sex"` does not
#'   exist, sex is not used.
#' @param height Height in cm, needed for the height-standardised
#'   `MILLER_2010` parameters. If the default column `"height"` does not
#'   exist, height is not used.
#' @return A data frame with one column per parameter and metric.
#' @examplesIf pyspiro_available()
#' d <- data.frame(sex = c(0, 1), FEV1 = c(1.2, 1.2), DLCO_SI = c(3.2, 6.4))
#' spiro_quotient(d, c("FEV1", "DLCO_SI"), metrics = c("quotient", "band"))
#' @export
spiro_quotient <- function(data = NULL, parameters, quotient = "KNOX_BROWN_2026",
                           metrics = "quotient", sex = "sex", height = "height",
                           names = "{parameter}_{metric}", append = FALSE,
                           quiet = TRUE) {
  check_data(data)
  check_string(quotient, "quotient")
  quotient <- match_name(quotient, spiro_quotients()$quotient, "quotient")
  metrics <- check_metrics(metrics, c("quotient", "band", "percentile1"))
  check_string(names, "names")
  check_flag(quiet, "quiet")
  if (missing(sex) && (is.null(data) || !"sex" %in% names(data))) sex <- NULL
  if (missing(height) && (is.null(data) || !"height" %in% names(data))) height <- NULL

  sex <- as_spiro_sex(resolve_column(sex, data, "sex"))
  height <- as_number(resolve_column(height, data, "height"), "height")
  values <- parse_parameters(parameters, data)
  missing_values <- names(values)[vapply(values, is.null, logical(1))]
  if (length(missing_values)) {
    stop("No measured values for ", paste(missing_values, collapse = ", "), ".",
         call. = FALSE)
  }
  n <- n_rows(data, c(list(sex, height), values))
  sex <- recycle(sex, n, "sex")
  height <- recycle(height, n, "height")
  values <- Map(recycle, values, n, names(values))

  out <- list()
  for (p in names(values)) {
    columns <- list(value = np_double(values[[p]]))
    if (!is.null(sex)) columns$sex <- np_double(sex)
    if (!is.null(height)) columns$height <- np_double(height)
    res <- if (n > 0L) bridge_call("quotient", quotient, columns, p, py_list(metrics), quiet)
    for (m in metrics) {
      out[[make_names(names, p, m)]] <-
        if (n > 0L) from_py_double(res$values[[m]]) else numeric()
    }
  }
  if ("band" %in% metrics) {
    for (p in names(values)) {
      k <- make_names(names, p, "band")
      out[[k]] <- as.integer(out[[k]])
    }
  }
  finish_output(out, data, append)
}

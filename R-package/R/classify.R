#' Severity classifiers and clinical scores
#'
#' Applies a \pkg{pyspiro} classifier to every row: ATS/ERS 2022
#' interpretation patterns and severity, bronchodilator response, GOLD and
#' GOLD ABE, STAR, BODE, GAP, Rome exacerbation severity, and PCD screening.
#' The rows are processed in one call into Python.
#'
#' Classifier arguments are passed through `...` by their \pkg{pyspiro}
#' names, each as a column name of `data` or a vector. A missing value
#' (`NA`) leaves the argument out for that row, exactly as if it had not been
#' given, so optional inputs (e.g. `TLC_z` for `ATS_ERS_2022`) can be partly
#' available. Rows lacking a required input give `NA`.
#'
#' Arguments by classifier (see `spiro_doc(classifier)` for definitions):
#' \describe{
#'   \item{`ATS_ERS_2022`}{`FEV1_z`, `FVC_z`, `FEV1FVC_z`, optional `TLC_z`}
#'   \item{`LF_SEVERITY_2022`}{`z`, optional `flag_uln`}
#'   \item{`BDR_2022`}{`pre_fev1`, `post_fev1`, `predicted_fev1` and/or
#'     `pre_fvc`, `post_fvc`, `predicted_fvc`}
#'   \item{`GOLD`}{`FEV1p` (FEV1 percent predicted)}
#'   \item{`GOLD_ABE`}{`exac_moderate`, `exac_hospitalised`, `cat` or `mmrc`}
#'   \item{`ECOPD_ROME_2021`}{`dyspnea_vas`, `rr`, `hr`, `sao2` or
#'     `sao2_change`, `crp`, optional `paco2`, `ph`}
#'   \item{`STAR`}{`FEV1_FVC`, or `FEV1` and `FVC`}
#'   \item{`BODE`}{`bmi`, `fev1p`, `mmrc`, `walk6m`}
#'   \item{`GAP`}{`sex`, `age`, `fvc_pct`, `dlco_pct` or `dlco_na`}
#'   \item{`WODEHOUSE_2003`}{`nno_ppb`}
#'   \item{`PCD_SEVERITY`}{`lci_zscore`, `nno_ppb`, `fev1_zscore`
#'     (experimental, not validated)}
#' }
#'
#' @param data A data frame, or `NULL` when all arguments are vectors.
#' @param classifier Classifier name (case-insensitive); see
#'   [spiro_classifiers()].
#' @param ... Classifier arguments, named as in \pkg{pyspiro}: column names
#'   of `data` or vectors (length 1 or the number of rows). Logical values
#'   are passed as 0/1.
#' @param method `"classify"` (default); `"score"` for the point scores of
#'   `BODE`, `GAP` and `ECOPD_ROME_2021`; `"zscore"` for `WODEHOUSE_2003`.
#' @param as_factor For `method = "classify"`: return an ordered factor with
#'   the classifier's levels (default) instead of a plain vector.
#' @param quiet If `TRUE` (default), suppress messages printed by the
#'   classifier for invalid input.
#' @return A vector with one element per row: an ordered factor, a character
#'   vector, or integer/double scores.
#' @examplesIf pyspiro_available()
#' d <- data.frame(fev1_z = c(-2.5, 0.2, -1.0), fvc_z = c(-2.0, 0.1, -2.1),
#'                 ratio_z = c(-2.2, 0.3, 0.5), tlc_z = c(NA, NA, -2.3))
#' spiro_classify(d, "ATS_ERS_2022", FEV1_z = "fev1_z", FVC_z = "fvc_z",
#'                FEV1FVC_z = "ratio_z", TLC_z = "tlc_z")
#'
#' spiro_classify(classifier = "GOLD", FEV1p = c(85, 62, 41, 25))
#' spiro_classify(classifier = "BODE", bmi = 20, fev1p = 45, mmrc = 2,
#'                walk6m = 300, method = "score")
#' @export
spiro_classify <- function(data = NULL, classifier, ..., method = "classify",
                           as_factor = TRUE, quiet = TRUE) {
  check_data(data)
  check_string(classifier, "classifier")
  check_string(method, "method")
  check_flag(as_factor, "as_factor")
  check_flag(quiet, "quiet")
  info <- spiro_classifiers()
  classifier <- match_name(classifier, info$classifier, "classifier")
  row <- match(classifier, info$classifier)
  if (!method %in% info$methods[[row]]) {
    stop(sprintf("%s has no method '%s'; available: %s.", classifier, method,
                 paste(info$methods[[row]], collapse = ", ")), call. = FALSE)
  }

  args <- list(...)
  if (!length(args)) {
    stop("Supply the classifier arguments through `...`.", call. = FALSE)
  }
  if (is.null(names(args)) || any(names(args) == "")) {
    stop("All arguments in `...` must be named.", call. = FALSE)
  }
  known <- info$arguments[[row]]
  bad <- setdiff(names(args), known)
  if (length(known) && length(bad)) {
    stop(sprintf("Unknown argument(s) for %s: %s. Accepted: %s.", classifier,
                 paste(bad, collapse = ", "), paste(known, collapse = ", ")),
         call. = FALSE)
  }
  args <- lapply(stats::setNames(names(args), names(args)), function(k) {
    v <- resolve_column(args[[k]], data, k)
    if (k == "sex") as_spiro_sex(v) else as_number(v, k)
  })
  n <- n_rows(data, args)
  args <- Map(recycle, args, n, names(args))
  if (n == 0L) {
    return(if (method == "classify" && as_factor) factor(character(), ordered = TRUE) else logical())
  }

  py_args <- lapply(args, np_double)
  py_missing <- lapply(args, function(v) reticulate::np_array(is.na(v)))
  res <- bridge_call("classify", classifier, method, do.call(reticulate::dict, py_args),
                     do.call(reticulate::dict, py_missing), n, quiet)
  na <- as.logical(res$na)
  if (identical(res$type, "character")) {
    out <- as.character(unlist(res$values))
    out[na] <- NA_character_
  } else {
    out <- from_py_double(res$values)
    if (identical(res$type, "integer")) out <- as.integer(out)
  }
  if (method == "classify" && as_factor) {
    levels <- info$levels[[row]]
    extra <- setdiff(unique(as.character(out[!is.na(out)])), levels)
    out <- factor(as.character(out), levels = c(levels, extra), ordered = TRUE)
  }
  out
}

#' SATS ethnicity correction of predicted values
#'
#' Applies the South African Thoracic Society correction factors
#' (`KOEGELENBERG_2013`): 0.9 for black or Asian individuals (ethnicity 0)
#' and 0.95 for individuals of mixed ethnicity (ethnicity 1).
#'
#' @param predicted Predicted values, e.g. from `spiro_compute(...,
#'   metrics = "predicted")`.
#' @param ethnicity Ethnicity code (0 = black or Asian, 1 = mixed); recycled.
#' @param quiet If `TRUE`, suppress messages printed by \pkg{pyspiro}.
#' @return Corrected predicted values.
#' @examplesIf pyspiro_available()
#' spiro_sats_correct(c(4.0, 3.0), ethnicity = c(0, 1))
#' @export
spiro_sats_correct <- function(predicted, ethnicity, quiet = TRUE) {
  predicted <- as_number(predicted, "predicted")
  ethnicity <- recycle(as_number(ethnicity, "ethnicity"), length(predicted), "ethnicity")
  if (!length(predicted)) return(numeric())
  res <- bridge_call("sats_correct", np_double(predicted), np_double(ethnicity), quiet)
  from_py_double(res$values)
}

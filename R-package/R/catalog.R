#' Available reference equations
#'
#' Lists the reference equations of the installed \pkg{pyspiro} version, with
#' their measurement domain, model type and inputs.
#'
#' @param parameter Optional parameter name (e.g. `"FEV1"`); keep only the
#'   equations that define it.
#' @param domain Optional domain(s) to keep: `"spirometry"`, `"diffusion"`,
#'   `"volumes"`, `"oscillometry"`, `"mbw"`.
#' @return A data frame with one row per equation and columns
#'   \describe{
#'     \item{equation}{class name, used as `equation` argument elsewhere}
#'     \item{domain}{measurement domain}
#'     \item{model}{`"LMS"`, `"regression"`, `"centile lookup"` or
#'       `"predicted value only"` (classic equations without LLN/z-score)}
#'     \item{ethnicity}{whether the equation is stratified by ethnicity and
#'       needs an ethnicity code; see [spiro_doc()] for the codes}
#'     \item{weight}{whether some parameters need the body weight}
#'     \item{age_min, age_max}{age range in years over all parameters and
#'       both sexes; the range of a single parameter can be narrower}
#'     \item{parameters}{list column of parameter names}
#'     \item{units}{list column of the units of the parameters, in the same
#'       order, e.g. `"L"`, `"L/s"`, `"\%"` or `"fraction"`}
#'     \item{weight_parameters}{list column of the parameters that need the
#'       body weight}
#'   }
#' @seealso [spiro_parameters()], [spiro_doc()]
#' @examplesIf pyspiro_available()
#' eqs <- spiro_equations()
#' eqs[, c("equation", "domain", "model")]
#' spiro_equations(parameter = "FEF25_75")$equation
#' @export
spiro_equations <- function(parameter = NULL, domain = NULL) {
  out <- equation_table()
  if (!is.null(parameter)) {
    check_string(parameter, "parameter")
    out <- out[vapply(out$parameters, function(p) parameter %in% p, logical(1)), ,
               drop = FALSE]
  }
  if (!is.null(domain)) {
    out <- out[out$domain %in% domain, , drop = FALSE]
  }
  rownames(out) <- NULL
  out
}

#' Parameters of an equation, classifier or quotient
#'
#' @param equation Name of a reference equation or physiological quotient,
#'   e.g. `"GLI_2012"` or `"KNOX_BROWN_2026"` (case-insensitive).
#' @param units If `TRUE`, return a data frame with the columns `parameter`
#'   and `unit` (reference equations only).
#' @return Character vector of parameter names, or with `units = TRUE` a data
#'   frame of parameters and their units.
#' @examplesIf pyspiro_available()
#' spiro_parameters("GLI_2021")
#' spiro_parameters("GLI_2021", units = TRUE)
#' @export
spiro_parameters <- function(equation, units = FALSE) {
  check_string(equation, "equation")
  check_flag(units, "units")
  eqs <- equation_table()
  qs <- spiro_quotients()
  name <- match_name(equation, c(eqs$equation, qs$quotient), "equation")
  if (name %in% eqs$equation) {
    i <- match(name, eqs$equation)
    if (units) {
      return(data.frame(parameter = eqs$parameters[[i]], unit = eqs$units[[i]]))
    }
    eqs$parameters[[i]]
  } else {
    if (units) stop("Units are available for reference equations only.", call. = FALSE)
    qs$parameters[[match(name, qs$quotient)]]
  }
}

#' Available classifiers
#'
#' @return A data frame with one row per classifier: `classifier`, `methods`
#'   (list of callable methods: `"classify"`, and for some `"score"` or
#'   `"zscore"`), `arguments` (list of accepted argument names), `levels`
#'   (list of the ordered outcome levels) and `experimental` (`TRUE` for
#'   classifications that are not validated staging systems).
#' @seealso [spiro_classify()]
#' @examplesIf pyspiro_available()
#' spiro_classifiers()$classifier
#' @export
spiro_classifiers <- function() {
  if (is.null(.pyspiro$classifiers)) {
    info <- bridge()$classifiers()
    .pyspiro$classifiers <- table_from_py(info, list_cols = c("methods", "arguments", "levels"))
  }
  .pyspiro$classifiers
}

#' Available physiological quotients
#'
#' @return A data frame with columns `quotient` and `parameters` (list).
#' @seealso [spiro_quotient()]
#' @examplesIf pyspiro_available()
#' spiro_quotients()
#' @export
spiro_quotients <- function() {
  if (is.null(.pyspiro$quotients)) {
    .pyspiro$quotients <- table_from_py(bridge()$quotients(), list_cols = "parameters")
  }
  .pyspiro$quotients
}

#' Documentation of a pyspiro class
#'
#' Returns the Python docstring of an equation, classifier or quotient:
#' population, input conventions (e.g. ethnicity codes, units of ratios),
#' caveats and the citation. Printing the result shows the text.
#'
#' @param name Class name, e.g. `"GLI_2012"` (case-insensitive).
#' @return A character string of class `spiro_doc` holding the docstring,
#'   with the class name in the attribute `name`. Use `as.character()` for
#'   the plain text.
#' @examplesIf pyspiro_available()
#' spiro_doc("HANKINSON_1999")
#' txt <- spiro_doc("GLI_2012")
#' grepl("ethnicity", txt)
#' @export
spiro_doc <- function(name) {
  check_string(name, "name")
  all_names <- c(equation_names(), spiro_classifiers()$classifier,
                 spiro_quotients()$quotient, "KOEGELENBERG_2013")
  name <- match_name(name, all_names, "class")
  structure(as.character(bridge()$doc(name)), name = name, class = "spiro_doc")
}

#' @param x A `spiro_doc` object.
#' @param ... Ignored.
#' @rdname spiro_doc
#' @export
print.spiro_doc <- function(x, ...) {
  cat(attr(x, "name"), "\n\n", as.character(x), "\n", sep = "")
  invisible(x)
}

#' @export
as.character.spiro_doc <- function(x, ...) {
  as.vector(unclass(x))
}

# ── Internals ────────────────────────────────────────────────────────────────

equation_table <- function() {
  if (is.null(.pyspiro$equations)) {
    info <- bridge()$equations()
    tab <- table_from_py(info, list_cols = c("parameters", "units", "weight_parameters"))
    tab$ethnicity <- as.logical(tab$ethnicity)
    tab$weight <- as.logical(tab$weight)
    tab$age_min <- from_py_double(tab$age_min)
    tab$age_max <- from_py_double(tab$age_max)
    .pyspiro$equations <- tab
  }
  .pyspiro$equations
}

equation_names <- function() equation_table()$equation

table_from_py <- function(info, list_cols = character()) {
  cols <- lapply(names(info), function(k) {
    v <- info[[k]]
    if (k %in% list_cols) lapply(v, as.character) else unlist(v)
  })
  names(cols) <- names(info)
  n <- length(cols[[1]])
  out <- data.frame(row.names = seq_len(n))
  for (k in names(cols)) out[[k]] <- cols[[k]]
  rownames(out) <- NULL
  out
}

resolve_equation <- function(equation) {
  if (inherits(equation, "python.builtin.object")) {
    cls <- reticulate::py_get_attr(equation, "__class__")
    name <- reticulate::py_to_r(reticulate::py_get_attr(cls, "__name__"))
    return(list(key = equation, name = name))
  }
  check_string(equation, "equation")
  name <- match_name(equation, equation_names(), "equation")
  list(key = name, name = name)
}

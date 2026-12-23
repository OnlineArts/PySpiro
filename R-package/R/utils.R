#' Recode sex to the pyspiro convention (0 = female, 1 = male)
#'
#' All functions of this package expect sex coded as 0 (female) and 1 (male)
#' and call this function on their `sex` input. Numeric input must already
#' use that coding; other codings are rejected rather than guessed, since a
#' silent 1/2 vs. 0/1 mix-up would swap the reference values. Character and
#' factor input is matched case-insensitively against common labels
#' (`"f"`, `"female"`, `"w"`, `"woman"`, `"m"`, `"male"`, `"man"`, and
#' `"0"`/`"1"`). Supply `female` and `male` to recode any other coding.
#'
#' @param x Vector of sex codes.
#' @param female,male Optional values of `x` that denote females and males,
#'   e.g. `female = 2, male = 1` for the 1/2 coding of many data sets.
#' @return A double vector of 0, 1 and `NA`.
#' @examples
#' as_spiro_sex(c("Male", "female", NA, "M"))
#' as_spiro_sex(c(1, 2, 2), female = 2, male = 1)
#' @export
as_spiro_sex <- function(x, female = NULL, male = NULL) {
  if (is.null(x)) {
    return(NULL)
  }
  if (!is.null(female) || !is.null(male)) {
    if (is.null(female) || is.null(male)) {
      stop("Supply both `female` and `male`.", call. = FALSE)
    }
    key <- as.character(x)
    out <- rep(NA_real_, length(x))
    out[key %in% as.character(female)] <- 0
    out[key %in% as.character(male)] <- 1
    bad <- unique(key[is.na(out) & !is.na(x)])
    if (length(bad)) {
      stop("Unknown sex code(s): ", paste(bad, collapse = ", "), call. = FALSE)
    }
    return(out)
  }
  if (is.factor(x)) {
    x <- as.character(x)
  }
  if (is.logical(x) && all(is.na(x))) {
    return(as.double(x))
  }
  if (is.numeric(x)) {
    bad <- unique(x[!is.na(x) & !(x %in% c(0, 1))])
    if (length(bad)) {
      stop("`sex` must be coded 0 = female, 1 = male; found ",
           paste(utils::head(bad, 5), collapse = ", "),
           ". Recode with as_spiro_sex(x, female = ..., male = ...).",
           call. = FALSE)
    }
    return(as.double(x))
  }
  if (is.character(x)) {
    key <- tolower(trimws(x))
    out <- rep(NA_real_, length(x))
    out[key %in% c("f", "female", "w", "woman", "0")] <- 0
    out[key %in% c("m", "male", "man", "1")] <- 1
    bad <- unique(x[is.na(out) & !is.na(x)])
    if (length(bad)) {
      stop("Unknown sex label(s): ", paste(utils::head(bad, 5), collapse = ", "),
           ". Recode with as_spiro_sex(x, female = ..., male = ...).",
           call. = FALSE)
    }
    return(out)
  }
  stop("`sex` must be numeric (0/1), character or factor.", call. = FALSE)
}

# ── Input resolution ─────────────────────────────────────────────────────────

# An argument is either a column name of `data` (a single string) or a vector.
resolve_column <- function(x, data, arg) {
  if (is.null(x)) {
    return(NULL)
  }
  if (is.character(x) && length(x) == 1L && !is.null(data)) {
    if (!x %in% names(data)) {
      stop(sprintf("Column '%s' (argument `%s`) not found in `data`.", x, arg),
           call. = FALSE)
    }
    return(data[[x]])
  }
  if (is.null(data) && is.character(x) && length(x) == 1L && identical(x, arg)) {
    stop(sprintf("`data` is NULL, so `%s` must be a vector, not a column name.", arg),
         call. = FALSE)
  }
  x
}

recycle <- function(x, n, arg) {
  if (is.null(x) || length(x) == n) {
    return(x)
  }
  if (length(x) == 1L) {
    return(rep(x, n))
  }
  stop(sprintf("`%s` has length %d; expected 1 or %d.", arg, length(x), n),
       call. = FALSE)
}

as_number <- function(x, arg) {
  if (is.null(x)) {
    return(NULL)
  }
  if (is.factor(x) || !(is.numeric(x) || is.logical(x))) {
    stop(sprintf("`%s` must be numeric.", arg), call. = FALSE)
  }
  as.double(x)
}

check_data <- function(data) {
  if (!is.null(data) && !is.data.frame(data)) {
    stop("`data` must be a data frame or NULL.", call. = FALSE)
  }
}

check_string <- function(x, arg) {
  if (!is.character(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("`%s` must be a single string.", arg), call. = FALSE)
  }
}

check_flag <- function(x, arg) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("`%s` must be TRUE or FALSE.", arg), call. = FALSE)
  }
}

# Case-insensitive match of a name against the known ones.
match_name <- function(x, choices, what) {
  i <- match(toupper(x), toupper(choices))
  if (is.na(i)) {
    stop(sprintf("Unknown %s '%s'. Available: %s.", what, x,
                 paste(choices, collapse = ", ")), call. = FALSE)
  }
  choices[i]
}

# Number of rows: nrow(data), else the longest supplied vector.
n_rows <- function(data, items) {
  if (!is.null(data)) {
    return(nrow(data))
  }
  lens <- lengths(items)
  if (!length(lens) || max(lens) == 0L) 0L else max(lens)
}

# Parameter specification: names are parameters, values are measured values
# (column names or vectors). Unnamed character vectors name parameters whose
# values are the data columns of the same name, if present.
parse_parameters <- function(parameters, data, arg = "parameters") {
  if (is.null(parameters) || length(parameters) == 0L) {
    stop(sprintf("`%s` must name at least one parameter.", arg), call. = FALSE)
  }
  if (is.character(parameters) && is.null(names(parameters))) {
    values <- lapply(parameters, function(p) {
      if (!is.null(data) && p %in% names(data)) p else NULL
    })
    names(values) <- parameters
  } else {
    if (is.null(names(parameters)) || any(names(parameters) == "")) {
      stop(sprintf("`%s` must be a character vector of parameter names, or a named vector/list mapping parameter names to measured values.", arg),
           call. = FALSE)
    }
    values <- as.list(parameters)
    values <- lapply(values, function(v) {
      if (is.null(v) || (length(v) == 1L && (is.na(v) || identical(v, "")))) NULL else v
    })
  }
  if (anyDuplicated(names(values))) {
    stop(sprintf("`%s` contains duplicated parameter names.", arg), call. = FALSE)
  }
  lapply(stats::setNames(names(values), names(values)), function(p) {
    as_number(resolve_column(values[[p]], data, p), p)
  })
}

make_names <- function(template, parameter, metric) {
  out <- gsub("{parameter}", parameter, template, fixed = TRUE)
  gsub("{metric}", metric, out, fixed = TRUE)
}

finish_output <- function(out, data, append) {
  if (anyDuplicated(names(out))) {
    stop("The `names` template produces duplicated column names.", call. = FALSE)
  }
  out <- as.data.frame(out, check.names = FALSE, stringsAsFactors = FALSE)
  if (isTRUE(append)) {
    if (is.null(data)) {
      stop("`append = TRUE` needs `data`.", call. = FALSE)
    }
    data[names(out)] <- out
    return(data)
  }
  out
}

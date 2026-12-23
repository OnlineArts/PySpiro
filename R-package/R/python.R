#' Is the Python package pyspiro available?
#'
#' Checks whether the Python package \pkg{pyspiro} can be imported, starting
#' Python if needed. By default (`initialize = NA`) Python is only started
#' when this is safe to do without side effects for automated checks: in
#' interactive sessions, when the environment variable `NOT_CRAN` is `"true"`,
#' or when Python is already running. Use `initialize = TRUE` to always try.
#'
#' The first start may take a moment: \pkg{reticulate} provisions a cached
#' Python environment with \pkg{pyspiro} (see [install_pyspiro()] for
#' alternatives).
#'
#' @param initialize `TRUE` to start Python if it is not running, `FALSE` to
#'   never start it, `NA` (default) to start it only where safe (see above).
#' @return `TRUE` or `FALSE`.
#' @examples
#' pyspiro_available(initialize = FALSE)
#' @export
pyspiro_available <- function(initialize = NA) {
  running <- reticulate::py_available(initialize = FALSE)
  if (is.na(initialize)) {
    initialize <- interactive() ||
      identical(tolower(Sys.getenv("NOT_CRAN")), "true") || running
  }
  if (!initialize && !running) {
    return(FALSE)
  }
  tryCatch({
    bridge()
    TRUE
  }, error = function(e) FALSE)
}

#' Install the Python package pyspiro into a dedicated environment
#'
#' Not needed in the default setup: the R package declares its Python
#' dependency with [reticulate::py_require()], so a suitable environment is
#' provisioned automatically the first time Python starts. Use this function
#' if you prefer a persistent virtual or conda environment. Afterwards,
#' select it before Python starts, e.g. with
#' `reticulate::use_virtualenv("r-pyspiro")`, or set the environment variable
#' `RETICULATE_PYTHON`, and set `options(pyspiro.py_require = FALSE)` before
#' loading the package.
#'
#' @param envname Name of (or path to) the environment.
#' @param version Version of \pkg{pyspiro} to install. Default: the version
#'   this R package is built for (the first three components of its own
#'   version, see [pyspiro_version()]). Other versions trigger a warning when
#'   used.
#' @param method,... Passed to [reticulate::py_install()].
#' @return The result of [reticulate::py_install()], invisibly.
#' @examples
#' \dontrun{
#' install_pyspiro()
#' }
#' @export
install_pyspiro <- function(envname = "r-pyspiro",
                            version = pyspiro_python_version(),
                            method = "auto", ...) {
  pkg <- if (is.null(version)) "pyspiro" else paste0("pyspiro==", version)
  invisible(reticulate::py_install(pkg, envname = envname, method = method,
                                   pip = TRUE, ...))
}

#' Direct access to the Python package
#'
#' `pyspiro_module()` returns the imported Python module (a \pkg{reticulate}
#' object) for anything this package does not wrap; `pyspiro_version()`
#' returns its version.
#'
#' Versions correspond: R package version X.Y.Z uses exactly the Python
#' package pyspiro X.Y.Z (R-only fixes are released as X.Y.Z.N). The
#' automatically provisioned environment always has the matching version; a
#' user-managed environment with another version gives a warning. `spiro_object()` returns a cached instance of a
#' \pkg{pyspiro} class, e.g. to call its scalar methods directly or to pass
#' it, possibly subclassed in Python, as `equation` to [spiro_compute()].
#'
#' @param name Class name, e.g. `"GLI_2012"` (case-insensitive).
#' @param options Named list of constructor arguments, e.g.
#'   `list(spirometer = 2)` for `LOUW_1996`.
#' @return A Python object; `pyspiro_version()` a character string.
#' @examplesIf pyspiro_available()
#' pyspiro_version()
#' gli <- spiro_object("GLI_2012")
#' gli$percent(1L, 40, 175, 1L, gli$Parameters$FEV1, 3.2)
#' @export
pyspiro_module <- function() {
  bridge()
  .pyspiro$module
}

#' @rdname pyspiro_module
#' @export
pyspiro_version <- function() {
  bridge()$version()
}

#' @rdname pyspiro_module
#' @export
spiro_object <- function(name, options = list()) {
  check_string(name, "name")
  all_names <- c(equation_names(), spiro_classifiers()$classifier,
                 spiro_quotients()$quotient, "KOEGELENBERG_2013")
  name <- match_name(name, all_names, "class")
  bridge()$instance(name, as_kwargs(options))
}

# ── Internals ────────────────────────────────────────────────────────────────

bridge <- function() {
  if (is.null(.pyspiro$bridge)) {
    path <- system.file("python", package = "pyspiro")
    # Installed version, read from the package metadata without importing,
    # so that an incompatible version gets a clear message.
    installed <- tryCatch(
      reticulate::import("importlib.metadata")$version("pyspiro"),
      error = function(e) NA_character_)
    expected <- pyspiro_python_version()
    # The bridge imports pyspiro itself (guarding against a directory named
    # 'pyspiro' in the working directory). No __pycache__ is written into
    # the installed package.
    b <- tryCatch({
      sys <- reticulate::import("sys", convert = TRUE)
      old <- sys$dont_write_bytecode
      reticulate::py_set_attr(sys, "dont_write_bytecode", TRUE)
      on.exit(reticulate::py_set_attr(sys, "dont_write_bytecode", old), add = TRUE)
      reticulate::import_from_path("rpyspiro", path = path)
    }, error = function(e) {
      hint <- if (!is.na(installed) && !version_matches(installed, expected)) {
        sprintf(paste0("  The Python environment has pyspiro %s, but this R ",
                       "package needs pyspiro %s. Install it with ",
                       "install_pyspiro() or pip install pyspiro==%s, or let ",
                       "reticulate provision it (see vignette(\"setup\", ",
                       "package = \"pyspiro\"))."), installed, expected, expected)
      } else {
        paste0("  By default it is provisioned automatically through ",
               "reticulate::py_require(); this needs internet access on first ",
               "use. See vignette(\"setup\", package = \"pyspiro\") for ",
               "alternatives and troubleshooting.")
      }
      stop("The Python package 'pyspiro' could not be loaded.\n",
           "  Reason: ", clean_python_error(conditionMessage(e)), "\n", hint,
           call. = FALSE)
    })
    .pyspiro$module <- reticulate::py_get_attr(b, "pyspiro")
    .pyspiro$bridge <- b
    check_python_version(b$version())
  }
  .pyspiro$bridge
}

# Call a bridge function, turn Python errors into R errors and re-signal
# the Python warnings it collected.
bridge_call <- function(fun, ...) {
  b <- bridge()
  res <- tryCatch(
    b[[fun]](...),
    error = function(e) stop(clean_python_error(conditionMessage(e)), call. = FALSE)
  )
  warns <- unique(unlist(res[["warnings"]]))
  for (w in warns) warning(w, call. = FALSE)
  res
}

clean_python_error <- function(msg) {
  msg <- sub("\\s*Run `reticulate::py_last_error\\(\\)` for details\\.?\\s*$", "", msg)
  msg <- gsub("pass (\\w+)_col='<column_name>' to compute\\(\\)",
              "supply the `\\1` argument", msg)
  msg
}

as_kwargs <- function(options) {
  if (is.null(options) || length(options) == 0L) {
    return(reticulate::dict())
  }
  if (!is.list(options) || is.null(names(options)) || any(names(options) == "")) {
    stop("`options` must be a named list of constructor arguments.", call. = FALSE)
  }
  do.call(reticulate::dict, options)
}

np_double <- function(x) reticulate::np_array(as.double(x), dtype = "float64")

py_list <- function(x) as.list(x)

from_py_double <- function(x) {
  x <- as.double(x)
  x[is.nan(x)] <- NA_real_
  x
}

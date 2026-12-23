# Package state: the bridge module and cached metadata.
.pyspiro <- new.env(parent = emptyenv())

# Versioning: R package X.Y.Z (or X.Y.Z.N for R-only fixes) uses exactly
# the Python package pyspiro X.Y.Z. The pin is derived from DESCRIPTION, so
# bumping `Version:` there is the only change needed for a release.
pyspiro_python_version <- function() {
  v <- unlist(utils::packageVersion("pyspiro"))
  v <- c(v, 0L, 0L)[1:3]
  paste(v, collapse = ".")
}

pyspiro_requirement <- function() paste0("pyspiro==", pyspiro_python_version())

.onLoad <- function(libname, pkgname) {
  # Declare the Python dependency. reticulate resolves it the first time
  # Python is started (by default in an ephemeral, cached environment
  # managed by 'uv'); nothing is downloaded or started at load time.
  # Opt out with options(pyspiro.py_require = FALSE), e.g. when
  # RETICULATE_PYTHON points to an environment that already has pyspiro.
  if (isTRUE(getOption("pyspiro.py_require", TRUE))) {
    tryCatch(
      reticulate::py_require(pyspiro_requirement(), python_version = ">=3.10"),
      error = function(e) NULL
    )
  }
}

# Warn once if the Python pyspiro in use is not the version this R package
# was built and tested for (possible with a user-managed environment).
version_core <- function(v) {
  paste(utils::head(strsplit(sub("[^0-9.].*$", "", v), ".", fixed = TRUE)[[1]], 3),
        collapse = ".")
}

version_matches <- function(found, expected) identical(version_core(found), expected)

check_python_version <- function(found) {
  expected <- pyspiro_python_version()
  if (!version_matches(found, expected)) {
    warning(sprintf(
      paste0("The Python package pyspiro %s is in use, but this R package ",
             "(version %s) is built and tested for pyspiro %s. Results and ",
             "available equations may differ. Install the matching version ",
             "with install_pyspiro(), or let reticulate provision it ",
             "(see vignette(\"setup\", package = \"pyspiro\"))."),
      found, as.character(utils::packageVersion("pyspiro")), expected),
      call. = FALSE)
  }
  invisible(found)
}

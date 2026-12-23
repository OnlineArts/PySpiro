## Submission

First submission of pyspiro 1.0.2, an R interface to the Python package
'pyspiro' (https://pypi.org/project/pyspiro/) via 'reticulate'.

## Test environments

* local: Ubuntu 26.04 LTS, R 4.5.3, `R CMD check --as-cran`
  * without Python (as on CRAN machines)
  * with Python 3.14 and pyspiro 1.0.2, `NOT_CRAN=true` (all tests and
    examples run)
* win-builder: R-devel (2026-12-21 r91136 ucrt), Windows Server 2022 x64

## Python dependency

* The package declares its Python dependency with `reticulate::py_require()`
  in `.onLoad()`, pinned to the Python package version that equals the
  first three components of this package's version (`pyspiro==1.0.2`).
  This only records the requirement; Python is neither started nor
  downloaded at load time.
* Examples run only if `pyspiro_available()` is TRUE. On check machines (not
  interactive, `NOT_CRAN` unset, Python not running) it returns FALSE without
  starting Python, so no environment is provisioned and nothing is written
  to the user's home directory during checks.
* Tests that need Python call `skip_on_cran()`. The tests of the R-side
  input handling run everywhere.
* Two vignettes are precomputed (static output) and the third evaluates no
  code, so building them needs no Python.
* The example of `install_pyspiro()` is wrapped in `\dontrun{}` because it
  creates a Python environment in the user's home directory and downloads
  packages.

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release.

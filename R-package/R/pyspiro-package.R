#' pyspiro: Lung Function Reference Equations via the 'pyspiro' Python Package
#'
#' An R interface to the Python package \pkg{pyspiro}: reference equations for
#' spirometry, static lung volumes, diffusion capacity, oscillometry and
#' multiple breath washout, together with severity classifiers and
#' physiological quotients.
#'
#' \strong{For research use only.} The results must not be used for clinical
#' decision making, diagnosis or any medical purpose.
#'
#' @section Main functions:
#' \describe{
#'   \item{[spiro_compute()]}{percent predicted, z-scores, LLN, ULN and
#'     predicted values for a cohort}
#'   \item{[spiro_compare()]}{the same parameter across equations}
#'   \item{[spiro_classify()]}{severity classifiers and scores}
#'   \item{[spiro_quotient()]}{physiological quotients}
#'   \item{[spiro_centiles()]}{centile curves across age}
#'   \item{[spiro_equations()], [spiro_parameters()], [spiro_doc()]}{what
#'     is available, and the documentation and citation of each class}
#' }
#'
#' @section Python setup:
#' The package declares its Python dependency with
#' [reticulate::py_require()]. The first call that needs Python provisions
#' a cached environment with \pkg{pyspiro} automatically. See
#' [install_pyspiro()] to use a persistent environment instead, and
#' [pyspiro_available()] to check availability.
#'
#' @section Versioning:
#' The R package and the Python package share version numbers: R pyspiro
#' X.Y.Z uses exactly Python pyspiro X.Y.Z (pinned with `pyspiro==X.Y.Z`).
#' Fixes to the R side only are released as X.Y.Z.N and keep the pin.
#'
#' @section Options:
#' \describe{
#'   \item{`pyspiro.py_require`}{set to `FALSE` before loading the package
#'     to skip the automatic dependency declaration (e.g. when
#'     `RETICULATE_PYTHON` selects an environment that has \pkg{pyspiro}).}
#' }
#'
#' @keywords internal
"_PACKAGE"

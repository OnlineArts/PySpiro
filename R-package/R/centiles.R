#' Centile curves across age
#'
#' Computes reference centile curves of a parameter across an age range for
#' a given sex and height, e.g. for growth-chart style figures. For LMS
#' equations any centile is available, from
#' \eqn{M (1 + z L S)^{1/L}}{M (1 + z L S)^(1/L)}. For other equations only
#' the published quantities are returned: the LLN (5th), predicted (50th)
#' and ULN (95th) values, where defined.
#'
#' @inheritParams spiro_compute
#' @param parameter A single parameter name.
#' @param sex,height,ethnicity,weight Single values for the reference
#'   individual (see [spiro_compute()]).
#' @param ages Ages at which to evaluate; default 200 points across the age
#'   range of the parameter for this sex.
#' @param percentiles Centiles (in %) for LMS equations.
#' @return A data frame of class `spiro_centiles` with columns `age`,
#'   `centile` and `value`, with a [plot()][plot.spiro_centiles] method.
#' @examplesIf pyspiro_available()
#' cc <- spiro_centiles("GLI_2012", "FEV1", sex = 1, height = 175,
#'                      ethnicity = 1)
#' head(cc)
#' plot(cc, age = c(30, 55), value = c(4.1, 2.9))
#' @export
spiro_centiles <- function(equation, parameter, sex, height, ethnicity = NULL,
                           weight = NULL, ages = NULL,
                           percentiles = c(5, 25, 50, 75, 95),
                           options = list()) {
  eq <- resolve_equation(equation)
  check_string(parameter, "parameter")
  for (arg in c("sex", "height")) {
    if (length(get(arg)) != 1L) stop(sprintf("`%s` must be a single value.", arg), call. = FALSE)
  }
  info <- equation_table()
  row <- match(eq$name, info$equation)
  if (is.null(ages)) {
    sex_code <- as_spiro_sex(sex)
    rng <- if (is.na(sex_code)) c(NA, NA) else
      from_py_double(unlist(bridge_call("age_range", eq$key, as_kwargs(options),
                                        sex_code, parameter)$values))
    if (anyNA(rng)) {
      stop(eq$name, " declares no age range; supply `ages`.", call. = FALSE)
    }
    ages <- seq(rng[1], rng[2], length.out = 200)
  }
  ages <- as_number(ages, "ages")
  lms_model <- !is.na(row) && info$model[row] == "LMS"

  if (lms_model) {
    if (!is.numeric(percentiles) || any(percentiles <= 0 | percentiles >= 100)) {
      stop("`percentiles` must lie strictly between 0 and 100.", call. = FALSE)
    }
    lms <- spiro_lms(equation = eq$key, parameter = parameter, sex = sex,
                     age = ages, height = height, ethnicity = ethnicity,
                     options = options)
    out <- do.call(rbind, lapply(percentiles, function(p) {
      z <- stats::qnorm(p / 100)
      value <- ifelse(lms$L != 0,
                      lms$M * (1 + z * lms$L * lms$S)^(1 / lms$L),
                      lms$M * exp(z * lms$S))
      data.frame(age = ages, centile = p, value = value)
    }))
    type <- "LMS"
  } else {
    res <- spiro_compute(equation = eq$key, parameters = parameter,
                         metrics = c("lln", "predicted", "uln"), sex = sex,
                         age = ages, height = height, ethnicity = ethnicity,
                         weight = weight, names = "{metric}", options = options)
    out <- rbind(data.frame(age = ages, centile = 5, value = res$lln),
                 data.frame(age = ages, centile = 50, value = res$predicted),
                 data.frame(age = ages, centile = 95, value = res$uln))
    out <- out[!stats::ave(is.na(out$value), out$centile, FUN = all), , drop = FALSE]
    type <- "LLN/predicted/ULN"
  }
  rownames(out) <- NULL
  structure(out, class = c("spiro_centiles", "data.frame"),
            equation = eq$name, parameter = parameter, sex = sex,
            height = height, type = type)
}

#' Plot centile curves
#'
#' @param x A `spiro_centiles` object from [spiro_centiles()].
#' @param age,value Optional measurements to overlay as points.
#' @param col Line colours, one per centile.
#' @param main,xlab,ylab Title and axis labels.
#' @param ... Further arguments passed to [graphics::plot()].
#' @return `x`, invisibly.
#' @examplesIf pyspiro_available()
#' cc <- spiro_centiles("GLI_2021", "TLC", sex = 0, height = 165,
#'                      percentiles = c(5, 50, 95))
#' plot(cc, age = 48, value = 4.2, col = c("grey40", "black", "grey40"),
#'      main = "TLC, female, 165 cm")
#' @export
plot.spiro_centiles <- function(x, age = NULL, value = NULL, col = NULL,
                                main = NULL, xlab = "Age (years)",
                                ylab = attr(x, "parameter"), ...) {
  centiles <- sort(unique(x$centile))
  if (is.null(col)) {
    col <- grDevices::hcl.colors(max(length(centiles), 2), "Dark 3")[seq_along(centiles)]
  }
  col <- rep_len(col, length(centiles))
  if (is.null(main)) {
    main <- sprintf("%s %s (%s, %g cm)", attr(x, "equation"), attr(x, "parameter"),
                    if (identical(as_spiro_sex(attr(x, "sex")), 1)) "male" else "female",
                    attr(x, "height"))
  }
  yr <- range(c(x$value, value), na.rm = TRUE)
  graphics::plot(range(x$age), yr, type = "n", main = main, xlab = xlab,
                 ylab = ylab, ...)
  for (i in seq_along(centiles)) {
    d <- x[x$centile == centiles[i], , drop = FALSE]
    graphics::lines(d$age, d$value, col = col[i],
                    lty = if (centiles[i] == 50) 1 else 2, lwd = if (centiles[i] == 50) 2 else 1)
  }
  if (!is.null(age) && !is.null(value)) {
    graphics::points(age, value, pch = 19)
  }
  labels <- if (identical(attr(x, "type"), "LMS")) paste0(centiles, "th") else
    c("5" = "LLN", "50" = "Predicted", "95" = "ULN")[as.character(centiles)]
  graphics::legend("topright", legend = labels, col = col,
                   lty = ifelse(centiles == 50, 1, 2), bty = "n")
  invisible(x)
}

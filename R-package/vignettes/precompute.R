# Knit the precomputed vignettes. Run from the package root where Python and
# pyspiro (of the package's version) are available:
#   Rscript vignettes/precompute.R
# CRAN builds the resulting static .Rmd files without Python. setup.Rmd is
# not precomputed: it evaluates no code.
# Output is forced to English, whatever the system locale: R messages,
# warnings and printed text (e.g. citation()) end up verbatim in the vignettes.
local({
  old_lang <- Sys.setLanguage("en")
  old_env <- Sys.getenv("LANGUAGE", unset = NA)
  Sys.setenv(LANGUAGE = "en")
  old_msg <- Sys.getlocale("LC_MESSAGES")
  invisible(Sys.setlocale("LC_MESSAGES", "C"))
  old <- setwd("vignettes")
  on.exit({
    setwd(old)
    invisible(Sys.setlocale("LC_MESSAGES", old_msg))
    if (is.na(old_env)) Sys.unsetenv("LANGUAGE") else Sys.setenv(LANGUAGE = old_env)
    Sys.setLanguage(old_lang)
  })
  for (f in c("pyspiro", "workflows")) {
    knitr::knit(paste0(f, ".Rmd.orig"), paste0(f, ".Rmd"),
                envir = new.env(parent = globalenv()))
  }
})

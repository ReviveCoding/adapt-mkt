options(repos = c(CRAN = "https://cloud.r-project.org"))

cat("R=", R.version.string, "\n", sep = "")
for (package in c("Boom", "BoomSpikeSlab", "bsts", "CausalImpact")) {
  cat(package, "=", if (requireNamespace(package, quietly = TRUE)) {
    as.character(utils::packageVersion(package))
  } else {
    "MISSING"
  }, "\n", sep = "")
}

if (!requireNamespace("BoomSpikeSlab", quietly = TRUE)) {
  install.packages(
    "https://cran.r-project.org/src/contrib/Archive/BoomSpikeSlab/BoomSpikeSlab_1.2.6.tar.gz",
    repos = NULL,
    type = "source"
  )
}
if (!requireNamespace("xts", quietly = TRUE)) {
  install.packages("xts", dependencies = NA)
}
if (!requireNamespace("bsts", quietly = TRUE)) {
  install.packages(
    "https://cran.r-project.org/src/contrib/Archive/bsts/bsts_0.9.10.tar.gz",
    repos = NULL,
    type = "source"
  )
}
if (!requireNamespace("CausalImpact", quietly = TRUE)) {
  install.packages(
    "https://cran.r-project.org/src/contrib/Archive/CausalImpact/CausalImpact_1.3.0.tar.gz",
    repos = NULL,
    type = "source"
  )
}

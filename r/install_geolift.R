options(repos = c(CRAN = "https://cloud.r-project.org"))

archive_sources <- c(
  Boom = "https://cran.r-project.org/src/contrib/Archive/Boom/Boom_0.9.15.tar.gz",
  BoomSpikeSlab = "https://cran.r-project.org/src/contrib/Archive/BoomSpikeSlab/BoomSpikeSlab_1.2.6.tar.gz",
  bsts = "https://cran.r-project.org/src/contrib/Archive/bsts/bsts_0.9.10.tar.gz",
  CausalImpact = "https://cran.r-project.org/src/contrib/Archive/CausalImpact/CausalImpact_1.3.0.tar.gz"
)
for (package in names(archive_sources)) {
  if (package == "bsts" && !requireNamespace("xts", quietly = TRUE)) {
    install.packages("xts", dependencies = NA, quiet = TRUE)
  }
  if (!requireNamespace(package, quietly = TRUE)) {
    install.packages(archive_sources[[package]], repos = NULL, type = "source", quiet = TRUE)
  }
}
if (!requireNamespace("MarketMatching", quietly = TRUE)) {
  remotes::install_github(
    "klarsen1/MarketMatching",
    dependencies = NA,
    upgrade = "never",
    quiet = TRUE
  )
}

remotes::install_github(
  "ebenmichael/augsynth@7a90ea48877fae7925a72cb50bc03a315bc7c042",
  dependencies = NA,
  upgrade = "never",
  quiet = TRUE
)
remotes::install_github(
  "facebookincubator/GeoLift@db34ea4299ff0e28515ebac502b78c076c93c905",
  dependencies = NA,
  upgrade = "never",
  quiet = TRUE
)

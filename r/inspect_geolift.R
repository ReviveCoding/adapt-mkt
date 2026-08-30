options(width = 160)

if (!requireNamespace("GeoLift", quietly = TRUE)) {
  stop("GeoLift is not installed")
}

cat("GeoLift_version=", as.character(utils::packageVersion("GeoLift")), "\n", sep = "")
cat("GeoLift_path=", find.package("GeoLift"), "\n", sep = "")
cat("exports\n")
print(sort(getNamespaceExports("GeoLift")))
cat("datasets\n")
print(utils::data(package = "GeoLift")$results[, c("Item", "Title"), drop = FALSE])
for (name in c(
  "GeoDataRead",
  "GeoLiftMarketSelection",
  "GeoLiftPower",
  "GeoLift",
  "MultiCellMarketSelection",
  "MultiCellPower",
  "GeoLiftMultiCell"
)) {
  if (exists(name, envir = asNamespace("GeoLift"), inherits = FALSE)) {
    cat("formals:", name, "\n")
    print(formals(get(name, envir = asNamespace("GeoLift"))))
  }
}

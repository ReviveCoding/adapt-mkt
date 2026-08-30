args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: inspect_saved_geolift_object.R INPUT_RDS")
result <- readRDS(args[[1]])
for (i in seq_along(result$results)) {
  cell <- result$results[[i]]
  cat("CELL", i, "RESULTS\n")
  str(cell$results, max.level = 3)
  cat("INFERENCE\n")
  str(cell$inference, max.level = 3)
  cat("OBSERVED_AND_PREDICTED\n")
  str(list(y_obs = cell$y_obs, y_hat = cell$y_hat), max.level = 2)
}

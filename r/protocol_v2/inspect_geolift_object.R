args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: inspect_geolift_object.R OUTPUT_RDS")
suppressPackageStartupMessages(library(GeoLift))
set.seed(128074828)
data("GeoLift_Test_MultiCell", package = "GeoLift")
panel <- GeoDataRead(
  data = GeoLift_Test_MultiCell,
  date_id = "date",
  location_id = "location",
  Y_id = "Y",
  X = c(),
  format = "yyyy-mm-dd",
  summary = FALSE
)
result <- GeoLiftMultiCell(
  data = panel,
  locations = list(cell_1 = list("chicago"), cell_2 = list("honolulu")),
  treatment_start_time = 91,
  treatment_end_time = 105,
  alpha = 0.05,
  model = "None",
  fixed_effects = TRUE,
  ConfidenceIntervals = TRUE,
  method = "conformal",
  stat_test = "Positive",
  winner_declaration = TRUE,
  ns = 100
)
dir.create(dirname(args[[1]]), recursive = TRUE, showWarnings = FALSE)
saveRDS(result, args[[1]])
cat("MULTI_NAMES\n")
dput(names(result))
for (i in seq_along(result$results)) {
  cell <- result$results[[i]]
  cat("CELL", i, "CLASS\n")
  dput(class(cell))
  cat("NAMES\n")
  dput(names(cell))
  cat("SUMMARY_STRUCTURE\n")
  str(cell$summary, max.level = 2)
  cat("SCALARS\n")
  dput(list(
    ATT = cell$ATT,
    incremental = cell$incremental,
    lower = cell$lower_bound,
    upper = cell$upper_bound,
    start = cell$TreatmentStart,
    end = cell$TreatmentEnd,
    test = cell$stat_test,
    test_id = cell$test_id,
    confidence = cell$ConfidenceIntervals
  ))
}

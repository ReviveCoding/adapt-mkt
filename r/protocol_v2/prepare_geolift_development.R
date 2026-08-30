args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: prepare_geolift_development.R OUTPUT_CSV OUTPUT_SPEC_JSON PROTOCOL_IDENTITY")
}
suppressPackageStartupMessages(library(GeoLift))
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
write_atomic <- function(path, writer) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  temporary <- tempfile(pattern = paste0(".", basename(path), "."), tmpdir = dirname(path))
  on.exit(unlink(temporary), add = TRUE)
  writer(temporary)
  if (!file.rename(temporary, path)) stop(paste("failed to atomically publish", path))
}
write_atomic(args[[1]], function(path) utils::write.csv(panel, path, row.names = FALSE))
spec <- list(
  protocol_status = "DEVELOPMENT_ONLY_OBSERVED_INFERENCE_SEALED",
  protocol_identity = args[[3]],
  seed = 128074828,
  cells = list(cell_1 = list("chicago"), cell_2 = list("honolulu")),
  treatment_start = 91,
  treatment_end = 105,
  alpha = 0.05,
  model = "None",
  fixed_effects = TRUE,
  confidence_intervals = TRUE,
  method = "conformal",
  statistical_test = "Positive",
  simulations = 100
)
write_atomic(args[[2]], function(path) {
  jsonlite::write_json(spec, path, auto_unbox = TRUE, pretty = TRUE, digits = 15)
})

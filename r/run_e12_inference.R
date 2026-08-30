args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: Rscript r/run_e12_inference.R OBSERVED_CSV OUTPUT_JSON OUTPUT_RDS")
}
observed_path <- args[[1]]
output_path <- args[[2]]
rds_path <- args[[3]]
options(width = 160)
suppressPackageStartupMessages(library(GeoLift))

observed <- utils::read.csv(observed_path, stringsAsFactors = FALSE)
required <- c("location", "time", "Y")
if (!all(required %in% names(observed))) {
  stop("observed E12 panel lacks required columns")
}

locations <- list(
  cell_1 = list("geo_00"),
  cell_2 = list("geo_01")
)
result <- GeoLiftMultiCell(
  data = observed,
  locations = locations,
  treatment_start_time = 81,
  treatment_end_time = 92,
  alpha = 0.05,
  model = "None",
  fixed_effects = TRUE,
  ConfidenceIntervals = TRUE,
  method = "conformal",
  stat_test = "Positive",
  winner_declaration = TRUE
)

deep <- capture.output(summary(result, table = FALSE))
markers <- grep("Cell [0-9]+ Results", deep)
if (length(markers) != 2) {
  stop("could not identify two GeoLift cell summaries")
}

number_after <- function(block, label) {
  line <- grep(label, block, value = TRUE, fixed = TRUE)
  if (length(line) != 1) {
    stop(paste("missing or repeated GeoLift summary field", label))
  }
  as.numeric(trimws(sub(".*:", "", line)))
}

parse_cell <- function(index) {
  start <- markers[[index]]
  end <- if (index < length(markers)) markers[[index + 1]] - 1 else length(deep)
  block <- deep[start:end]
  lift_line <- grep("Percent Lift:", block, value = TRUE, fixed = TRUE)
  ci_line <- grep("Confidence Interval:", block, value = TRUE, fixed = TRUE)
  if (length(lift_line) != 1 || length(ci_line) != 1) {
    stop("GeoLift summary lacks lift or confidence interval")
  }
  lift <- as.numeric(sub("%.*", "", sub(".*:", "", lift_line))) / 100
  lower <- as.numeric(sub(".*\\(([-+0-9.eE]+),.*", "\\1", ci_line))
  upper <- as.numeric(sub(".*, *([-+0-9.eE]+)\\).*", "\\1", ci_line))
  list(
    percent_lift = lift,
    incremental_y = number_after(block, "Incremental Y:"),
    average_att = number_after(block, "Average ATT:"),
    p_value = number_after(block, "P-value:"),
    ci_lower_incremental_y = lower,
    ci_upper_incremental_y = upper
  )
}

receipt <- list(
  experiment = "E12",
  protocol_status = "LOCKED_INFERENCE_SEALED_BEFORE_TRUTH_REVEAL",
  status = "PASS",
  actual_meta_geolift = TRUE,
  GeoLift_version = as.character(utils::packageVersion("GeoLift")),
  observed_path = observed_path,
  observed_rows = nrow(observed),
  observed_locations = length(unique(observed$location)),
  observed_periods = length(unique(observed$time)),
  truth_input_received = FALSE,
  cells = list(cell_1 = parse_cell(1), cell_2 = parse_cell(2)),
  result_class = class(result),
  result_names = names(result),
  printed_summary = deep,
  rds_path = rds_path
)

dir.create(dirname(rds_path), recursive = TRUE, showWarnings = FALSE)
saveRDS(result, rds_path)
dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
temporary <- tempfile(pattern = paste0(".", basename(output_path), "."), tmpdir = dirname(output_path))
jsonlite::write_json(receipt, temporary, auto_unbox = TRUE, pretty = TRUE, null = "null", digits = 15)
if (!file.rename(temporary, output_path)) {
  stop("failed to atomically publish E12 inference JSON")
}

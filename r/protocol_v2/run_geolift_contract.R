args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop("usage: run_geolift_contract.R OBSERVED_CSV SPEC_JSON OUTPUT_JSON OUTPUT_RDS")
}
suppressPackageStartupMessages(library(GeoLift))
observed_path <- args[[1]]
spec_path <- args[[2]]
output_path <- args[[3]]
rds_path <- args[[4]]
observed <- utils::read.csv(observed_path, stringsAsFactors = FALSE)
spec <- jsonlite::read_json(spec_path, simplifyVector = TRUE)
required <- c("location", "time", "Y")
if (!all(required %in% names(observed))) stop("observed panel lacks location, time, or Y")
if (!all(is.finite(observed$Y))) stop("observed outcome contains non-finite values")
raw_seed <- as.numeric(spec$seed)
if (!is.finite(raw_seed) || raw_seed < 0 || raw_seed > 4294967295) {
  stop("spec seed must be a finite uint32 value")
}
r_seed <- if (raw_seed <= .Machine$integer.max && raw_seed >= 1) {
  as.integer(raw_seed)
} else {
  reduced <- raw_seed %% .Machine$integer.max
  as.integer(if (reduced == 0) 1 else reduced)
}
seed_fallback <- if (r_seed == raw_seed) "none" else "r_seed_uint32_to_int31"
set.seed(r_seed)

warnings_seen <- character()
result <- withCallingHandlers(
  GeoLiftMultiCell(
    data = observed,
    locations = lapply(spec$cells, function(locations) as.list(as.character(locations))),
    treatment_start_time = as.integer(spec$treatment_start),
    treatment_end_time = as.integer(spec$treatment_end),
    alpha = as.numeric(spec$alpha),
    model = as.character(spec$model),
    fixed_effects = isTRUE(spec$fixed_effects),
    ConfidenceIntervals = isTRUE(spec$confidence_intervals),
    method = as.character(spec$method),
    stat_test = as.character(spec$statistical_test),
    winner_declaration = TRUE,
    ns = as.integer(spec$simulations)
  ),
  warning = function(warning) {
    warnings_seen <<- c(warnings_seen, conditionMessage(warning))
    invokeRestart("muffleWarning")
  }
)
if (!inherits(result, "GeoLiftMultiCell") || length(result$results) != length(spec$cells)) {
  stop("GeoLiftMultiCell returned an incompatible structured object")
}

remote_sha <- utils::packageDescription("GeoLift", fields = "RemoteSha")
if (is.na(remote_sha)) stop("GeoLift RemoteSha is unavailable")
input_sha <- digest::digest(file = observed_path, algo = "sha256", serialize = FALSE)
cell_names <- names(spec$cells)
cells <- lapply(seq_along(result$results), function(index) {
  cell <- result$results[[index]]
  inference <- cell$inference
  if (!is.data.frame(inference) || nrow(inference) != 1) {
    stop(paste("cell", index, "lacks one-row structured inference"))
  }
  p_value <- as.numeric(inference$pvalue[[1]])
  list(
    cell_id = cell_names[[index]],
    treated_locations = unname(as.list(as.character(cell$test_id$name))),
    treatment_start = as.integer(cell$TreatmentStart),
    treatment_end = as.integer(cell$TreatmentEnd),
    lift_percentage = as.numeric(inference$Perc.Lift[[1]]),
    incremental_y = as.numeric(cell$incremental),
    att = as.numeric(inference$ATT[[1]]),
    p_value = p_value,
    confidence_level = 1 - as.numeric(spec$alpha),
    confidence_interval_lower = as.numeric(cell$lower_bound),
    confidence_interval_upper = as.numeric(cell$upper_bound),
    statistical_test_type = as.character(cell$stat_test),
    significance_status = if (p_value <= as.numeric(spec$alpha)) "significant" else "not_significant",
    prognostic_function = as.character(cell$summary$progfunc),
    warnings = character(),
    fallback_status = seed_fallback
  )
})
receipt <- list(
  schema_version = "2.0.0",
  protocol_status = as.character(spec$protocol_status),
  protocol_identity = as.character(spec$protocol_identity),
  actual_meta_geolift = TRUE,
  package_name = "GeoLift",
  package_version = as.character(utils::packageVersion("GeoLift")),
  package_commit = unname(remote_sha),
  inference_input_path = observed_path,
  inference_input_sha256 = input_sha,
  truth_input_received = FALSE,
  cells = cells,
  warnings = unname(as.list(unique(c(
    warnings_seen,
    if (seed_fallback == "none") character() else paste("R RNG seed normalized to", r_seed)
  )))),
  fallback_status = seed_fallback
)

atomic_publish <- function(path, writer) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  temporary <- tempfile(pattern = paste0(".", basename(path), "."), tmpdir = dirname(path))
  on.exit(unlink(temporary), add = TRUE)
  writer(temporary)
  if (!file.rename(temporary, path)) stop(paste("failed to atomically publish", path))
}
atomic_publish(rds_path, function(path) saveRDS(result, path))
atomic_publish(output_path, function(path) {
  jsonlite::write_json(receipt, path, auto_unbox = TRUE, pretty = TRUE, null = "null", digits = 15)
})

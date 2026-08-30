args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) {
  stop("usage: Rscript r/run_e11.R OUTPUT_JSON")
}
output_path <- args[[1]]
options(width = 160)
suppressPackageStartupMessages(library(GeoLift))

set.seed(5101)
data("GeoLift_PreTest", package = "GeoLift")
data("GeoLift_Test", package = "GeoLift")
data("GeoLift_Test_MultiCell", package = "GeoLift")

pre <- GeoDataRead(
  data = GeoLift_PreTest,
  date_id = "date",
  location_id = "location",
  Y_id = "Y",
  X = c(),
  format = "yyyy-mm-dd",
  summary = FALSE
)
test <- GeoDataRead(
  data = GeoLift_Test,
  date_id = "date",
  location_id = "location",
  Y_id = "Y",
  X = c(),
  format = "yyyy-mm-dd",
  summary = FALSE
)
multi_test <- GeoDataRead(
  data = GeoLift_Test_MultiCell,
  date_id = "date",
  location_id = "location",
  Y_id = "Y",
  X = c(),
  format = "yyyy-mm-dd",
  summary = FALSE
)

market_selection <- GeoLiftMarketSelection(
  data = pre,
  treatment_periods = c(10),
  N = c(2),
  effect_size = c(0, 0.05, 0.10),
  lookback_window = 1,
  include_markets = c("chicago"),
  holdout = c(0.5, 1),
  cpic = 1,
  alpha = 0.1,
  fixed_effects = TRUE,
  Correlations = FALSE,
  print = FALSE,
  parallel = FALSE,
  side_of_test = "two_sided",
  ns = 100
)

power <- GeoLiftPower(
  data = pre,
  locations = c("chicago", "portland"),
  effect_size = c(-0.10, 0, 0.10),
  lookback_window = 1,
  treatment_periods = 10,
  cpic = 1,
  side_of_test = "two_sided",
  parallel = FALSE,
  ns = 100
)

single <- GeoLift(
  Y_id = "Y",
  data = test,
  locations = c("chicago"),
  treatment_start_time = 91,
  treatment_end_time = 105,
  alpha = 0.05,
  model = "None",
  fixed_effects = TRUE,
  ConfidenceIntervals = TRUE,
  method = "conformal",
  stat_test = "Positive",
  ns = 100
)

multi_locations <- list(
  cell_1 = list("chicago"),
  cell_2 = list("honolulu")
)
multi <- GeoLiftMultiCell(
  data = multi_test,
  locations = multi_locations,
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

safe_frame <- function(value, limit = 20) {
  candidate <- tryCatch(as.data.frame(value), error = function(e) NULL)
  if (is.null(candidate)) {
    return(NULL)
  }
  utils::head(candidate, limit)
}

remote_sha <- function(package) {
  value <- utils::packageDescription(package, fields = "RemoteSha")
  if (is.na(value)) NULL else unname(value)
}

receipt <- list(
  experiment = "E11",
  protocol_status = "DEVELOPMENT_ONLY",
  status = "PASS",
  actual_meta_geolift = TRUE,
  versions = list(
    R = R.version.string,
    GeoLift = as.character(utils::packageVersion("GeoLift")),
    augsynth = as.character(utils::packageVersion("augsynth")),
    MarketMatching = as.character(utils::packageVersion("MarketMatching")),
    CausalImpact = as.character(utils::packageVersion("CausalImpact")),
    bsts = as.character(utils::packageVersion("bsts")),
    Boom = as.character(utils::packageVersion("Boom"))
  ),
  remote_commits = list(
    GeoLift = remote_sha("GeoLift"),
    augsynth = remote_sha("augsynth"),
    MarketMatching = remote_sha("MarketMatching")
  ),
  official_data = list(
    pre_rows = nrow(pre),
    test_rows = nrow(test),
    multi_test_rows = nrow(multi_test),
    locations = length(unique(pre$location)),
    pretreatment_periods = length(unique(pre$time))
  ),
  market_selection = list(
    class = class(market_selection),
    names = names(market_selection),
    best_markets = safe_frame(market_selection$BestMarkets)
  ),
  power = list(
    class = class(power),
    names = names(power),
    rows = safe_frame(power)
  ),
  single_cell = list(
    class = class(single),
    names = names(single),
    printed_summary = capture.output(print(single))
  ),
  multi_cell = list(
    class = class(multi),
    names = names(multi),
    printed_summary = capture.output(print(multi))
  ),
  python_exchange = list(
    format = "JSON",
    inference_input_contains_truth = FALSE,
    output_path = output_path
  )
)

dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
temporary <- tempfile(pattern = paste0(".", basename(output_path), "."), tmpdir = dirname(output_path))
jsonlite::write_json(receipt, temporary, auto_unbox = TRUE, pretty = TRUE, null = "null", digits = 15)
if (!file.rename(temporary, output_path)) {
  stop("failed to atomically publish E11 JSON")
}

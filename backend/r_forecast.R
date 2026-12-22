# r_forecast.R - fits one linear trend per country and predicts a future year.
# Called from Python:  Rscript r_forecast.R input.csv output.csv 2023

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("Usage: Rscript r_forecast.R input.csv output.csv target_year")
}
input_file  <- args[1]
output_file <- args[2]
target_year <- as.numeric(args[3])

data <- read.csv(input_file, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
required <- c("geo", "year", "value")
if (!all(required %in% names(data))) {
  stop("Input must contain the columns: geo, year, value")
}

results <- list()
for (country in unique(data$geo)) {
  d <- data[data$geo == country & !is.na(data$value), ]
  if (nrow(d) < 2) next                      # need at least 2 points for a trend
  fit  <- lm(value ~ year, data = d)         # R's linear model
  pred <- predict(fit, newdata = data.frame(year = target_year))
  results[[length(results) + 1]] <- data.frame(
    geo = country,
    year = target_year,
    predicted_r = as.numeric(pred),
    slope = as.numeric(coef(fit)[["year"]]),
    points_used = nrow(d),
    stringsAsFactors = FALSE
  )
}
if (length(results) == 0) stop("No country had enough data points.")

out <- do.call(rbind, results)
write.csv(out, output_file, row.names = FALSE, fileEncoding = "UTF-8")
cat("R finished:", nrow(out), "countries forecast\n")
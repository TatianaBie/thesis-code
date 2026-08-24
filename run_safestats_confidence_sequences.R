#!/usr/bin/env Rscript

if (!requireNamespace("safestats", quietly = TRUE)) {
  stop("Install safestats first: install.packages('safestats')")
}

args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(script_arg)) {
  dirname(normalizePath(sub("^--file=", "", script_arg[[1]])))
} else {
  normalizePath(".")
}

paths_file <- file.path(root, "results", "normal_paths.csv.gz")
if (!file.exists(paths_file)) stop("Run run_simulations.py first")

alpha <- 0.05
deltas <- c(0.05, 0.1, 0.2, 0.5, 1)
paths <- read.csv(gzfile(paths_file), check.names = FALSE)
paths <- as.matrix(paths[, grepl("^n[0-9]+$", names(paths))])

one_path <- function(x, delta) {
  n <- seq_along(x)
  means <- cumsum(x) / n
  sds <- rep(NA_real_, length(x))
  sds[-1] <- sqrt(
    (cumsum(x * x)[-1] - n[-1] * means[-1]^2) / (n[-1] - 1)
  )
  bounds <- t(vapply(n, function(i) {
    safestats::computeConfidenceIntervalT(
      meanObs = means[i], sdObs = sds[i], nEff = i, nu = i - 1,
      deltaS = delta, ciValue = 1 - alpha
    )
  }, numeric(2)))
  cbind(lower = bounds[, 1], upper = bounds[, 2])
}

summaries <- vector("list", length(deltas))
for (index in seq_along(deltas)) {
  delta <- deltas[[index]]
  message("safestats confidence sequences: delta=", delta)
  results <- lapply(seq_len(nrow(paths)), function(i) one_path(paths[i, ], delta))
  lower <- vapply(results, function(z) z[, "lower"], numeric(ncol(paths)))
  upper <- vapply(results, function(z) z[, "upper"], numeric(ncol(paths)))
  widths <- upper - lower
  covered <- lower <= 0 & 0 <= upper
  simultaneous <- apply(covered, 2, function(z) cumprod(z) == 1)
  summaries[[index]] <- data.frame(
    effect = 0,
    n = seq_len(ncol(paths)),
    method = "Safe t-test (R safestats)",
    setting = sprintf("delta0=%g", delta),
    pointwise_coverage = rowMeans(covered),
    simultaneous_coverage = rowMeans(simultaneous),
    finite_proportion = rowMeans(is.finite(lower) & is.finite(upper)),
    median_width = apply(widths, 1, median),
    width_q25 = apply(widths, 1, quantile, probs = 0.25, names = FALSE),
    width_q75 = apply(widths, 1, quantile, probs = 0.75, names = FALSE),
    repetitions = nrow(paths),
    alpha = alpha
  )
}

write.csv(
  do.call(rbind, summaries),
  file.path(root, "results", "safestats_confidence_sequences.csv"),
  row.names = FALSE
)
message("Saved native safestats confidence-sequence summaries")

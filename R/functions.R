# =============================================================================
# Helper functions used in the labs
# Workshop: Intelligent Time-Series Data Preparation with R for Machine Learning
# =============================================================================

# Quality audit of a time-stamped data frame ----------------------------------
# df   : data frame with a POSIXct column called `time`
# vars : names of the measurement columns
audit_ts <- function(df, vars) {
  dt <- as.numeric(diff(df$time), units = "mins")
  main_step <- as.numeric(names(which.max(table(dt))))
  tibble::tibble(
    rows      = nrow(df),
    start     = min(df$time),
    end       = max(df$time),
    dup_times = sum(duplicated(df$time)),
    main_step = main_step,
    odd_steps = sum(dt != main_step),
    pct_na    = mean(is.na(as.matrix(df[vars]))) * 100
  )
}

# Saturation vapour pressure (kPa), Tetens equation; t in degrees Celsius ------
es <- function(t) 0.6108 * exp(17.27 * t / (t + 237.3))

# Root mean squared error and mean absolute error ------------------------------
rmse <- function(a, b) sqrt(mean((a - b)^2, na.rm = TRUE))
mae  <- function(a, b) mean(abs(a - b), na.rm = TRUE)

# Hide blocks of real values to test imputation methods ------------------------
# x     : numeric vector
# n     : number of blocks
# len   : block length (rows)
# seed  : random seed
mask_blocks <- function(x, n = 30, len = 6, seed = 2569) {
  set.seed(seed)
  ok <- which(!is.na(x))
  starts <- sample(ok[ok < length(x) - len], n)
  idx <- unique(unlist(lapply(starts, \(s) s:(s + len - 1))))
  idx <- idx[!is.na(x[idx])]
  x_mask <- x
  x_mask[idx] <- NA
  list(x_mask = x_mask, idx = idx)
}

# =============================================================================
# Lab 2: Repair, Engineer, Split            (slides: Modules 5–8)
# ปฏิบัติการที่ 2: จัดการค่าผิดปกติและค่าสูญหาย สร้างตัวแปร และแบ่งข้อมูล
#
# Input : outputs/lab1_hourly.rds   (run Lab 1 first)
# Output: outputs/lab2_clean_hourly.rds (used by Lab 3), outputs/lab2_train.rds, outputs/lab2_test.rds
#
# Order used here: detect outliers first, set the bad ones to NA, then impute.
# ลำดับในสคริปต์: ตรวจค่าผิดปกติก่อน แปลงค่าที่ผิดเป็น NA แล้วจึงเติมค่า
# เพื่อไม่ให้ค่าผิดปกติไปปนในการเติมค่า
# =============================================================================

library(tidyverse)
library(lubridate)
library(tsibble)
library(imputeTS)
library(slider)
library(forecast)
library(rsample)
source("R/functions.R")

ts_df <- readRDS("outputs/lab1_hourly.rds") |> as_tibble()

# -----------------------------------------------------------------------------
# Module 6  Outliers & anomalies (four layers)
# -----------------------------------------------------------------------------

# Layer 1: physical limits and rate of change
ts_df <- ts_df |>
  mutate(
    rh   = if_else(rh < 0 | rh > 100, NA_real_, rh),
    jump = abs(temp - lag(temp)) > 5,          # > 5 °C in one hour
    flag_rate = replace_na(jump, FALSE)
  )
ts_df |> filter(flag_rate) |> select(time, temp)

# Layer 2: Hampel filter on the de-seasonalised series
k <- 5   # 3 is the textbook value; noisy sensors need more
ts_df <- ts_df |>
  mutate(hr = hour(time)) |>
  group_by(hr) |>
  mutate(resid = temp - median(temp, na.rm = TRUE)) |>
  ungroup() |>
  mutate(
    med  = slide_dbl(resid, \(v) median(v, na.rm = TRUE),
                     .before = 12, .after = 12),
    madv = slide_dbl(resid, \(v) mad(v, na.rm = TRUE),
                     .before = 12, .after = 12),
    flag_hampel = replace_na(abs(resid - med) > k * madv, FALSE))
ts_df |> filter(flag_hampel) |> select(time, temp)

# Layer 3: STL-based outliers
out <- tsoutliers(ts(ts_df$temp, frequency = 24))
ts_df$time[out$index]
ts_df <- ts_df |> mutate(flag_stl = row_number() %in% out$index)

# Layer 4: flatline, same value for 6 hours or more (temperature and soil)
ts_df <- ts_df |>
  mutate(run_t = consecutive_id(temp),
         run_s = consecutive_id(soil)) |>
  group_by(run_t) |>
  mutate(flag_flat = n() >= 6 & !is.na(temp)) |>
  group_by(run_s) |>
  mutate(flag_flat_soil = n() >= 6 & !is.na(soil)) |>
  ungroup()
ts_df |> filter(flag_flat) |> select(time, temp)

# Decision: fix, remove or flag?
#   * spikes, drops and flatlines in temperature -> NA (sensor faults)
#   * soil flatline -> NA
#   * soil level shift on 20 May 2026 (sensor replaced) -> keep, but note it
ts_df <- ts_df |>
  mutate(
    flag_temp = flag_hampel | flag_stl | flag_flat,
    temp = if_else(flag_temp, NA_real_, temp),
    soil = if_else(flag_flat_soil, NA_real_, soil)
  ) |>
  select(-jump, -hr, -resid, -med, -madv, -run_t, -run_s)
count(ts_df, flag_temp)

# -----------------------------------------------------------------------------
# Module 5  Missing values
# -----------------------------------------------------------------------------

statsNA(ts_df$temp)
ggplot_na_distribution(ts_df$temp)
ggplot_na_gapsize(ts_df$temp)

# 5.1 Evaluate methods: hide 30 blocks of 6 real hours and score each method
m  <- mask_blocks(ts_df$temp, n = 30, len = 6)
xm <- ts(m$x_mask, frequency = 24)
x  <- ts_df$temp
eval_tbl <- tibble(
  method = c("linear", "kalman", "seasonal"),
  rmse = c(rmse(na_interpolation(xm)[m$idx], x[m$idx]),
           rmse(na_kalman(xm)[m$idx],        x[m$idx]),
           rmse(na_seadec(xm)[m$idx],        x[m$idx])),
  mae  = c(mae(na_interpolation(xm)[m$idx],  x[m$idx]),
           mae(na_kalman(xm)[m$idx],         x[m$idx]),
           mae(na_seadec(xm)[m$idx],         x[m$idx])))
eval_tbl
# ลองเปลี่ยน len เป็น 3 และ 12 แล้วดูว่าวิธีที่ดีที่สุดเปลี่ยนไหม

# 5.2 Impute with a gap limit and keep a flag
ts_df <- ts_df |>
  mutate(
    temp_was_na = is.na(temp),
    temp_fill = as.numeric(na_seadec(ts(temp, frequency = 24),
                                     algorithm = "interpolation", maxgap = 24)),
    # rh and vpd are overwritten with filled values (raw kept in the CSV)
    rh  = as.numeric(na_seadec(ts(rh, frequency = 24),
                               algorithm = "interpolation", maxgap = 24)),
    vpd = as.numeric(na_seadec(ts(vpd, frequency = 24),
                               algorithm = "interpolation", maxgap = 24)),
    soil = as.numeric(na_interpolation(soil, maxgap = 24)),
    solar = pmax(as.numeric(na_seadec(ts(solar, frequency = 24),
                                      algorithm = "interpolation", maxgap = 24)), 0),
    # rain is not interpolated: a missing hour most likely had no rain
    rain = as.numeric(na_replace(rain, fill = 0, maxgap = 24))
  )
mean(is.na(ts_df$temp_fill))   # gaps longer than 24 h remain NA

# -----------------------------------------------------------------------------
# Module 7  Feature engineering (past information only)
# -----------------------------------------------------------------------------

ml <- ts_df |>
  mutate(across(
    c(temp_fill, rh, vpd),
    list(l1  = \(x) lag(x, 1),
         l3  = \(x) lag(x, 3),
         l24 = \(x) lag(x, 24)),
    .names = "{.col}_{.fn}"
  )) |>
  mutate(
    temp_ma24 = lag(slide_dbl(temp_fill, mean,
                  .before = 23, .complete = TRUE)),
    temp_sd24 = lag(slide_dbl(temp_fill, sd,
                  .before = 23, .complete = TRUE)),
    vpd_max24 = lag(slide_dbl(vpd, max,
                  .before = 23, .complete = TRUE)),
    hour   = hour(time),
    wday   = wday(time, week_start = 1),
    month  = month(time),
    hr_sin = sin(2 * pi * hour / 24),
    hr_cos = cos(2 * pi * hour / 24),
    doy    = yday(time),
    yr_sin = sin(2 * pi * doy / 365.25),
    yr_cos = cos(2 * pi * doy / 365.25),
    # physically meaningful features
    vpd_calc = es(temp_fill) * (1 - rh / 100),
    vpd_diff = vpd - vpd_calc,
    g        = log(rh / 100) + 17.27 * temp_fill / (temp_fill + 237.3),
    dew_dep  = temp_fill - 237.3 * g / (17.27 - g)
  ) |>
  select(-g, -temp, -temp_was_na, -starts_with("flag"))

# vpd_diff far from 0 points to a temperature or humidity sensor problem
summary(ml$vpd_diff)

# -----------------------------------------------------------------------------
# Module 8  Split without leaking
# -----------------------------------------------------------------------------

ml <- ml |> arrange(time) |> drop_na()

n     <- nrow(ml)
cut   <- floor(0.8 * n)
train <- ml[1:cut, ]
test  <- ml[(cut + 1):n, ]
range(train$time)
range(test$time)   # must start after train ends

folds <- rolling_origin(
  train,
  initial    = 24 * 60,  # 60 days
  assess     = 24 * 7,   # next 7 days
  skip       = 24 * 7,
  cumulative = TRUE)
nrow(folds)

# Fit every statistic on train only (manual version; Lab 3 uses recipes)
cols <- c("temp_fill", "rh", "vpd")
mu <- sapply(train[cols], mean, na.rm = TRUE)
sg <- sapply(train[cols], sd,   na.rm = TRUE)
train_s <- train; test_s <- test
train_s[cols] <- scale(train[cols], center = mu, scale = sg)
test_s[cols]  <- scale(test[cols],  center = mu, scale = sg)

saveRDS(ml,    "outputs/lab2_ml.rds")
saveRDS(train, "outputs/lab2_train.rds")
saveRDS(test,  "outputs/lab2_test.rds")
saveRDS(ts_df, "outputs/lab2_clean_hourly.rds")

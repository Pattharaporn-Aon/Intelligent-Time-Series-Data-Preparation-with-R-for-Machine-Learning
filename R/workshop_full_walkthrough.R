# =============================================================================
#  Intelligent Time-Series Data Preparation with R for Machine Learning
#  Full walkthrough: every module, start to finish, with plots
#  โค้ดฉบับเต็ม: ทำทุกโมดูลตามลำดับ ตั้งแต่อ่านข้อมูลจนถึงเปรียบเทียบแบบจำลอง
#
#  Data : data/orchard_hourly.csv (simulated hourly orchard sensor data)
#  Run  : open time-series-workshop.Rproj, then run this file section by section
#         (Ctrl/Cmd + Enter line by line, or Ctrl/Cmd + Alt + T for a section)
#  Plots: shown in the Plots pane and saved in outputs/figures/
# =============================================================================


# ---- 0. Setup ---------------------------------------------------------------

library(tidyverse)   # readr, dplyr, tidyr, ggplot2
library(lubridate)   # date-times
library(tsibble)     # regular time index, gaps
library(imputeTS)    # imputation
library(slider)      # rolling windows
library(forecast)    # STL outliers, Box-Cox, ARIMA, ETS
library(rsample)     # rolling-origin resampling
library(recipes)     # transformations learned on train
library(ranger)      # random forest

source("R/functions.R")          # audit_ts(), es(), rmse(), mae(), mask_blocks()
dir.create("outputs/figures", recursive = TRUE, showWarnings = FALSE)

# one look for every plot
theme_set(theme_minimal(base_size = 12) +
            theme(plot.title = element_text(face = "bold", colour = "#202A5C"),
                  panel.grid.minor = element_blank()))
NAVY <- "#202A5C"; TEAL <- "#1FA59A"; CORAL <- "#E8604C"; GOLD <- "#E8A317"

save_plot <- function(p, name, w = 10, h = 5) {
  print(p)
  ggsave(file.path("outputs/figures", paste0(name, ".png")), p,
         width = w, height = h, dpi = 150, bg = "white")
}


# =============================================================================
# MODULE 1  Why preparation matters: look at the raw file first
# ดูข้อมูลดิบก่อนทำอะไรทั้งสิ้น
# =============================================================================

# A naive first read: let readr guess everything
naive <- read_csv("data/orchard_hourly.csv", show_col_types = FALSE)
spec(naive)          # what readr guessed
head(naive, 3)
summary(naive)       # some columns became text because of codes such as "#N/A"
sapply(naive, class)

# Plot the naive read (text forced to numbers): the -999 codes wreck the y-axis
p <- naive |>
  mutate(across(c(temp, rh, vpd, soil), \(x) suppressWarnings(as.numeric(x))),
         row = row_number()) |>
  pivot_longer(c(temp, rh, vpd, soil), names_to = "var") |>
  ggplot(aes(row, value)) +
  geom_line(linewidth = 0.25, colour = NAVY) +
  facet_wrap(~ var, ncol = 1, scales = "free_y") +
  labs(title = "Module 1: the raw file read naively (row order, not time)",
       x = "row number", y = NULL)
save_plot(p, "m1_naive_read", h = 7)


# =============================================================================
# MODULE 2  Import & parse time
# =============================================================================

# 2.1 Explicit column types + logger missing-value codes
raw <- read_csv(
  "data/orchard_hourly.csv",
  col_types = cols(
    time = col_character(),
    temp = col_double(),
    rh   = col_double(),
    vpd  = col_double(),
    soil = col_double()
  ),
  na = c("", "NA", "-999", "#N/A")
)
problems(raw)
nrow(raw)

# 2.2 Which time formats are in the file?
raw |>
  mutate(format = case_when(
    str_detect(time, "^\\d{4}-\\d{2}-\\d{2} \\d{2}:\\d{2}:\\d{2}$") ~ "YYYY-mm-dd HH:MM:SS",
    str_detect(time, "^\\d{2}/\\d{2}/\\d{4} \\d{2}:\\d{2}$")         ~ "dd/mm/YYYY HH:MM",
    TRUE ~ "other")) |>
  count(format)

# 2.3 Parse with both orders, in Thai time
df <- raw |>
  mutate(time = parse_date_time(time, orders = c("Ymd HMS", "dmY HM"),
                                tz = "Asia/Bangkok"))
sum(is.na(df$time))   # must be 0

# 2.4 Clock drift: minutes should all be 0
table(minute(df$time))
df <- df |> mutate(time = round_date(time, "hour"))

# 2.5 Are rows in time order?
is.unsorted(df$time)  # TRUE means some rows arrived late

# 2.6 Duplicate timestamps
df |> count(time) |> filter(n > 1)
conflicts <- df |>
  group_by(time) |> filter(n() > 1) |>
  summarise(across(temp:soil, n_distinct)) |>
  filter(if_any(temp:soil, \(x) x > 1))
conflicts                 # same time, different values
df |> semi_join(conflicts, by = "time") |> arrange(time)

df <- df |>
  arrange(time) |>
  distinct(time, .keep_all = TRUE)    # decision: keep the first reading

# 2.7 Time-zone sanity check: the hottest hour should be early afternoon
diurnal <- df |>
  group_by(hour = hour(time)) |>
  summarise(temp = mean(temp, na.rm = TRUE), rh = mean(rh, na.rm = TRUE))
p <- diurnal |>
  pivot_longer(c(temp, rh)) |>
  ggplot(aes(hour, value, colour = name)) +
  geom_line(linewidth = 1) + geom_point() +
  facet_wrap(~ name, scales = "free_y") +
  scale_colour_manual(values = c(rh = TEAL, temp = CORAL), guide = "none") +
  scale_x_continuous(breaks = seq(0, 23, 3)) +
  labs(title = "Module 2: average daily cycle (temperature peaks near 14:00)",
       x = "hour of day", y = NULL)
save_plot(p, "m2_daily_cycle", h = 4)


# =============================================================================
# MODULE 3  Audit data quality
# =============================================================================

vars <- c("temp", "rh", "vpd", "soil")

# 3.1 Sampling interval
interval_tbl <- df |>
  mutate(dt = as.numeric(difftime(time, lag(time), units = "mins"))) |>
  count(dt, sort = TRUE)
interval_tbl

p <- df |>
  mutate(dt_h = as.numeric(difftime(time, lag(time), units = "hours"))) |>
  filter(dt_h > 1) |>
  ggplot(aes(time, dt_h)) +
  geom_segment(aes(xend = time, y = 1, yend = dt_h), colour = GOLD) +
  geom_point(colour = CORAL) +
  labs(title = "Module 3: where the hourly rhythm breaks",
       subtitle = "each point is a jump larger than one hour",
       x = NULL, y = "hours since previous row")
save_plot(p, "m3_interval_breaks", h = 4)

# 3.2 Missing values per variable, per day
df |> summarise(across(all_of(vars), ~ mean(is.na(.x)) * 100))

na_daily <- df |>
  mutate(day = as_date(time)) |>
  group_by(day) |>
  summarise(across(all_of(vars), ~ mean(is.na(.x)) * 100)) |>
  pivot_longer(-day, names_to = "var", values_to = "pct_na")

p <- ggplot(na_daily, aes(day, var, fill = pct_na)) +
  geom_tile() +
  scale_fill_gradient(low = "grey95", high = CORAL, name = "% NA") +
  labs(title = "Module 3: missing values by day and variable",
       subtitle = "rows that are completely absent are not visible yet (see Module 4)",
       x = NULL, y = NULL)
save_plot(p, "m3_missing_heatmap", h = 3.5)

# 3.3 Physical limits
limits <- tribble(
  ~var,  ~lo, ~hi,
  "temp",  5,  45,
  "rh",    0, 100,
  "vpd",   0,   7,
  "soil",  0, 100)

out_of_range <- df |>
  pivot_longer(all_of(vars), names_to = "var") |>
  left_join(limits, by = "var") |>
  filter(value < lo | value > hi)
out_of_range

# 3.4 Visual audit of every variable
p <- df |>
  pivot_longer(all_of(vars), names_to = "var") |>
  ggplot(aes(time, value)) +
  geom_line(linewidth = 0.25, colour = NAVY) +
  geom_point(data = out_of_range, colour = CORAL, size = 2) +
  facet_wrap(~ var, ncol = 1, scales = "free_y") +
  labs(title = "Module 3: visual audit (red = outside physical limits)",
       x = NULL, y = NULL)
save_plot(p, "m3_visual_audit", h = 8)

# Zoom: one week around a suspicious event
p <- df |>
  filter(time >= ymd("2026-04-19", tz = "Asia/Bangkok"),
         time <  ymd("2026-04-26", tz = "Asia/Bangkok")) |>
  ggplot(aes(time, temp)) +
  geom_line(colour = NAVY) + geom_point(size = 0.8, colour = NAVY) +
  labs(title = "Module 3: zoom on 19–25 April (look for a flat stretch)",
       x = NULL, y = "temp (°C)")
save_plot(p, "m3_zoom_flatline", h = 4)

# 3.5 Audit summary in one call
audit_ts(df, vars)


# =============================================================================
# MODULE 4  Regularise the time index
# =============================================================================

ts_df <- df |> as_tsibble(index = time)
interval(ts_df)
has_gaps(ts_df)
gaps <- count_gaps(ts_df) |> arrange(desc(.n))
gaps

p <- gaps |>
  mutate(size = cut(.n, c(0, 3, 24, Inf), labels = c("1–3 h", "4–24 h", "> 24 h"))) |>
  ggplot(aes(xmin = .from, xmax = .to + hours(1), ymin = 0, ymax = 1, fill = size)) +
  geom_rect() +
  scale_fill_manual(values = c("1–3 h" = TEAL, "4–24 h" = GOLD, "> 24 h" = CORAL)) +
  scale_y_continuous(breaks = NULL) +
  labs(title = "Module 4: missing rows (gaps) along the timeline",
       x = NULL, y = NULL, fill = "gap length")
save_plot(p, "m4_gaps_timeline", h = 2.5)

ts_df <- ts_df |> fill_gaps()
has_gaps(ts_df)
nrow(ts_df)                                 # = 181 days × 24 h = 4344
mean(is.na(ts_df$temp)) * 100               # missing now includes absent rows

# Five-minute to hourly aggregation (separate sample file)
ts_5min <- read_csv("data/orchard_5min_sample.csv",
                    col_types = cols(time = col_character())) |>
  mutate(time = ymd_hms(time, tz = "Asia/Bangkok")) |>
  as_tsibble(index = time)

hourly_5 <- ts_5min |>
  index_by(hour = floor_date(time, "hour")) |>
  summarise(temp  = mean(temp, na.rm = TRUE),
            rh    = mean(rh,   na.rm = TRUE),
            rain  = sum(rain,  na.rm = TRUE),
            n_obs = sum(!is.na(temp))) |>
  mutate(temp = if_else(n_obs < 9, NA_real_, temp))
hourly_5 |> filter(n_obs < 12)

p <- ggplot() +
  geom_line(data = as_tibble(ts_5min), aes(time, temp), colour = "grey70", linewidth = 0.3) +
  geom_line(data = as_tibble(hourly_5), aes(hour, temp), colour = NAVY, linewidth = 0.8) +
  labs(title = "Module 4: 5-minute readings (grey) aggregated to hourly means (navy)",
       x = NULL, y = "temp (°C)")
save_plot(p, "m4_aggregation", h = 4)


# =============================================================================
# MODULE 6  Outliers & anomalies
# (done before Module 5: bad values become NA first, then everything is imputed)
# ตรวจค่าผิดปกติก่อน แล้วค่อยเติมค่า
# =============================================================================

clean <- as_tibble(ts_df)

# Layer 1: physical limits + rate of change
clean <- clean |>
  mutate(rh = if_else(rh < 0 | rh > 100, NA_real_, rh),
         flag_rate = replace_na(abs(temp - lag(temp)) > 5, FALSE))

# Layer 2: Hampel filter on the de-seasonalised temperature
k <- 5
clean <- clean |>
  mutate(hr = hour(time)) |>
  group_by(hr) |>
  mutate(resid = temp - median(temp, na.rm = TRUE)) |>
  ungroup() |>
  mutate(
    med  = slide_dbl(resid, \(v) median(v, na.rm = TRUE), .before = 12, .after = 12),
    madv = slide_dbl(resid, \(v) mad(v, na.rm = TRUE),    .before = 12, .after = 12),
    flag_hampel = replace_na(abs(resid - med) > k * madv, FALSE))

# Layer 3: STL residual outliers
stl_out <- tsoutliers(ts(clean$temp, frequency = 24))
clean <- clean |> mutate(flag_stl = row_number() %in% stl_out$index)

# Layer 4: flatlines (same value ≥ 6 consecutive hours)
clean <- clean |>
  mutate(run_t = consecutive_id(temp), run_s = consecutive_id(soil)) |>
  group_by(run_t) |> mutate(flag_flat = n() >= 6 & !is.na(temp)) |>
  group_by(run_s) |> mutate(flag_flat_soil = n() >= 6 & !is.na(soil)) |>
  ungroup()

# What did each layer find?
clean |> summarise(rate = sum(flag_rate), hampel = sum(flag_hampel),
                   stl = sum(flag_stl), flat_temp = sum(flag_flat),
                   flat_soil = sum(flag_flat_soil))

flags_long <- clean |>
  select(time, temp, flag_rate, flag_hampel, flag_stl, flag_flat) |>
  pivot_longer(starts_with("flag"), names_to = "layer", values_to = "flag") |>
  filter(flag) |>
  mutate(layer = recode(layer, flag_rate = "rate of change", flag_hampel = "Hampel",
                        flag_stl = "STL", flag_flat = "flatline"))

p <- ggplot(clean, aes(time, temp)) +
  geom_line(linewidth = 0.25, colour = "grey55") +
  geom_point(data = flags_long, aes(colour = layer), size = 2.2, alpha = 0.8) +
  scale_colour_manual(values = c("rate of change" = GOLD, Hampel = CORAL,
                                 STL = "#7B4FA0", flatline = TEAL)) +
  labs(title = "Module 6: temperature values flagged by each layer",
       x = NULL, y = "temp (°C)", colour = NULL) +
  theme(legend.position = "top")
save_plot(p, "m6_temp_flags", h = 4.5)

# Hampel band for one month
p <- clean |>
  filter(month(time) == 2) |>
  mutate(base = temp - resid, lo = base + med - k * madv, hi = base + med + k * madv) |>
  ggplot(aes(time)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), fill = TEAL, alpha = 0.2) +
  geom_line(aes(y = temp), colour = NAVY, linewidth = 0.3) +
  geom_point(data = \(d) filter(d, flag_hampel), aes(y = temp), colour = CORAL, size = 2.5) +
  labs(title = "Module 6: Hampel band (median ± 5·MAD) in February",
       x = NULL, y = "temp (°C)")
save_plot(p, "m6_hampel_february", h = 4)

# Soil: flatline and level shift
p <- clean |>
  ggplot(aes(time, soil)) +
  geom_line(colour = NAVY, linewidth = 0.3) +
  geom_point(data = \(d) filter(d, flag_flat_soil), colour = TEAL, size = 0.8) +
  geom_vline(xintercept = ymd_hm("2026-05-20 09:00", tz = "Asia/Bangkok"),
             linetype = 2, colour = CORAL) +
  annotate("text", x = ymd_hm("2026-05-21 00:00", tz = "Asia/Bangkok"), y = 15,
           label = "sensor replaced\n(level shift)", hjust = 0, colour = CORAL, size = 3.5) +
  labs(title = "Module 6: soil moisture, flatline (teal) and level shift (dashed)",
       x = NULL, y = "soil (%)")
save_plot(p, "m6_soil", h = 4)

# Decision: temperature flags and soil flatline -> NA; level shift kept + indicator
clean <- clean |>
  mutate(flag_temp  = flag_hampel | flag_stl | flag_flat,
         temp       = if_else(flag_temp, NA_real_, temp),
         soil       = if_else(flag_flat_soil, NA_real_, soil),
         soil_new_sensor = as.integer(time >= ymd_hm("2026-05-20 09:00", tz = "Asia/Bangkok"))) |>
  select(-hr, -resid, -med, -madv, -run_t, -run_s)


# =============================================================================
# MODULE 5  Missing values
# =============================================================================

statsNA(clean$temp)

# 5.1 Gap-length profile
na_runs <- rle(is.na(clean$temp))
gap_len <- na_runs$lengths[na_runs$values]
table(cut(gap_len, c(0, 3, 24, Inf), labels = c("1–3 h", "4–24 h", "> 24 h")))

p <- tibble(len = gap_len) |>
  mutate(size = cut(len, c(0, 3, 24, Inf), labels = c("1–3 h", "4–24 h", "> 24 h"))) |>
  group_by(size, .drop = FALSE) |> summarise(hours = sum(len)) |>
  ggplot(aes(size, hours, fill = size)) +
  geom_col(show.legend = FALSE) +
  geom_text(aes(label = paste(hours, "h")), vjust = -0.4) +
  scale_fill_manual(values = c(TEAL, GOLD, CORAL)) +
  labs(title = "Module 5: missing temperature hours by gap length", x = NULL, y = "hours")
save_plot(p, "m5_gap_lengths", w = 6, h = 4)

# 5.2 Evaluate three methods on hidden blocks of 3, 6 and 12 hours
eval_tbl <- map_dfr(c(3, 6, 12), \(L) {
  m  <- mask_blocks(clean$temp, n = 30, len = L)
  xm <- ts(m$x_mask, frequency = 24)
  truth <- clean$temp[m$idx]
  tibble(block_h = L,
         method  = c("linear", "kalman", "seasonal"),
         rmse    = c(rmse(na_interpolation(xm)[m$idx], truth),
                     rmse(na_kalman(xm)[m$idx],        truth),
                     rmse(na_seadec(xm)[m$idx],        truth)))
})
eval_tbl

p <- ggplot(eval_tbl, aes(factor(block_h), rmse, fill = method)) +
  geom_col(position = "dodge") +
  scale_fill_manual(values = c(linear = CORAL, kalman = GOLD, seasonal = TEAL)) +
  labs(title = "Module 5: imputation error by length of hidden block",
       x = "hidden block length (hours)", y = "RMSE (°C)", fill = NULL)
save_plot(p, "m5_imputation_eval", w = 7, h = 4)

# 5.3 Impute with a gap limit (gaps > 24 h stay NA) and keep a flag
clean <- clean |>
  mutate(
    temp_was_na = is.na(temp),
    temp_fill = as.numeric(na_seadec(ts(temp, frequency = 24),
                                     algorithm = "interpolation", maxgap = 24)),
    rh   = as.numeric(na_seadec(ts(rh,  frequency = 24), algorithm = "interpolation", maxgap = 24)),
    vpd  = as.numeric(na_seadec(ts(vpd, frequency = 24), algorithm = "interpolation", maxgap = 24)),
    soil = as.numeric(na_interpolation(soil, maxgap = 24)))
mean(is.na(clean$temp_fill)) * 100     # what remains is the 40-hour gap

p <- clean |>
  filter(time >= ymd("2026-03-07", tz = "Asia/Bangkok"),
         time <  ymd("2026-03-18", tz = "Asia/Bangkok")) |>
  ggplot(aes(time, temp_fill)) +
  geom_line(colour = NAVY, linewidth = 0.4) +
  geom_point(data = \(d) filter(d, temp_was_na), colour = TEAL, size = 1.2) +
  labs(title = "Module 5: imputed values (teal) — the 40-hour gap stays empty",
       x = NULL, y = "temp (°C)")
save_plot(p, "m5_imputed_march", h = 4)


# =============================================================================
# MODULE 7  Feature engineering (past information only)
# =============================================================================

# What lags matter? Autocorrelation of the cleaned temperature
acf_tbl <- acf(clean$temp_fill, lag.max = 72, na.action = na.pass, plot = FALSE)
p <- tibble(lag = drop(acf_tbl$lag), acf = drop(acf_tbl$acf)) |>
  filter(lag > 0) |>
  ggplot(aes(lag, acf)) +
  geom_col(fill = NAVY, width = 0.6) +
  geom_vline(xintercept = c(24, 48, 72), linetype = 3, colour = CORAL) +
  labs(title = "Module 7: autocorrelation of temperature (peaks every 24 h)",
       x = "lag (hours)", y = "ACF")
save_plot(p, "m7_acf", h = 4)

ml <- clean |>
  mutate(across(c(temp_fill, rh, vpd),
                list(l1  = \(x) lag(x, 1),
                     l3  = \(x) lag(x, 3),
                     l24 = \(x) lag(x, 24)),
                .names = "{.col}_{.fn}")) |>
  mutate(
    temp_ma24 = lag(slide_dbl(temp_fill, mean, .before = 23, .complete = TRUE)),
    temp_sd24 = lag(slide_dbl(temp_fill, sd,   .before = 23, .complete = TRUE)),
    vpd_max24 = lag(slide_dbl(vpd,       max,  .before = 23, .complete = TRUE)),
    hour   = hour(time),
    wday   = wday(time, week_start = 1),
    month  = month(time),
    hr_sin = sin(2 * pi * hour / 24),
    hr_cos = cos(2 * pi * hour / 24),
    doy    = yday(time),
    yr_sin = sin(2 * pi * doy / 365.25),
    yr_cos = cos(2 * pi * doy / 365.25),
    vpd_calc = es(temp_fill) * (1 - rh / 100),
    vpd_diff = vpd - vpd_calc,
    g        = log(rh / 100) + 17.27 * temp_fill / (temp_fill + 237.3),
    dew_dep  = temp_fill - 237.3 * g / (17.27 - g)) |>
  select(-g, -temp, -temp_was_na, -starts_with("flag"))

# Sensor cross-check: measured VPD vs VPD calculated from temp and rh
p <- ggplot(ml, aes(vpd_calc, vpd)) +
  geom_point(alpha = 0.15, colour = NAVY, size = 0.8) +
  geom_abline(colour = CORAL, linetype = 2) +
  labs(title = "Module 7: measured vs calculated VPD",
       x = "VPD from temp and rh (kPa)", y = "VPD measured (kPa)")
save_plot(p, "m7_vpd_check", w = 6, h = 5)

# Hour encoded as a circle: 23:00 sits next to 00:00
p <- distinct(ml, hour, hr_sin, hr_cos) |>
  ggplot(aes(hr_cos, hr_sin, label = hour)) +
  geom_point(colour = TEAL, size = 6) + geom_text(colour = "white", size = 3) +
  coord_equal() +
  labs(title = "Module 7: Fourier encoding of hour", x = "hr_cos", y = "hr_sin")
save_plot(p, "m7_fourier_hour", w = 5, h = 5)

# Correlation of features with the target
feat_cor <- ml |>
  select(temp_fill, ends_with(c("_l1", "_l3", "_l24")), temp_ma24, temp_sd24,
         vpd_max24, hr_sin, hr_cos, dew_dep) |>
  cor(use = "complete.obs")
round(sort(feat_cor[, "temp_fill"], decreasing = TRUE), 2)


# =============================================================================
# MODULE 8  Split without leaking
# =============================================================================

ml <- ml |> arrange(time) |> drop_na()

n     <- nrow(ml)
cut   <- floor(0.8 * n)
train <- ml[1:cut, ]
test  <- ml[(cut + 1):n, ]
range(train$time); range(test$time)

p <- bind_rows(mutate(train, set = "train"), mutate(test, set = "test")) |>
  ggplot(aes(time, temp_fill, colour = set)) +
  geom_line(linewidth = 0.25) +
  scale_colour_manual(values = c(train = NAVY, test = TEAL)) +
  labs(title = "Module 8: chronological split (first 80% train, last 20% test)",
       x = NULL, y = "temp (°C)", colour = NULL) +
  theme(legend.position = "top")
save_plot(p, "m8_split", h = 4)

folds <- rolling_origin(train, initial = 24 * 60, assess = 24 * 7,
                        skip = 24 * 7, cumulative = TRUE)
nrow(folds)

p <- map_dfr(seq_len(nrow(folds)), \(i) {
  s <- folds$splits[[i]]
  tibble(fold = i,
         part = c("analysis", "assessment"),
         start = c(min(analysis(s)$time), min(assessment(s)$time)),
         end   = c(max(analysis(s)$time), max(assessment(s)$time)))
}) |>
  ggplot(aes(y = fold, yend = fold, x = start, xend = end, colour = part)) +
  geom_segment(linewidth = 4) +
  scale_colour_manual(values = c(analysis = NAVY, assessment = TEAL)) +
  scale_y_reverse(breaks = seq_len(nrow(folds))) +
  labs(title = "Module 8: rolling-origin folds inside the training period",
       x = NULL, y = "fold", colour = NULL) +
  theme(legend.position = "top")
save_plot(p, "m8_rolling_origin", h = 4)


# =============================================================================
# MODULE 9  Transform & scale
# =============================================================================

# 9.1 Compare raw scales: different units dominate distance-based models
train |>
  summarise(across(c(temp_fill, rh, vpd, soil), list(mean = mean, sd = sd))) |>
  pivot_longer(everything())

# 9.2 Three scalers fitted on train, applied to test
fit_scalers <- function(x) list(mean = mean(x), sd = sd(x), min = min(x), max = max(x),
                                med = median(x), iqr = IQR(x))
sc <- fit_scalers(train$vpd)
scaled_vpd <- tibble(
  raw          = test$vpd,
  standardised = (test$vpd - sc$mean) / sc$sd,
  min_max      = (test$vpd - sc$min) / (sc$max - sc$min),
  robust       = (test$vpd - sc$med) / sc$iqr)
summary(scaled_vpd)   # min-max of test can leave [0, 1]: that is expected

p <- scaled_vpd |>
  pivot_longer(everything()) |>
  mutate(name = factor(name, c("raw", "standardised", "min_max", "robust"))) |>
  ggplot(aes(value)) +
  geom_histogram(bins = 40, fill = NAVY) +
  facet_wrap(~ name, scales = "free_x", nrow = 1) +
  labs(title = "Module 9: VPD in the test set under three scalers (fitted on train)",
       x = NULL, y = "count")
save_plot(p, "m9_scalers", h = 3.5)

# 9.3 Skewed variable: rainfall from the 5-minute sample
rain_df <- as_tibble(hourly_5) |> select(rain)
mean(rain_df$rain == 0)          # most hours are dry
p <- rain_df |>
  filter(rain > 0) |>            # wet hours only, to see the shape of the tail
  mutate(`log(1 + rain)` = log1p(rain)) |>
  pivot_longer(everything()) |>
  mutate(name = factor(name, c("rain", "log(1 + rain)"))) |>
  ggplot(aes(value)) +
  geom_histogram(bins = 15, fill = CORAL) +
  facet_wrap(~ name, scales = "free") +
  labs(title = "Module 9: hourly rainfall (wet hours) before and after log(1 + x)",
       x = NULL, y = "count")
save_plot(p, "m9_rain_log1p", h = 3.5)

# 9.4 recipes: everything learned on train
rec <- recipe(temp_fill ~ ., data = train) |>
  update_role(time, new_role = "id") |>
  step_YeoJohnson(vpd_diff) |>
  step_normalize(all_numeric_predictors()) |>
  prep(training = train)
train_p <- bake(rec, new_data = train)
test_p  <- bake(rec, new_data = test)
tidy(rec, number = 2) |> head()

# 9.5 Box-Cox and differencing for classical models (last 8 weeks of train)
split_time <- max(train$time)
hist8 <- clean |> filter(time <= split_time, time > split_time - days(56))
stopifnot(!anyNA(hist8$temp_fill))
y_tr <- ts(hist8$temp_fill, frequency = 24)

future24 <- clean |> filter(time > split_time) |> slice_head(n = 24)
y_te <- ts(future24$temp_fill, frequency = 24, start = tsp(y_tr)[2] + 1 / 24)

lambda <- BoxCox.lambda(y_tr, method = "guerrero")
lambda
nsdiffs(BoxCox(y_tr, lambda))
ndiffs(BoxCox(y_tr, lambda))

p <- tibble(t = seq_along(y_tr), raw = as.numeric(y_tr),
            `seasonal diff (lag 24)` = c(rep(NA, 24), diff(as.numeric(y_tr), lag = 24))) |>
  pivot_longer(-t) |>
  ggplot(aes(t, value)) +
  geom_line(colour = NAVY, linewidth = 0.3) +
  facet_wrap(~ name, ncol = 1, scales = "free_y") +
  labs(title = "Module 9: seasonal differencing removes the daily cycle",
       x = "hour", y = NULL)
save_plot(p, "m9_seasonal_diff", h = 5)


# =============================================================================
# MODULE 10  Choosing a model
# =============================================================================

# 10.1 Classical: baseline, ETS, ARIMA (24 h ahead)
fc_snaive <- snaive(y_tr, h = 24)
fc_ets    <- forecast(ets(y_tr), h = 24)
fit_arima <- auto.arima(y_tr, lambda = lambda, biasadj = TRUE)
fit_arima
fc_arima  <- forecast(fit_arima, h = 24)

# 10.2 Fourier terms + ARIMA with relative humidity as input
# (future rh taken from the data for teaching; in practice use a weather forecast)
y_ms <- msts(hist8$temp_fill, seasonal.periods = c(24, 24 * 7))
X_tr <- cbind(fourier(y_ms, K = c(4, 2)), rh = hist8$rh)
fit_dhr <- auto.arima(y_ms, xreg = X_tr, seasonal = FALSE)
X_te <- cbind(fourier(y_ms, K = c(4, 2), h = 24), rh = future24$rh)
fc_dhr <- forecast(fit_dhr, xreg = X_te)

# 10.3 Random forest on lag features (1 h ahead)
feats <- c("temp_fill_l1", "temp_fill_l24", "temp_ma24",
           "rh_l1", "vpd_l1", "hr_sin", "hr_cos")
fit_rf <- ranger(x = train[feats], y = train$temp_fill, num.trees = 500,
                 importance = "permutation", seed = 2569)
pred_rf <- predict(fit_rf, data = test[feats])$predictions

p <- enframe(fit_rf$variable.importance, "feature", "importance") |>
  ggplot(aes(importance, reorder(feature, importance))) +
  geom_col(fill = TEAL) +
  labs(title = "Module 10: random forest permutation importance", x = "importance", y = NULL)
save_plot(p, "m10_rf_importance", w = 7, h = 4)

# 10.4 Evaluate fairly
scale_snaive <- mean(abs(diff(hist8$temp_fill, lag = 24)))
score <- function(pred, truth, model, horizon = "24 h ahead")
  tibble(model, horizon, MAE = mae(pred, truth), RMSE = rmse(pred, truth),
         MASE = mae(pred, truth) / scale_snaive)
truth24 <- future24$temp_fill
comparison <- bind_rows(
  score(as.numeric(fc_snaive$mean), truth24, "Seasonal naive"),
  score(as.numeric(fc_ets$mean),    truth24, "ETS"),
  score(as.numeric(fc_arima$mean),  truth24, "ARIMA (Box-Cox)"),
  score(as.numeric(fc_dhr$mean),    truth24, "Fourier + ARIMA + rh"),
  score(pred_rf, test$temp_fill, "Random forest", "1 h ahead"))
comparison
write_csv(comparison, "outputs/model_comparison.csv")

# 10.5 Forecasts against the truth
fc_tbl <- tibble(time = future24$time, Observed = truth24,
                 `Seasonal naive` = as.numeric(fc_snaive$mean),
                 ETS = as.numeric(fc_ets$mean),
                 ARIMA = as.numeric(fc_arima$mean),
                 `Fourier + ARIMA` = as.numeric(fc_dhr$mean))
p <- fc_tbl |>
  pivot_longer(-time, names_to = "model") |>
  ggplot(aes(time, value, colour = model, linewidth = model == "Observed")) +
  geom_line() +
  geom_ribbon(data = tibble(time = future24$time,
                            lo = as.numeric(fc_arima$lower[, "95%"]),
                            hi = as.numeric(fc_arima$upper[, "95%"])),
              aes(x = time, ymin = lo, ymax = hi), inherit.aes = FALSE,
              fill = TEAL, alpha = 0.12) +
  scale_linewidth_manual(values = c(`TRUE` = 1.4, `FALSE` = 0.7), guide = "none") +
  scale_colour_manual(values = c(Observed = "black", `Seasonal naive` = GOLD, ETS = "#7B4FA0",
                                 ARIMA = TEAL, `Fourier + ARIMA` = CORAL)) +
  labs(title = "Module 10: 24-hour forecasts (band = ARIMA 95% interval)",
       x = NULL, y = "temp (°C)", colour = NULL) +
  theme(legend.position = "top")
save_plot(p, "m10_forecasts", h = 4.5)

# 10.6 Residual diagnostics
checkresiduals(fit_arima)

res_rf <- test$temp_fill - pred_rf
p <- tibble(hour = test$hour, err = abs(res_rf)) |>
  group_by(hour) |> summarise(mae = mean(err)) |>
  ggplot(aes(hour, mae)) +
  geom_col(fill = NAVY) +
  scale_x_continuous(breaks = seq(0, 23, 3)) +
  labs(title = "Module 10: random forest error by hour of day",
       x = "hour", y = "MAE (°C)")
save_plot(p, "m10_rf_error_by_hour", w = 7, h = 4)

cat("\nDone. Figures are in outputs/figures/, model comparison in outputs/model_comparison.csv\n")

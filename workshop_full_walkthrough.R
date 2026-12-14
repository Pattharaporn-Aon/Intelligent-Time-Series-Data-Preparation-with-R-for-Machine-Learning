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
# library(torch) is loaded in Module 10 (needs a one-time install_torch())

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
    soil = col_double(),
    rain = col_double(),
    solar = col_double()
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
  summarise(across(temp:solar, n_distinct)) |>
  filter(if_any(temp:solar, \(x) x > 1))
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

vars <- c("temp", "rh", "vpd", "soil", "rain", "solar")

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
  "soil",  0, 100,
  "rain",  0, 150,     # mm per hour
  "solar", 0, 1400)    # W/m2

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
save_plot(p, "m3_visual_audit", h = 10)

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
nrow(ts_df)                                 # = 912 days × 24 h = 21888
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
  annotate("text", x = ymd_hm("2026-05-15 00:00", tz = "Asia/Bangkok"), y = 18,
           label = "sensor replaced\n(level shift)", hjust = 1, colour = CORAL, size = 3.5) +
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
    soil = as.numeric(na_interpolation(soil, maxgap = 24)),
    solar = as.numeric(na_seadec(ts(solar, frequency = 24), algorithm = "interpolation", maxgap = 24)),
    solar = pmax(solar, 0),
    # rain is not interpolated: a missing hour most likely had no rain
    rain = as.numeric(na_replace(rain, fill = 0, maxgap = 24)))
mean(is.na(clean$temp_fill)) * 100     # what remains: gaps longer than 24 h

p <- clean |>
  filter(time >= ymd("2026-03-07", tz = "Asia/Bangkok"),
         time <  ymd("2026-03-18", tz = "Asia/Bangkok")) |>
  ggplot(aes(time, temp_fill)) +
  geom_line(colour = NAVY, linewidth = 0.4) +
  geom_point(data = \(d) filter(d, temp_was_na), colour = TEAL, size = 1.2) +
  labs(title = "Module 5: imputed values (teal); the 40-hour gap stays empty",
       x = NULL, y = "temp (°C)")
save_plot(p, "m5_imputed_march", h = 4)


# =============================================================================
# MODULE 7  Feature engineering (past information only)
# Target from here on: VPD for the next 24 hours
# เป้าหมายตั้งแต่โมดูลนี้: พยากรณ์ VPD 24 ชั่วโมงข้างหน้า
# =============================================================================

# What lags matter? Autocorrelation of VPD
acf_tbl <- acf(clean$vpd, lag.max = 72, na.action = na.pass, plot = FALSE)
p <- tibble(lag = drop(acf_tbl$lag), acf = drop(acf_tbl$acf)) |>
  filter(lag > 0) |>
  ggplot(aes(lag, acf)) +
  geom_col(fill = NAVY, width = 0.6) +
  geom_vline(xintercept = c(24, 48, 72), linetype = 3, colour = CORAL) +
  labs(title = "Module 7: autocorrelation of VPD (peaks every 24 h)",
       x = "lag (hours)", y = "ACF")
save_plot(p, "m7_acf", h = 4)

# Rain lowers VPD for several hours: a non-linear, event-driven effect
p <- clean |>
  mutate(rained_3h = slide_dbl(rain, sum, .before = 2, .complete = TRUE) > 0,
         hour = hour(time)) |>
  filter(month(time) %in% 5:10, !is.na(rained_3h)) |>
  group_by(hour, rained_3h) |>
  summarise(vpd = mean(vpd, na.rm = TRUE), .groups = "drop") |>
  ggplot(aes(hour, vpd, colour = rained_3h)) +
  geom_line(linewidth = 1) +
  scale_colour_manual(values = c(`FALSE` = CORAL, `TRUE` = TEAL),
                      labels = c("no rain in last 3 h", "rain in last 3 h")) +
  labs(title = "Module 7: rainy-season VPD with and without recent rain",
       x = "hour of day", y = "VPD (kPa)", colour = NULL) +
  theme(legend.position = "top")
save_plot(p, "m7_rain_effect", w = 7, h = 4)

# Tabular features for tree models: everything known at time t
ml <- clean |>
  mutate(across(c(vpd, temp_fill, rh, solar, rain, soil),
                list(l0 = \(x) x, l1 = \(x) lag(x, 1), l3 = \(x) lag(x, 3),
                     l24 = \(x) lag(x, 24)),
                .names = "{.col}_{.fn}")) |>
  mutate(
    vpd_ma24   = slide_dbl(vpd,  mean, .before = 23, .complete = TRUE),
    vpd_max24  = slide_dbl(vpd,  max,  .before = 23, .complete = TRUE),
    rain_sum6  = slide_dbl(rain, sum,  .before = 5,  .complete = TRUE),
    rain_sum24 = slide_dbl(rain, sum,  .before = 23, .complete = TRUE),
    solar_sum24 = slide_dbl(solar, sum, .before = 23, .complete = TRUE),
    hour   = hour(time),
    hr_sin = sin(2 * pi * hour / 24),
    hr_cos = cos(2 * pi * hour / 24),
    doy    = yday(time),
    yr_sin = sin(2 * pi * doy / 365.25),
    yr_cos = cos(2 * pi * doy / 365.25),
    vpd_calc = es(temp_fill) * (1 - rh / 100),
    vpd_diff = vpd - vpd_calc)
# "_l0" = value at time t (the forecast origin), so it is allowed: we forecast t+1 ... t+24

p <- ggplot(ml, aes(vpd_calc, vpd)) +
  geom_point(alpha = 0.08, colour = NAVY, size = 0.6) +
  geom_abline(colour = CORAL, linetype = 2) +
  labs(title = "Module 7: measured vs calculated VPD",
       x = "VPD from temp and rh (kPa)", y = "VPD measured (kPa)")
save_plot(p, "m7_vpd_check", w = 6, h = 5)

p <- distinct(ml, hour, hr_sin, hr_cos) |>
  ggplot(aes(hr_cos, hr_sin, label = hour)) +
  geom_point(colour = TEAL, size = 6) + geom_text(colour = "white", size = 3) +
  coord_equal() +
  labs(title = "Module 7: Fourier encoding of hour", x = "hr_cos", y = "hr_sin")
save_plot(p, "m7_fourier_hour", w = 5, h = 5)


# =============================================================================
# MODULE 8  Split without leaking: train / validation / test by date
# =============================================================================

t_valid <- ymd("2025-07-01", tz = "Asia/Bangkok")   # train:      Jan 2024 – Jun 2025
t_test  <- ymd("2026-01-01", tz = "Asia/Bangkok")   # validation: Jul 2025 – Dec 2025
                                                    # test:       Jan 2026 – Jun 2026
clean <- clean |>
  mutate(set = case_when(time < t_valid ~ "train",
                         time < t_test  ~ "valid",
                         TRUE           ~ "test"))
count(clean, set)

p <- ggplot(clean, aes(time, vpd, colour = set)) +
  geom_line(linewidth = 0.2) +
  scale_colour_manual(values = c(train = NAVY, valid = GOLD, test = TEAL)) +
  labs(title = "Module 8: chronological split: train, validation, test",
       x = NULL, y = "VPD (kPa)", colour = NULL) +
  theme(legend.position = "top")
save_plot(p, "m8_split", h = 4)

# Rolling-origin folds inside the training period (for tuning tree models)
train_rows <- ml |> filter(time < t_valid) |> drop_na()
folds <- rolling_origin(train_rows, initial = 24 * 180, assess = 24 * 30,
                        skip = 24 * 30, cumulative = TRUE)
nrow(folds)

p <- map_dfr(seq_len(nrow(folds)), \(i) {
  s <- folds$splits[[i]]
  tibble(fold = i, part = c("analysis", "assessment"),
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
# MODULE 9  Transform & scale for neural networks
# =============================================================================

F_COLS <- c("temp_fill", "rh", "vpd", "soil", "rain", "solar", "hr_sin", "hr_cos")
clean <- clean |> mutate(hr_sin = sin(2 * pi * hour(time) / 24),
                         hr_cos = cos(2 * pi * hour(time) / 24))

# 9.1 Rain is right-skewed with many zeros -> log1p before scaling
mean(clean$rain == 0, na.rm = TRUE)
p <- clean |>
  filter(rain > 0) |>
  transmute(rain, `log(1 + rain)` = log1p(rain)) |>
  pivot_longer(everything()) |>
  mutate(name = factor(name, c("rain", "log(1 + rain)"))) |>
  ggplot(aes(value)) +
  geom_histogram(bins = 30, fill = CORAL) +
  facet_wrap(~ name, scales = "free") +
  labs(title = "Module 9: hourly rainfall (wet hours) before and after log(1 + x)",
       x = NULL, y = "count")
save_plot(p, "m9_rain_log1p", h = 3.5)

nn_df <- clean |> mutate(rain = log1p(rain))

# 9.2 Standardise with TRAIN statistics only, then apply to all sets
mu <- nn_df |> filter(set == "train") |> summarise(across(all_of(F_COLS), \(x) mean(x, na.rm = TRUE)))
sg <- nn_df |> filter(set == "train") |> summarise(across(all_of(F_COLS), \(x) sd(x, na.rm = TRUE)))
X_all <- sweep(sweep(as.matrix(nn_df[F_COLS]), 2, unlist(mu)), 2, unlist(sg), "/")
y_all <- X_all[, "vpd"]                       # scaled target
inv_vpd <- \(z) z * sg$vpd + mu$vpd           # back to kPa

# Compare three scalers on VPD (fitted on train, applied to test)
v_tr <- nn_df$vpd[nn_df$set == "train"]; v_te <- nn_df$vpd[nn_df$set == "test"]
scaled_vpd <- tibble(
  raw          = v_te,
  standardised = (v_te - mean(v_tr, na.rm = TRUE)) / sd(v_tr, na.rm = TRUE),
  min_max      = (v_te - min(v_tr, na.rm = TRUE)) / diff(range(v_tr, na.rm = TRUE)),
  robust       = (v_te - median(v_tr, na.rm = TRUE)) / IQR(v_tr, na.rm = TRUE))
p <- scaled_vpd |>
  pivot_longer(everything()) |>
  mutate(name = factor(name, c("raw", "standardised", "min_max", "robust"))) |>
  ggplot(aes(value)) +
  geom_histogram(bins = 40, fill = NAVY) +
  facet_wrap(~ name, scales = "free_x", nrow = 1) +
  labs(title = "Module 9: test-set VPD under three scalers fitted on train",
       x = NULL, y = "count")
save_plot(p, "m9_scalers", h = 3.5)

# 9.3 From a table to windows: [samples, time steps, features]
LOOKBACK <- 72   # hours of history the network sees
HORIZON  <- 24   # hours ahead to forecast

make_windows <- function(X, y, set_vec, which_set, L = LOOKBACK, H = HORIZON) {
  ends <- which(set_vec == which_set)            # e = forecast origin (last input hour)
  ends <- ends[ends >= L & ends + H <= length(y)]
  ends <- ends[set_vec[ends + H] == which_set]   # targets stay inside the same set
  ok <- vapply(ends, \(e) !anyNA(X[(e - L + 1):e, ]) && !anyNA(y[(e + 1):(e + H)]), logical(1))
  ends <- ends[ok]
  xa <- array(NA_real_, dim = c(length(ends), L, ncol(X)))
  ya <- matrix(NA_real_, length(ends), H)
  for (k in seq_along(ends)) {
    e <- ends[k]
    xa[k, , ] <- X[(e - L + 1):e, ]
    ya[k, ]   <- y[(e + 1):(e + H)]
  }
  list(x = xa, y = ya, ends = ends)
}

w_tr <- make_windows(X_all, y_all, nn_df$set, "train")
w_va <- make_windows(X_all, y_all, nn_df$set, "valid")
w_te <- make_windows(X_all, y_all, nn_df$set, "test")
dim(w_tr$x); dim(w_va$x); dim(w_te$x)


# =============================================================================
# MODULE 10  Forecasting VPD 24 hours ahead: baseline, random forest, LSTM, TCN
# =============================================================================

truth_te <- inv_vpd(w_te$y)                     # observed VPD (kPa), [n, 24]

# 10.1 Baseline: seasonal naive (same hour yesterday)
snaive_te <- t(vapply(w_te$ends, \(e) nn_df$vpd[(e + 1):(e + HORIZON) - 24], numeric(HORIZON)))

# 10.2 Random forest, direct strategy: one model per horizon
rf_feats <- c(grep("_l(0|1|3|24)$", names(ml), value = TRUE),
              "vpd_ma24", "vpd_max24", "rain_sum6", "rain_sum24", "solar_sum24",
              "hr_sin", "hr_cos", "yr_sin", "yr_cos")
rf_h <- c(1, 6, 12, 24)
rf_pred <- map(rf_h, \(h) {
  tab <- ml |> mutate(target = lead(vpd, h),
                      t_sin = sin(2 * pi * hour(time + hours(h)) / 24),
                      t_cos = cos(2 * pi * hour(time + hours(h)) / 24))
  tr <- tab |> filter(time < t_valid) |> select(all_of(rf_feats), t_sin, t_cos, target) |> drop_na()
  fit <- ranger(target ~ ., data = tr, num.trees = 300, seed = 2569)
  predict(fit, data = tab[w_te$ends, c(rf_feats, "t_sin", "t_cos")])$predictions
})
names(rf_pred) <- paste0("h", rf_h)

# 10.3 Neural networks with torch
# First time only: install.packages("torch"); torch::install_torch()
library(torch)
torch_manual_seed(2569)

win_ds <- dataset(
  name = "win_ds",
  initialize = function(x, y) {
    self$x <- torch_tensor(x, dtype = torch_float())
    self$y <- torch_tensor(y, dtype = torch_float())
  },
  .getbatch = function(i) list(x = self$x[i, , ], y = self$y[i, ]),
  .length = function() self$x$size(1)
)
dl_tr <- dataloader(win_ds(w_tr$x, w_tr$y), batch_size = 256, shuffle = TRUE)
dl_va <- dataloader(win_ds(w_va$x, w_va$y), batch_size = 1024)
# shuffling WINDOWS is fine: each window keeps its own time order,
# and train / validation / test are still separated in time

# LSTM: reads the 72-hour window step by step, the last hidden state -> 24 outputs
lstm_net <- nn_module(
  "lstm_net",
  initialize = function(n_feat, hidden = 64, horizon = HORIZON) {
    self$lstm <- nn_lstm(input_size = n_feat, hidden_size = hidden, batch_first = TRUE)
    self$head <- nn_linear(hidden, horizon)
  },
  forward = function(x) {
    out  <- self$lstm(x)[[1]]               # [batch, time, hidden]
    last <- out[, out$size(2), ]            # hidden state at the last hour
    self$head(last)
  }
)

# TCN: stacked dilated causal convolutions (dilations 1, 2, 4, 8, 16)
tcn_block <- nn_module(
  "tcn_block",
  initialize = function(c_in, c_out, k, dilation, dropout = 0.1) {
    self$pad   <- (k - 1) * dilation        # left padding only = causal
    self$conv1 <- nn_conv1d(c_in,  c_out, k, dilation = dilation)
    self$conv2 <- nn_conv1d(c_out, c_out, k, dilation = dilation)
    self$skip  <- if (c_in != c_out) nn_conv1d(c_in, c_out, 1) else nn_identity()
    self$drop  <- nn_dropout(dropout)
  },
  forward = function(x) {
    y <- self$drop(nnf_relu(self$conv1(nnf_pad(x, c(self$pad, 0)))))
    y <- self$drop(nnf_relu(self$conv2(nnf_pad(y, c(self$pad, 0)))))
    nnf_relu(y + self$skip(x))              # residual connection
  }
)
tcn_net <- nn_module(
  "tcn_net",
  initialize = function(n_feat, channels = 32, k = 3,
                        dilations = c(1, 2, 4, 8, 16), horizon = HORIZON) {
    self$n_blocks <- length(dilations)
    self$blocks <- nn_module_list(lapply(seq_along(dilations), \(i)
      tcn_block(if (i == 1) n_feat else channels, channels, k, dilations[i])))
    self$head <- nn_linear(channels, horizon)
  },
  forward = function(x) {
    x <- x$permute(c(1, 3, 2))              # [batch, features, time] for conv1d
    for (i in seq_len(self$n_blocks)) x <- self$blocks[[i]](x)
    self$head(x[, , x$size(3)])             # output at the last time step
  }
)
# receptive field = 1 + 2 * (k - 1) * sum(dilations) = 125 hours >= LOOKBACK

# Training loop with early stopping on the validation set
train_net <- function(model, epochs = 30, lr = 1e-3, patience = 5) {
  opt <- optim_adam(model$parameters, lr = lr)
  best <- Inf; wait <- 0; best_state <- NULL; hist <- NULL
  for (ep in seq_len(epochs)) {
    model$train(); tr_loss <- c()
    coro::loop(for (b in dl_tr) {
      opt$zero_grad()
      loss <- nnf_mse_loss(model(b$x), b$y)
      loss$backward(); opt$step()
      tr_loss <- c(tr_loss, loss$item())
    })
    model$eval(); va_loss <- c()
    with_no_grad({
      coro::loop(for (b in dl_va) va_loss <- c(va_loss, nnf_mse_loss(model(b$x), b$y)$item()))
    })
    hist <- bind_rows(hist, tibble(epoch = ep, train = mean(tr_loss), valid = mean(va_loss)))
    cat(sprintf("epoch %2d  train %.4f  valid %.4f\n", ep, mean(tr_loss), mean(va_loss)))
    if (mean(va_loss) < best) {
      best <- mean(va_loss); wait <- 0
      best_state <- lapply(model$state_dict(), \(t) t$clone())
    } else {
      wait <- wait + 1
      if (wait >= patience) break
    }
  }
  model$load_state_dict(best_state)
  list(model = model, history = hist)
}

predict_net <- function(model, x) {
  model$eval()
  with_no_grad({ p <- model(torch_tensor(x, dtype = torch_float())) })
  inv_vpd(as_array(p))                      # back to kPa
}

fit_lstm <- train_net(lstm_net(n_feat = length(F_COLS)))
fit_tcn  <- train_net(tcn_net(n_feat = length(F_COLS)))
pred_lstm <- predict_net(fit_lstm$model, w_te$x)
pred_tcn  <- predict_net(fit_tcn$model,  w_te$x)

p <- bind_rows(mutate(fit_lstm$history, model = "LSTM"),
               mutate(fit_tcn$history,  model = "TCN")) |>
  pivot_longer(c(train, valid), names_to = "set", values_to = "mse") |>
  ggplot(aes(epoch, mse, colour = set)) +
  geom_line(linewidth = 1) + geom_point() +
  facet_wrap(~ model) +
  scale_colour_manual(values = c(train = NAVY, valid = CORAL)) +
  labs(title = "Module 10: training curves (early stopping on validation loss)",
       y = "MSE (scaled VPD)", colour = NULL)
save_plot(p, "m10_training_curves", h = 4)

# 10.4 Evaluate fairly: same test windows, same units (kPa), error by horizon
mae_h <- \(pred) colMeans(abs(pred - truth_te))
by_h <- bind_rows(
  tibble(model = "Seasonal naive", h = 1:HORIZON, MAE = mae_h(snaive_te)),
  tibble(model = "LSTM",           h = 1:HORIZON, MAE = mae_h(pred_lstm)),
  tibble(model = "TCN",            h = 1:HORIZON, MAE = mae_h(pred_tcn)),
  tibble(model = "Random forest",  h = rf_h,
         MAE = map2_dbl(rf_pred, rf_h, \(p, h) mean(abs(p - truth_te[, h])))))

summary_tbl <- by_h |>
  filter(h %in% rf_h) |>
  pivot_wider(names_from = h, values_from = MAE, names_prefix = "MAE_h") |>
  left_join(by_h |> filter(model != "Random forest") |>
              group_by(model) |> summarise(MAE_all_24h = mean(MAE)), by = "model")
summary_tbl
write_csv(summary_tbl, "outputs/model_comparison.csv")

p <- ggplot(by_h, aes(h, MAE, colour = model)) +
  geom_line(data = \(d) filter(d, model != "Random forest"), linewidth = 1) +
  geom_point(size = 2.5) +
  scale_colour_manual(values = c(`Seasonal naive` = GOLD, `Random forest` = "#7B4FA0",
                                 LSTM = TEAL, TCN = CORAL)) +
  labs(title = "Module 10: test error by forecast horizon",
       x = "hours ahead", y = "MAE (kPa)", colour = NULL) +
  theme(legend.position = "top")
save_plot(p, "m10_error_by_horizon", w = 8, h = 4.5)

# 10.5 One forecast made at midnight, against what happened
k <- which(hour(nn_df$time[w_te$ends]) == 23)[40]   # a forecast issued at 23:00
t0 <- nn_df$time[w_te$ends[k]]
fc_day <- tibble(time = t0 + hours(1:HORIZON),
                 Observed = truth_te[k, ], `Seasonal naive` = snaive_te[k, ],
                 LSTM = pred_lstm[k, ], TCN = pred_tcn[k, ]) |>
  pivot_longer(-time, names_to = "model")
p <- ggplot(fc_day, aes(time, value, colour = model, linewidth = model == "Observed")) +
  geom_line() +
  scale_linewidth_manual(values = c(`TRUE` = 1.4, `FALSE` = 0.8), guide = "none") +
  scale_colour_manual(values = c(Observed = "black", `Seasonal naive` = GOLD,
                                 LSTM = TEAL, TCN = CORAL)) +
  labs(title = paste("Module 10: 24-hour VPD forecast issued", format(t0, "%d %b %Y %H:%M")),
       x = NULL, y = "VPD (kPa)", colour = NULL) +
  theme(legend.position = "top")
save_plot(p, "m10_example_forecast", h = 4.5)

# 10.6 Where do the networks fail? Error by hour of day (all horizons)
err_hour <- map_dfr(c("LSTM", "TCN"), \(m) {
  pred <- if (m == "LSTM") pred_lstm else pred_tcn
  target_hour <- outer(hour(nn_df$time[w_te$ends]), 1:HORIZON, `+`) %% 24
  tibble(model = m, hour = as.vector(target_hour), err = as.vector(abs(pred - truth_te)))
}) |>
  group_by(model, hour) |> summarise(MAE = mean(err), .groups = "drop")
p <- ggplot(err_hour, aes(hour, MAE, fill = model)) +
  geom_col(position = "dodge") +
  scale_fill_manual(values = c(LSTM = TEAL, TCN = CORAL)) +
  scale_x_continuous(breaks = seq(0, 23, 3)) +
  labs(title = "Module 10: test error by hour of day (VPD peaks in the afternoon)",
       x = "hour of target", y = "MAE (kPa)", fill = NULL)
save_plot(p, "m10_error_by_hour", w = 8, h = 4)

# Classical reference (optional): ARIMA/ETS remain useful baselines for short series;
# see slides Module 10. They are not the focus here.

cat("\nDone. Figures are in outputs/figures/, model comparison in outputs/model_comparison.csv\n")

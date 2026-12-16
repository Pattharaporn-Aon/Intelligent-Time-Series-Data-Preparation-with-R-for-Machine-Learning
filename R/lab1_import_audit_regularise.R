# =============================================================================
# Lab 1: Import, Audit, Regularise          (slides: Modules 2–4)
# ปฏิบัติการที่ 1: นำเข้าข้อมูล ตรวจสอบคุณภาพ และจัดช่วงเวลา
#
# Input : data/orchard_hourly.csv, data/orchard_5min_sample.csv
# Output: outputs/lab1_hourly.rds  (regular hourly tsibble, gaps shown as NA)
# Run from the repository root (open the .Rproj or setwd() to the repo folder)
# =============================================================================

library(tidyverse)
library(lubridate)
library(tsibble)
source("R/functions.R")
dir.create("outputs", showWarnings = FALSE)

# -----------------------------------------------------------------------------
# Module 2  Import & parse time
# -----------------------------------------------------------------------------

# 2.1 Read with explicit column types and the logger's missing-value codes
raw <- read_csv(
  "data/orchard_hourly.csv",
  col_types = cols(
    time = col_character(),   # parse ourselves below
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

# 2.2 Parse time. Most rows are "YYYY-mm-dd HH:MM:SS" but one firmware
#     period wrote "dd/mm/YYYY HH:MM", so we give two orders.
df <- raw |>
  mutate(time = parse_date_time(
    time, orders = c("Ymd HMS", "dmY HM"),
    tz = "Asia/Bangkok"))
sum(is.na(df$time))    # must be 0 before moving on

# 2.3 Clock drift: some readings arrive at hh:59 or hh:01.
#     Rounding to the nearest hour puts them back on the hourly grid.
table(minute(df$time))
df <- df |> mutate(time = round_date(time, "hour"))

# 2.4 Duplicate timestamps
df |> count(time) |> filter(n > 1)

# same time, different values? inspect before dropping
df |> group_by(time) |> filter(n() > 1) |>
  summarise(across(temp:solar, n_distinct)) |>
  filter(if_any(temp:solar, \(x) x > 1))

df <- df |>
  arrange(time) |>
  distinct(time, .keep_all = TRUE)   # keep the first reading

# -----------------------------------------------------------------------------
# Module 3  Audit data quality
# -----------------------------------------------------------------------------

# 3.1 Sampling interval
df |>
  mutate(dt = as.numeric(difftime(time, lag(time), units = "mins"))) |>
  count(dt, sort = TRUE)

# 3.2 Missing values per variable and per day
df |> summarise(across(temp:solar, ~ mean(is.na(.x))))

df |>
  mutate(day = as_date(time)) |>
  group_by(day) |>
  summarise(across(temp:soil, ~ mean(is.na(.x)))) |>
  arrange(desc(temp))

# 3.3 Physical limits kept in one rules table
limits <- tribble(
  ~var,  ~lo, ~hi,
  "temp",  5,  45,
  "rh",    0, 100,
  "vpd",   0,   7,
  "soil",  0, 100,
  "rain",  0, 150,
  "solar", 0, 1400)

df |>
  pivot_longer(temp:solar, names_to = "var") |>
  left_join(limits, by = "var") |>
  filter(value < lo | value > hi)

# 3.4 Visual audit: plot every variable
p_audit <- df |>
  pivot_longer(temp:solar, names_to = "var") |>
  ggplot(aes(time, value)) +
  geom_line(linewidth = 0.3, colour = "#202A5C") +
  facet_wrap(~ var, ncol = 1, scales = "free_y") +
  labs(x = NULL, y = NULL)
print(p_audit)
ggsave("outputs/lab1_audit_plot.png", p_audit, width = 10, height = 10, dpi = 150)

# 3.5 Audit in one call
audit_ts(df, c("temp", "rh", "vpd", "soil", "rain", "solar"))

# Check: hottest hour of the day should be early afternoon (time zone sanity)
df |> group_by(hour = hour(time)) |>
  summarise(temp = mean(temp, na.rm = TRUE)) |>
  slice_max(temp, n = 1)

# -----------------------------------------------------------------------------
# Module 4  Regularise the time index
# -----------------------------------------------------------------------------

ts_df <- df |> as_tsibble(index = time)

interval(ts_df)      # <1h>
has_gaps(ts_df)      # TRUE
count_gaps(ts_df) |> arrange(desc(.n))

ts_df <- ts_df |> fill_gaps()
has_gaps(ts_df)      # FALSE
nrow(ts_df)          # one row per hour

saveRDS(ts_df, "outputs/lab1_hourly.rds")

# -----------------------------------------------------------------------------
# Extra: aggregate five-minute data to hourly  (slide "Aggregate Five-Minute Data")
# -----------------------------------------------------------------------------
ts_5min <- read_csv("data/orchard_5min_sample.csv",
                    col_types = cols(time = col_character())) |>
  mutate(time = ymd_hms(time, tz = "Asia/Bangkok")) |>
  as_tsibble(index = time)

hourly_from_5min <- ts_5min |>
  index_by(hour = floor_date(time, "hour")) |>
  summarise(
    n_obs = sum(!is.na(temp)),   # count first: after the next line temp is the mean
    temp  = mean(temp, na.rm = TRUE),
    rh    = mean(rh,   na.rm = TRUE),
    rain  = sum(rain,  na.rm = TRUE)
  ) |>
  mutate(temp = if_else(n_obs < 9, NA_real_, temp))

hourly_from_5min |> filter(n_obs < 12)   # incomplete hours

# =============================================================================
#  Intelligent Time-Series Data Preparation with R for Machine Learning
#  โค้ดตามสไลด์ทีละหน้า (Slide-by-slide code)
#
#  - ทุกบล็อกขึ้นต้นด้วยเลขสไลด์และชื่อสไลด์ ตรงกับสไลด์ชุด 97 หน้า (16 ธ.ค. 2026)
#  - บรรทัดที่มีป้าย  # [เชื่อม]  ไม่อยู่บนสไลด์ แต่ต้องมีเพื่อให้รันต่อกันได้ทั้งไฟล์
#  - ข้อมูล: data/orchard_hourly.csv และ data/orchard_5min_sample.csv
#  - วิธีรัน: เปิด time-series-workshop.Rproj แล้วรันทีละบล็อก (Cmd/Ctrl + Enter)
# =============================================================================


# ---- Slide 6: Packages for Today --------------------------------------------
# ติดตั้งครั้งเดียว (ทำแล้วใน 00_setup.R จึงปิดไว้)
# install.packages(c("tidyverse", "lubridate", "tsibble",
#                    "imputeTS", "slider", "forecast", "rsample",
#                    "recipes", "ranger", "torch"))
# torch::install_torch()   # one-time download of LibTorch

library(tidyverse)   # readr, dplyr, tidyr, ggplot2
library(lubridate)   # parse and shift date-times
library(tsibble)     # regular time index, gaps
library(imputeTS)    # missing-value imputation
library(slider)      # rolling-window statistics
library(forecast)    # STL-based outlier detection
library(rsample)     # rolling-origin resampling
library(recipes)     # transformations learned on train
library(ranger)      # random forest
# library(torch) is loaded at Slide 80

# [เชื่อม] สีและธีมเดียวกับรูปในสไลด์
NAVY <- "#202A5C"; TEAL <- "#1FA59A"; CORAL <- "#E8604C"; GOLD <- "#E8A317"
TZ <- "Asia/Bangkok"
theme_set(theme_minimal(base_size = 13) +
            theme(plot.title = element_text(face = "bold", colour = NAVY),
                  panel.grid.minor = element_blank(), legend.position = "bottom"))


# =============================================================================
# MODULE 2  Import & parse time
# =============================================================================

# ---- Slide 13: Read with Explicit Column Types ------------------------------
raw <- read_csv(
  "data/orchard_hourly.csv",          # บนสไลด์เขียน "orchard_hourly.csv" ไฟล์อยู่ในโฟลเดอร์ data/
  col_types = cols(
    time = col_character(),   # parse ourselves, next slide
    temp = col_double(),
    rh   = col_double(),
    vpd  = col_double(),
    soil = col_double(),
    rain = col_double(), solar = col_double()
  ),
  na = c("", "NA", "-999", "#N/A")   # logger error codes
)
problems(raw)   # rows that failed to parse

# ---- Slide 14: Parse Time with lubridate ------------------------------------
df <- raw |>
  mutate(time = ymd_hms(time, tz = "Asia/Bangkok"))   # จะเตือน: บางแถวเป็นรูปแบบ dd/mm/YYYY

# mixed formats in one column? give several orders
df <- raw |>
  mutate(time = parse_date_time(
    time, orders = c("Ymd HMS", "dmY HM", "Ymd HM"),
    tz = "Asia/Bangkok"))

sum(is.na(df$time))   # must be 0 before moving on

# ---- Slide 15: with_tz() vs force_tz() --------------------------------------
t <- ymd_hms("2026-03-01 05:00:00", tz = "UTC")   # [เชื่อม] เวลาตัวอย่าง
with_tz(t, "Asia/Bangkok")
# 05:00 UTC -> 12:00 +07
force_tz(t, "Asia/Bangkok")
# 12:00 UTC -> 12:00 +07

# ---- Slide 16: Sort, Then Remove Duplicate Timestamps -----------------------
# how many timestamps appear more than once?
df |> count(time) |> filter(n > 1)

# same time, different values? inspect before dropping
df |> group_by(time) |> filter(n() > 1) |>
  summarise(across(temp:soil, n_distinct))

# ---- Slide 17: What Duplicate Timestamps Look Like --------------------------
# Case A: same time, same values -> exact copy
df |> filter(time >= ymd_h("2024-01-10 12", tz = TZ),
             time <= ymd_h("2024-01-10 14", tz = TZ)) |>
  select(time, temp, rh, vpd, soil)
# Case B: same time, different values -> look before dropping
df |> filter(time == ymd_h("2024-08-01 01", tz = TZ)) |>
  select(time, temp, rh, vpd, soil)
nrow(df)   # 21,737 rows before distinct()

df <- df |>
  arrange(time) |>
  distinct(time, .keep_all = TRUE)
nrow(df)   # 21,708 rows: distinct() keeps the first row of each time

# ---- Slide 19: Thai Date Traps: Before and After ----------------------------
dmy_hm("01/03/2569 14:00", tz = TZ) - years(543)     # 1 Buddhist year -> 2026-03-01 14:00
as.Date(46373, origin = "1899-12-30")                 # 2 Excel serial  -> 2026-12-17
dmy("03/01/2026"); mdy("03/01/2026")                  # 3 day/month swap -> 3 Jan vs 1 Mar
with_tz(ymd_hm("2026-03-01 07:00", tz = "UTC"), TZ)   # 4 logger in UTC -> 14:00 +07


# =============================================================================
# MODULE 3  Audit data quality
# =============================================================================

# ---- Slide 21: Check the Sampling Interval ----------------------------------
df |>
  mutate(dt = as.numeric(difftime(time, lag(time),
                                 units = "mins"))) |>
  count(dt, sort = TRUE)

# [เชื่อม] แก้ clock drift (นาทีที่ 1 หรือ 59) ให้ตรงชั่วโมง แล้วตัดซ้ำอีกครั้ง
# ถ้าไม่ทำ tsibble จะเห็นช่วงห่าง 1 นาที และ fill_gaps() จะสร้างแถวเป็นล้าน
table(minute(df$time))
df <- df |>
  mutate(time = round_date(time, "hour")) |>
  arrange(time) |>
  distinct(time, .keep_all = TRUE)

# ---- รูปของสไลด์ 9: Four Problems in a Few Weeks of Real Data ----------------
# (สไลด์ 9 อยู่ก่อนการอ่านไฟล์ แต่รูปต้องใช้ข้อมูลที่อ่านและแก้เวลาแล้ว จึงวางไว้ตรงนี้)
# ข้อมูลจริงหนึ่งเดือน: ค่าพุ่ง ค่าดิ่ง ช่องว่าง และค่าค้าง อยู่ในช่วงเดียวกัน
df |>
  filter(time >= ymd("2026-03-24", tz = TZ), time < ymd("2026-04-25", tz = TZ)) |>
  complete(time = seq(min(time), max(time), by = "hour")) |>   # แถวที่หายกลายเป็น NA เส้นจึงขาด
  ggplot(aes(time, temp)) +
  geom_line(colour = NAVY, linewidth = 0.4) +
  labs(title = "Real hourly temperature: spikes, a drop, gaps and a flatline",
       x = NULL, y = "air temperature (°C)")

# ---- Slide 22: Measure Missing Values Two Ways ------------------------------
# share of NA per variable
df |> summarise(across(temp:soil, ~ mean(is.na(.x))))

# share of NA per day, worst days first
df |>
  mutate(day = as_date(time)) |>
  group_by(day) |>
  summarise(across(temp:soil, ~ mean(is.na(.x)))) |>
  arrange(desc(temp))

# ---- Slide 23: Check Physical Limits with a Rules Table ---------------------
limits <- tribble(
  ~var,  ~lo, ~hi,
  "temp",  5,  45,
  "rh",    0, 100,
  "vpd",   0,   7,
  "soil",  0, 100)

df |>
  pivot_longer(temp:soil, names_to = "var") |>
  left_join(limits, by = "var") |>
  filter(value < lo | value > hi) |>
  count(var)

# ---- Slide 24: Plot Every Variable Before Anything Else ---------------------
df |>
  pivot_longer(temp:soil, names_to = "var") |>
  ggplot(aes(time, value)) +
  geom_line(linewidth = 0.3, colour = "#202A5C") +
  facet_wrap(~ var, ncol = 1, scales = "free_y") +
  labs(x = NULL, y = NULL)

# ซูมดูแค่เดือนพฤษภาคม 2026
df |>
  filter(time >= ymd("2026-05-01", tz = "Asia/Bangkok"),
         time <  ymd("2026-06-01", tz = "Asia/Bangkok")) |>
  pivot_longer(temp:soil, names_to = "var") |>
  ggplot(aes(time, value)) +
  geom_line(linewidth = 0.4, colour = "#202A5C") +
  facet_wrap(~ var, ncol = 1, scales = "free_y") +
  labs(x = NULL, y = NULL)

# ---- Slide 25: Wrap the Audit in a Function ---------------------------------
audit_ts <- function(df, vars) {
  dt <- as.numeric(diff(df$time), units = "mins")
  tibble(
    rows       = nrow(df),
    start      = min(df$time),
    end        = max(df$time),
    dup_times  = sum(duplicated(df$time)),
    main_step  = as.numeric(names(which.max(table(dt)))),
    odd_steps  = sum(dt != main_step),
    pct_na     = mean(is.na(as.matrix(df[vars]))) * 100
  )
}
audit_ts(df, c("temp", "rh", "vpd", "soil"))


# =============================================================================
# MODULE 4  Regularise the time index
# =============================================================================

# ---- Slide 28: Create a tsibble and Find the Gaps ---------------------------
ts_df <- df |> as_tsibble(index = time)

interval(ts_df)     # <1h>
has_gaps(ts_df)     # TRUE

count_gaps(ts_df)

print(count_gaps(ts_df), n = Inf)

# ---- Slide 29: Make Missing Rows Visible with fill_gaps() -------------------
ts_df <- ts_df |> fill_gaps()

has_gaps(ts_df)          # FALSE
nrow(ts_df)              # one row per hour, start to end

# why it matters: lag() now means exactly one hour
ts_df |> mutate(temp_lag1 = lag(temp)) |> head()

# ---- Slide 30: Aggregate Five-Minute Data to Hourly -------------------------
# [เชื่อม] อ่านไฟล์ตัวอย่างรายห้านาที
ts_5min <- read_csv("data/orchard_5min_sample.csv",
                    col_types = cols(time = col_character())) |>
  mutate(time = ymd_hms(time, tz = "Asia/Bangkok")) |>
  as_tsibble(index = time)

hourly <- ts_5min |>
  index_by(hour = floor_date(time, "hour")) |>
  summarise(
    n_obs  = sum(!is.na(temp)),   # นับก่อน: บรรทัดถัดไป temp จะกลายเป็นค่าเฉลี่ยแล้ว
    temp   = mean(temp, na.rm = TRUE),
    rh     = mean(rh,   na.rm = TRUE),
    rain   = sum(rain,  na.rm = TRUE)
  ) |>
  mutate(temp = if_else(n_obs < 9, NA_real_, temp))
hourly


# =============================================================================
# MODULE 5  Missing values
# =============================================================================

# ---- Slide 34: Measure Gap Length First -------------------------------------
statsNA(ts_df$temp)
ggplot_na_distribution(ts_df$temp)
ggplot_na_gapsize(ts_df$temp)

# รูปในสไลด์: ชั่วโมงที่หาย แยกตามความยาวช่องว่าง
na_runs <- rle(is.na(ts_df$temp))
gap_len <- na_runs$lengths[na_runs$values]
tibble(len = gap_len) |>
  mutate(size = cut(len, c(0, 3, 24, Inf), labels = c("1–3 h", "4–24 h", ">24 h"))) |>
  group_by(size, .drop = FALSE) |> summarise(hours = sum(len)) |>
  ggplot(aes(size, hours, fill = size)) +
  geom_col(show.legend = FALSE) +
  geom_text(aes(label = paste(hours, "h")), vjust = -0.4) +
  scale_fill_manual(values = c(TEAL, GOLD, CORAL)) +
  labs(title = "Where the missing hours sit", x = NULL, y = "missing hours")

# ---- Slide 36 (รูป): Linear vs Seasonal on a 10-Hour Gap -----------------
# ซ่อนค่าจริง 10 ชั่วโมง (08:00–17:00 วันที่ 1 มี.ค. 2026) แล้วเติมสองวิธี
x_true <- ts_df$temp
gap    <- which(ts_df$time >= ymd_h("2026-03-01 08", tz = TZ) &
                ts_df$time <= ymd_h("2026-03-01 17", tz = TZ))
x_gap  <- x_true; x_gap[gap] <- NA
x_lin  <- as.numeric(na_interpolation(x_gap))
x_sea  <- as.numeric(na_seadec(ts(x_gap, frequency = 24), algorithm = "interpolation"))
c(linear_MAE = mean(abs(x_lin[gap] - x_true[gap])),
  seasonal_MAE = mean(abs(x_sea[gap] - x_true[gap])))

win34 <- (min(gap) - 36):(max(gap) + 36)
tibble(time = ts_df$time[win34], observed = x_gap[win34], `true (hidden)` = x_true[win34],
       `linear interpolation` = x_lin[win34], `seasonal decomposition` = x_sea[win34]) |>
  mutate(across(c(`true (hidden)`, `linear interpolation`, `seasonal decomposition`),
                \(v) if_else(row_number() %in% (gap - min(win34) + 1), v, NA_real_))) |>
  pivot_longer(-time, names_to = "series") |>
  ggplot(aes(time, value, colour = series, linetype = series)) +
  annotate("rect", xmin = ts_df$time[min(gap)], xmax = ts_df$time[max(gap)],
           ymin = -Inf, ymax = Inf, fill = GOLD, alpha = 0.2) +
  geom_line(linewidth = 0.9, na.rm = TRUE) +
  scale_colour_manual(values = c(observed = NAVY, `true (hidden)` = "grey60",
                                 `linear interpolation` = CORAL, `seasonal decomposition` = TEAL)) +
  scale_linetype_manual(values = c(observed = 1, `true (hidden)` = 1,
                                   `linear interpolation` = 2, `seasonal decomposition` = 1)) +
  labs(title = "A 10-hour gap: the straight line erases the daily cycle",
       x = NULL, y = "°C", colour = NULL, linetype = NULL)

# ---- Slide 37: Impute with a Gap Limit and a Flag ---------------------------
temp_ts <- ts(ts_df$temp, frequency = 24)   # daily cycle

ts_df <- ts_df |>
  mutate(
    temp_was_na = is.na(temp),
    temp_fill   = as.numeric(
      na_seadec(temp_ts, algorithm = "interpolation",
                maxgap = 24))
  )

mean(is.na(ts_df$temp_fill))   # long gaps remain NA

# ---- Slide 38 (รูป): How Seasonal Imputation Fills a Gap ------------------
seas  <- decompose(ts(as.numeric(na_interpolation(x_gap)), frequency = 24))$seasonal
deseas_fill <- as.numeric(na_interpolation(x_gap - seas))
tibble(time = ts_df$time[win34],
       `1. observed with gap` = x_gap[win34],
       `2. daily cycle (seasonal)` = as.numeric(seas)[win34],
       `3. cycle removed + straight line` = deseas_fill[win34],
       `4. cycle added back` = (deseas_fill + as.numeric(seas))[win34]) |>
  pivot_longer(-time, names_to = "step") |>
  ggplot(aes(time, value)) +
  annotate("rect", xmin = ts_df$time[min(gap)], xmax = ts_df$time[max(gap)],
           ymin = -Inf, ymax = Inf, fill = GOLD, alpha = 0.2) +
  geom_line(colour = NAVY, linewidth = 0.8, na.rm = TRUE) +
  facet_wrap(~ step, ncol = 2, scales = "free_y") +
  labs(title = "How seasonal imputation fills a gap", x = NULL, y = NULL)

# ---- Slide 39: Hide Real Values, Then Score Each Method ---------------------
# (na_kalman ใช้เวลาประมาณ 1–2 นาที)
set.seed(2569)
x <- as.numeric(ts_df$temp)
ok <- which(!is.na(x))
starts <- sample(ok[ok < length(x) - 6], 30)
idx <- unique(unlist(lapply(starts, \(s) s:(s + 5))))
idx <- idx[!is.na(x[idx])]
x_mask <- x; x_mask[idx] <- NA

rmse <- \(a, b) sqrt(mean((a - b)^2))
xm <- ts(x_mask, frequency = 24)
c(linear   = rmse(na_interpolation(xm)[idx], x[idx]),
  kalman   = rmse(na_kalman(xm)[idx],        x[idx]),
  seasonal = rmse(na_seadec(xm)[idx],        x[idx]))

# ---- Slide 40 (รูป): the scores as a bar chart ------------------------------
scores <- c(linear   = rmse(na_interpolation(xm)[idx], x[idx]),
            kalman   = rmse(na_kalman(xm)[idx],        x[idx]),
            seasonal = rmse(na_seadec(xm)[idx],        x[idx]))
tibble(method = names(scores), RMSE = scores) |>
  ggplot(aes(reorder(method, -RMSE), RMSE, fill = method)) +
  geom_col(show.legend = FALSE) +
  geom_text(aes(label = sprintf("%.2f °C", RMSE)), vjust = -0.4) +
  scale_fill_manual(values = c(linear = CORAL, kalman = GOLD, seasonal = TEAL)) +
  labs(title = "Error on 30 hidden 6-hour blocks", x = NULL, y = "RMSE (°C)")


# =============================================================================
# MODULE 6  Outliers & anomalies
# =============================================================================

# ---- Slide 43: Physical Limits and Rate of Change ---------------------------
ts_df <- ts_df |>
  mutate(
    # impossible values become NA
    rh   = if_else(rh < 0 | rh > 100, NA_real_, rh),
    # air temperature rarely moves > 5 °C in one hour
    jump = abs(temp - lag(temp)) > 5,
    flag_rate = replace_na(jump, FALSE)
  )

ts_df |> filter(flag_rate) |> select(time, temp)

# ---- Slide 45: Hampel Filter in R -------------------------------------------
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
    flag_hampel = abs(resid - med) > k * madv)

# ---- รูปของสไลด์ 44: Hampel band, median ± 5·MAD ---------------------------
# (ใช้คอลัมน์ resid, med, madv ที่คำนวณในสไลด์ 45 จึงวางไว้หลังสไลด์ 45)
ts_df |>
  as_tibble() |>
  filter(time >= ymd("2025-03-07", tz = TZ), time < ymd("2025-03-17", tz = TZ)) |>
  mutate(base = temp - resid,                       # ค่ากลางของชั่วโมงนั้น
         lo = base + med - k * madv, hi = base + med + k * madv) |>
  ggplot(aes(time)) +
  geom_ribbon(aes(ymin = lo, ymax = hi, fill = "median ± 5·MAD"), alpha = 0.25, na.rm = TRUE) +
  geom_line(aes(y = temp, colour = "observed"), linewidth = 0.5, na.rm = TRUE) +
  geom_point(data = \(d) filter(d, flag_hampel), aes(y = temp, colour = "flagged"),
             shape = 21, size = 4, stroke = 1.3) +
  scale_fill_manual(values = TEAL, name = NULL) +
  scale_colour_manual(values = c(observed = NAVY, flagged = CORAL), name = NULL) +
  labs(title = "Hampel filter on the de-seasonalised series", x = NULL, y = "°C")

# ---- Slide 46: Hampel Filter: the Output ------------------------------------
count(ts_df, flag_hampel)
ts_df |> filter(flag_hampel) |> select(time, temp, resid, med, madv)

# ---- Slide 47: STL Outliers and Flatline Detection --------------------------
out <- tsoutliers(ts(ts_df$temp, frequency = 24))
out$index          # positions flagged
out$replacements   # suggested values

# flatline: same value for 6 hours or more
ts_df <- ts_df |>
  as_tibble() |>
  mutate(run = consecutive_id(temp)) |>
  group_by(run) |>
  mutate(flag_flat = n() >= 6 & !is.na(temp)) |>
  ungroup()

# ---- Slide 48 (รูป): How tsoutliers() Finds a Spike -------------------------
ts_df[out$index, c("time", "temp")] |> mutate(replacement = out$replacements)

fit_stl <- mstl(na.interp(ts(ts_df$temp, frequency = 24)))   # STL แบบที่ tsoutliers ใช้ข้างใน
stl_df <- tibble(time = ts_df$time, temp = ts_df$temp,
                 expected  = as.numeric(fit_stl[, "Trend"] + fit_stl[, "Seasonal24"]),
                 remainder = as.numeric(fit_stl[, "Remainder"]),
                 flagged   = seq_len(nrow(ts_df)) %in% out$index)
q <- quantile(stl_df$remainder, c(0.25, 0.75)); band <- q + c(-3, 3) * diff(q)

stl_df |>
  filter(time >= ymd("2026-05-05", tz = TZ), time < ymd("2026-05-11", tz = TZ)) |>
  transmute(time, `1) temperature and STL fit` = temp, expected,
            `2) remainder = temp − trend − seasonal` = remainder, flagged) |>
  pivot_longer(c(`1) temperature and STL fit`, `2) remainder = temp − trend − seasonal`),
               names_to = "panel") |>
  mutate(expected = if_else(startsWith(panel, "1"), expected, NA_real_)) |>
  ggplot(aes(time, value)) +
  geom_rect(data = tibble(panel = "2) remainder = temp − trend − seasonal"),
            aes(xmin = -Inf, xmax = Inf, ymin = band[1], ymax = band[2]),
            inherit.aes = FALSE, fill = TEAL, alpha = 0.15) +
  geom_line(aes(y = expected), colour = TEAL, linetype = 2, na.rm = TRUE) +
  geom_line(colour = NAVY) +
  geom_point(data = \(d) filter(d, flagged), colour = CORAL, size = 3.5) +
  facet_wrap(~ panel, ncol = 1, scales = "free_y") +
  labs(title = "tsoutliers(): outside Q1 − 3·IQR to Q3 + 3·IQR → outlier",
       x = NULL, y = NULL)

# ---- Slide 49 (รูป): How a Flatline Looks ------------------------------------
ts_df |> filter(flag_flat) |> select(time, temp)

stl_df |>
  mutate(flag_flat = ts_df$flag_flat) |>
  filter(time >= ymd("2026-04-20", tz = TZ), time < ymd_h("2026-04-24 12", tz = TZ)) |>
  ggplot(aes(time)) +
  geom_line(aes(y = expected, colour = "expected daily cycle (STL)"), linetype = 2) +
  geom_line(aes(y = temp, colour = "temp (observed)"), na.rm = TRUE) +
  geom_point(data = \(d) filter(d, flag_flat), aes(y = temp, colour = "flag_flat = TRUE"), size = 3) +
  scale_colour_manual(values = c(`temp (observed)` = NAVY, `expected daily cycle (STL)` = TEAL,
                                 `flag_flat = TRUE` = CORAL), name = NULL) +
  labs(title = "A stuck sensor: the reading freezes for 8 hours", x = NULL, y = "°C")

# ---- Slide 50: Fix, Remove, or Flag? ----------------------------------------
#  ใส่การตัดสินใจลงโค้ด: ค่าที่ติดธงกลายเป็น NA แล้วเติมใหม่ทุกตัวแปร
# ตารางดิบไม่ถูกแก้ ทุกอย่างอยู่ในโค้ดนี้ ย้อนกลับได้เสมอ
ts_df <- ts_df |>
  mutate(
    flag_stl  = row_number() %in% out$index,
    flag_temp = replace_na(flag_hampel, FALSE) | flag_stl | flag_flat,
    temp      = if_else(flag_temp, NA_real_, temp),
    temp_was_na = is.na(temp),
    temp_fill = as.numeric(na_seadec(ts(temp, frequency = 24),
                                     algorithm = "interpolation", maxgap = 24)),
    rh    = as.numeric(na_seadec(ts(rh,    frequency = 24), algorithm = "interpolation", maxgap = 24)),
    vpd   = as.numeric(na_seadec(ts(vpd,   frequency = 24), algorithm = "interpolation", maxgap = 24)),
    solar = pmax(as.numeric(na_seadec(ts(solar, frequency = 24), algorithm = "interpolation", maxgap = 24)), 0),
    soil  = as.numeric(na_interpolation(soil, maxgap = 24)),
    rain  = as.numeric(na_replace(rain, fill = 0, maxgap = 24)))   # ฝนที่หายส่วนใหญ่คือไม่มีฝน
count(ts_df, flag_temp)


# =============================================================================
# MODULE 7  Feature engineering (past information only)
# =============================================================================

# ---- Slide 53: Lag Features for Several Variables at Once -------------------
ml <- ts_df |>
  as_tibble() |>
  mutate(across(
    c(temp_fill, rh, vpd),
    list(l1  = \(x) lag(x, 1),
         l3  = \(x) lag(x, 3),
         l24 = \(x) lag(x, 24)),
    .names = "{.col}_{.fn}"
  ))

names(ml)   # temp_fill_l1, temp_fill_l3, temp_fill_l24, ...

# ---- Slide 54: What the Lag Columns Look Like -------------------------------
ml |>
  select(time, temp_fill, temp_fill_l1, temp_fill_l3, temp_fill_l24) |>
  slice(c(1:5, 25:27))

# ---- Slide 55: Rolling Statistics, Shifted One Step -------------------------
ml <- ml |>
  mutate(
    temp_ma24 = lag(slide_dbl(temp_fill, mean,
                  .before = 23, .complete = TRUE)),
    temp_sd24 = lag(slide_dbl(temp_fill, sd,
                  .before = 23, .complete = TRUE)),
    vpd_max24 = lag(slide_dbl(vpd, max,
                  .before = 23, .complete = TRUE))
  )

# ---- Slide 56: How the 24-Hour Window Rolls ---------------------------------
ml |>
  mutate(window24 = slide_dbl(temp_fill, mean, .before = 23, .complete = TRUE)) |>
  select(time, temp_fill, window24, temp_ma24) |>
  slice(c(1, 2, 23:27))   # temp_ma24 = window24 moved down one row

# ---- Slide 57: Calendar and Fourier Terms -----------------------------------
ml <- ml |>
  mutate(
    hour   = hour(time),
    wday   = wday(time, week_start = 1),
    month  = month(time),
    hr_sin = sin(2 * pi * hour / 24),
    hr_cos = cos(2 * pi * hour / 24),
    doy    = yday(time),
    yr_sin = sin(2 * pi * doy / 365.25),
    yr_cos = cos(2 * pi * doy / 365.25)
  )

# ---- Slide 58 (รูป): Why sin and cos Together? -------------------------------
sin(2 * pi * 3 / 24); sin(2 * pi * 9 / 24)   # sin alone: 03:00 and 09:00 are equal
cos(2 * pi * 3 / 24); cos(2 * pi * 9 / 24)   # cos tells them apart

tibble(hour = seq(0, 24, by = 0.1)) |>
  mutate(hr_sin = sin(2 * pi * hour / 24), hr_cos = cos(2 * pi * hour / 24)) |>
  pivot_longer(-hour) |>
  ggplot(aes(hour, value, colour = name)) +
  geom_line(linewidth = 1) +
  scale_colour_manual(values = c(hr_sin = CORAL, hr_cos = TEAL)) +
  labs(title = "Two waves, each between -1 and 1", x = "hour", y = NULL, colour = NULL)

tibble(hour = 0:23) |>
  mutate(hr_sin = sin(2 * pi * hour / 24), hr_cos = cos(2 * pi * hour / 24)) |>
  ggplot(aes(hr_cos, hr_sin, label = hour)) +
  geom_point(aes(colour = hour %in% c(23, 0)), size = 9, show.legend = FALSE) +
  geom_text(colour = "white", size = 3.5) +
  scale_colour_manual(values = c(`FALSE` = NAVY, `TRUE` = CORAL)) +
  coord_equal() +
  labs(title = "Daily cycle on a circle: 23 sits next to 0")

# ---- Slide 59: Derive Physically Meaningful Features ------------------------
# saturation vapour pressure (Tetens), kPa
es <- \(t) 0.6108 * exp(17.27 * t / (t + 237.3))

ml <- ml |>
  mutate(
    vpd_calc = es(temp_fill) * (1 - rh / 100),
    vpd_diff = vpd - vpd_calc,     # sensor cross-check
    g        = log(rh / 100) + 17.27 * temp_fill /
               (temp_fill + 237.3),
    dew_dep  = temp_fill - 237.3 * g / (17.27 - g)  # °C
  )

ml_all <- ml   # [เชื่อม] เก็บตารางครบทุกชั่วโมงไว้ใช้ที่ Module 9–10


# =============================================================================
# MODULE 8  Split without leaking
# =============================================================================

# ---- Slide 62: Chronological Split in R -------------------------------------
ml <- ml |>
  select(-jump, -resid, -med, -madv, -run) |>   # [เชื่อม] ตัดคอลัมน์ช่วยคำนวณที่มี NA ออกก่อน drop_na()
  arrange(time) |> drop_na()

n     <- nrow(ml)
cut   <- floor(0.8 * n)
train <- ml[1:cut, ]
test  <- ml[(cut + 1):n, ]

range(train$time)
range(test$time)   # must start after train ends

# ---- Slide 63: Rolling-Origin Cross-Validation ------------------------------
library(rsample)
folds <- rolling_origin(
  train,
  initial    = 24 * 60,  # 60 days
  assess     = 24 * 7,   # next 7 days
  skip       = 24 * 7,
  cumulative = TRUE)

nrow(folds)   # number of folds

# ---- Slide 64: Fit Every Statistic on Train Only ----------------------------
cols <- c("temp_fill", "rh", "vpd")
mu <- sapply(train[cols], mean, na.rm = TRUE)
sg <- sapply(train[cols], sd,   na.rm = TRUE)

train[cols] <- scale(train[cols], center = mu, scale = sg)
test[cols]  <- scale(test[cols],  center = mu, scale = sg)

# same rule for imputation profiles
hr_profile <- train |> group_by(hour) |>
  summarise(temp_hr = median(temp_fill, na.rm = TRUE))


# =============================================================================
# MODULE 9  Transform & scale
# =============================================================================

# ---- Slide 71 (รูป): Right-Skewed Variables: log(1 + x) ---------------------
df |>
  filter(!is.na(rain)) |>
  transmute(`Hourly rainfall (mm): raw` = rain,
            `After log1p(): long tail compressed` = log1p(rain)) |>
  pivot_longer(everything()) |>
  mutate(name = fct_inorder(name)) |>
  ggplot(aes(value, fill = name)) +
  geom_histogram(bins = 40, show.legend = FALSE) +
  facet_wrap(~ name, scales = "free") +
  scale_fill_manual(values = c(CORAL, TEAL)) +
  labs(x = NULL, y = "count")

# ---- Slide 72 (รูป): Variance That Grows with the Level: Box-Cox -------------
# ข้อมูลอากาศในสวนไม่มีลักษณะนี้ จึงจำลองอนุกรมที่โตแบบทวีคูณ 240 ชั่วโมง
set.seed(2569)
y_grow <- exp(3 + 0.011 * (1:240) + cumsum(rnorm(240, 0, 0.03)))
BoxCox.lambda(y_grow)            # λ ที่ใกล้ 0 แปลว่าใช้ log ได้
tibble(hour = 1:240,
       `Raw: swings grow with the level` = y_grow,
       `Log (Box-Cox, λ = 0): constant swings` = BoxCox(y_grow, lambda = 0)) |>
  pivot_longer(-hour) |>
  mutate(name = fct_inorder(name)) |>
  ggplot(aes(hour, value, colour = name)) +
  geom_line(show.legend = FALSE) +
  facet_wrap(~ name, scales = "free_y") +
  scale_colour_manual(values = c(CORAL, TEAL)) +
  labs(x = "hour", y = NULL)

# ---- Slide 73: A Preprocessing Recipe Learned on Train ----------------------
library(recipes)
rec <- recipe(temp_fill ~ ., data = train) |>
  update_role(time, new_role = "id") |>
  # rainfall, if you have it: step_log(rain, offset = 1)
  step_YeoJohnson(vpd_diff) |>
  step_normalize(all_numeric_predictors()) |>
  prep(training = train)

train_p <- bake(rec, new_data = train)
test_p  <- bake(rec, new_data = test)
tidy(rec, number = 2)   # the means and sds it learned

# ---- Slide 74: Scaling for LSTM and TCN -------------------------------------
# [เชื่อม] แบ่ง train / valid / test ตามวันที่ บนตารางครบทุกชั่วโมง
t_valid <- ymd("2025-07-01", tz = "Asia/Bangkok")   # train: Jan 2024 – Jun 2025
t_test  <- ymd("2026-01-01", tz = "Asia/Bangkok")   # valid: Jul – Dec 2025, test: 2026
clean <- ml_all |>
  mutate(set = case_when(time < t_valid ~ "train",
                         time < t_test  ~ "valid",
                         TRUE           ~ "test"))
count(clean, set)

F_COLS <- c("temp_fill", "rh", "vpd", "soil", "rain", "solar",
            "hr_sin", "hr_cos")
nn_df <- clean |> mutate(rain = log1p(rain))      # skewed, many zeros

tr <- filter(nn_df, set == "train")
mu <- sapply(tr[F_COLS], mean, na.rm = TRUE)
sg <- sapply(tr[F_COLS], sd,   na.rm = TRUE)

X_all <- sweep(sweep(as.matrix(nn_df[F_COLS]), 2, mu), 2, sg, "/")
y_all <- X_all[, "vpd"]                          # scaled target
inv_vpd <- \(z) z * sg["vpd"] + mu["vpd"]       # back to kPa

# ---- Slide 75: Always Return to the Original Scale --------------------------
# แนวคิดบนสไลด์ (ใช้จริงที่ Slide 91 ผ่าน predict_net())
# pred_kpa <- inv_vpd(pred_scaled)          # back to kPa
# pred_mm  <- expm1(pred_log)               # back to mm
# mae <- mean(abs(pred_kpa - truth_kpa))


# =============================================================================
# MODULE 10  Forecast VPD for the next 24 hours
# =============================================================================

# ---- Slide 83: From a Table to Windows --------------------------------------
# (สไลด์ 82 ใช้ w_te จากสไลด์นี้ จึงต้องรันสไลด์ 83 ก่อน)
make_windows <- function(X, y, set_vec, which_set, L = 72, H = 24) {
  ends <- which(set_vec == which_set)
  ends <- ends[ends >= L & ends + H <= length(y)]
  ends <- ends[set_vec[ends + H] == which_set]
  ok <- vapply(ends, \(e) !anyNA(X[(e - L + 1):e, ]) &&
                         !anyNA(y[(e + 1):(e + H)]), logical(1))
  ends <- ends[ok]
  xa <- array(NA_real_, c(length(ends), L, ncol(X)))
  ya <- matrix(NA_real_, length(ends), H)
  for (k in seq_along(ends)) {
    e <- ends[k]
    xa[k, , ] <- X[(e - L + 1):e, ]; ya[k, ] <- y[(e + 1):(e + H)]
  }
  list(x = xa, y = ya, ends = ends)
}

# [เชื่อม] สร้างหน้าต่างของแต่ละชุด
w_tr <- make_windows(X_all, y_all, nn_df$set, "train")
w_va <- make_windows(X_all, y_all, nn_df$set, "valid")
w_te <- make_windows(X_all, y_all, nn_df$set, "test")
dim(w_tr$x); dim(w_va$x); dim(w_te$x)   # [windows, 72 hours, 8 features]

# ---- Slide 82: Seasonal Naive and Random Forest (Direct) --------------------
ml <- ml_all   # [เชื่อม] ใช้ตารางครบทุกชั่วโมง ให้แถวตรงกับ w_te$ends
rf_feats <- c("temp_fill", "rh", "vpd",                       # [เชื่อม] ตัวแปรที่ใช้
              grep("_l(1|3|24)$", names(ml), value = TRUE),
              "temp_ma24", "temp_sd24", "vpd_max24",
              "hr_sin", "hr_cos", "yr_sin", "yr_cos")

# baseline: the same hour yesterday
snaive_te <- t(vapply(w_te$ends,
  \(e) nn_df$vpd[(e + 1):(e + 24) - 24], numeric(24)))

rf_pred <- map(c(1, 6, 12, 24), \(h) {
  tab <- ml |> mutate(target = lead(vpd, h))
  tr  <- tab |> filter(time < t_valid) |>
    select(all_of(rf_feats), target) |> drop_na()
  fit <- ranger(target ~ ., data = tr, num.trees = 300)
  predict(fit, data = tab[w_te$ends, rf_feats])$predictions
})

# ---- Slide 85: An LSTM Forecaster in torch ----------------------------------
library(torch)   # first time: install.packages("torch"); install_torch()
torch_manual_seed(2569)   # [เชื่อม] ให้ผลซ้ำได้

lstm_net <- nn_module("lstm_net",
  initialize = function(n_feat, hidden = 64, horizon = 24) {
    self$lstm <- nn_lstm(input_size = n_feat, hidden_size = hidden,
                         batch_first = TRUE)
    self$head <- nn_linear(hidden, horizon)
  },
  forward = function(x) {
    out  <- self$lstm(x)[[1]]        # [batch, time, hidden]
    last <- out[, out$size(2), ]     # last hour
    self$head(last)
  })

# ---- Slide 87: A TCN Block and Network in torch -----------------------------
tcn_block <- nn_module("tcn_block",
  initialize = function(c_in, c_out, k, dilation) {
    self$pad   <- (k - 1) * dilation             # causal: left only
    self$conv1 <- nn_conv1d(c_in,  c_out, k, dilation = dilation)
    self$conv2 <- nn_conv1d(c_out, c_out, k, dilation = dilation)
    self$skip  <- if (c_in != c_out) nn_conv1d(c_in, c_out, 1)
                  else nn_identity()
  },
  forward = function(x) {
    y <- nnf_relu(self$conv1(nnf_pad(x, c(self$pad, 0))))
    y <- nnf_relu(self$conv2(nnf_pad(y, c(self$pad, 0))))
    nnf_relu(y + self$skip(x))                   # residual
  })
# tcn_net stacks 5 blocks (dilations 1–16), permutes x to
# [batch, features, time], and maps the last step to 24 outputs
tcn_net <- nn_module("tcn_net",                 # [เชื่อม] ตามคำอธิบายบนสไลด์
  initialize = function(n_feat, channels = 32, k = 3,
                        dilations = c(1, 2, 4, 8, 16), horizon = 24) {
    self$n_blocks <- length(dilations)
    self$blocks <- nn_module_list(lapply(seq_along(dilations), \(i)
      tcn_block(if (i == 1) n_feat else channels, channels, k, dilations[i])))
    self$head <- nn_linear(channels, horizon)
  },
  forward = function(x) {
    x <- x$permute(c(1, 3, 2))
    for (i in seq_len(self$n_blocks)) x <- self$blocks[[i]](x)
    self$head(x[, , x$size(3)])
  })

# ---- Slide 88: Train with Early Stopping on Validation ----------------------
# [เชื่อม] dataset และ dataloader ที่ train_net() ใช้
win_ds <- dataset("win_ds",
  initialize = function(x, y) {
    self$x <- torch_tensor(x, dtype = torch_float())
    self$y <- torch_tensor(y, dtype = torch_float())
  },
  .getbatch = function(i) list(x = self$x[i, , ], y = self$y[i, ]),
  .length = function() self$x$size(1))
dl_tr <- dataloader(win_ds(w_tr$x, w_tr$y), batch_size = 256, shuffle = TRUE)
dl_va <- dataloader(win_ds(w_va$x, w_va$y), batch_size = 1024)

train_net <- function(model, epochs = 30, lr = 1e-3, patience = 5) {
  opt <- optim_adam(model$parameters, lr = lr); best <- Inf; wait <- 0
  for (ep in seq_len(epochs)) {
    model$train()
    coro::loop(for (b in dl_tr) {
      opt$zero_grad()
      loss <- nnf_mse_loss(model(b$x), b$y); loss$backward(); opt$step()
    })
    model$eval(); va <- c()
    with_no_grad(coro::loop(for (b in dl_va)
      va <- c(va, nnf_mse_loss(model(b$x), b$y)$item())))
    cat(sprintf("epoch %2d  valid MSE %.4f\n", ep, mean(va)))   # [เชื่อม] ดูความคืบหน้า
    if (mean(va) < best) { best <- mean(va); wait <- 0
      best_state <- lapply(model$state_dict(), \(t) t$clone())
    } else if ((wait <- wait + 1) >= patience) break
  }
  model$load_state_dict(best_state); model
}

# [เชื่อม] ฝึกโมเดลและทำนายชุด test (ใช้เวลาหลายนาที)
predict_net <- function(model, x) {
  model$eval()
  with_no_grad({ p <- model(torch_tensor(x, dtype = torch_float())) })
  inv_vpd(as_array(p))                          # back to kPa
}
fit_lstm <- train_net(lstm_net(n_feat = length(F_COLS)))
fit_tcn  <- train_net(tcn_net(n_feat = length(F_COLS)))

# ---- Slide 91: Compare on the Same Test Windows -----------------------------
truth_te  <- inv_vpd(w_te$y)                  # [n, 24] in kPa
pred_lstm <- predict_net(fit_lstm, w_te$x)
pred_tcn  <- predict_net(fit_tcn,  w_te$x)

mae_h <- \(pred) colMeans(abs(pred - truth_te))
by_h <- bind_rows(
  tibble(model = "Seasonal naive", h = 1:24, MAE = mae_h(snaive_te)),
  tibble(model = "LSTM",           h = 1:24, MAE = mae_h(pred_lstm)),
  tibble(model = "TCN",            h = 1:24, MAE = mae_h(pred_tcn)))

# [เชื่อม] เพิ่ม random forest ที่ 1, 6, 12, 24 ชั่วโมง
by_h <- bind_rows(by_h,
  tibble(model = "Random forest", h = c(1, 6, 12, 24),
         MAE = map2_dbl(rf_pred, c(1, 6, 12, 24), \(p, h) mean(abs(p - truth_te[, h])))))
by_h |> filter(h %in% c(1, 6, 12, 24)) |>
  pivot_wider(names_from = h, values_from = MAE, names_prefix = "h")

ggplot(by_h, aes(h, MAE, colour = model)) + geom_line() + geom_point()

cat("\nDone: every slide's code ran to the end.\n")

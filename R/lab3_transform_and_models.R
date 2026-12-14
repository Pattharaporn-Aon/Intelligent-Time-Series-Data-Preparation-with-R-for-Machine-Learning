# =============================================================================
# Lab 3 (take-home): Transform, Scale and Compare Models   (Modules 9–10)
# งานต่อยอดหลังอบรม: แปลงข้อมูล และเปรียบเทียบแบบจำลอง
#
# Input : outputs/lab2_train.rds, outputs/lab2_test.rds,
#         outputs/lab2_clean_hourly.rds   (run Labs 1–2 first)
# Output: outputs/lab3_model_comparison.csv
# =============================================================================

library(tidyverse)
library(lubridate)
library(forecast)
library(recipes)
library(ranger)
source("R/functions.R")

train <- readRDS("outputs/lab2_train.rds")
test  <- readRDS("outputs/lab2_test.rds")
hourly <- readRDS("outputs/lab2_clean_hourly.rds")

# -----------------------------------------------------------------------------
# Module 9  Transform & scale
# -----------------------------------------------------------------------------

# 9.1 A preprocessing recipe learned on train, applied to both sets
rec <- recipe(temp_fill ~ ., data = train) |>
  update_role(time, new_role = "id") |>
  # rainfall, if you have it: step_log(rain, offset = 1)
  step_YeoJohnson(vpd_diff) |>
  step_normalize(all_numeric_predictors()) |>
  prep(training = train)

train_p <- bake(rec, new_data = train)
test_p  <- bake(rec, new_data = test)
tidy(rec, number = 2)   # the means and sds it learned

# 9.2 Classical models need one continuous series.
#     Use the last 8 weeks before the split (no long gaps there).
split_time <- max(train$time)
y_hist <- hourly |>
  filter(time <= split_time, time > split_time - days(56)) |>
  pull(temp_fill)
stopifnot(!anyNA(y_hist))
y_tr <- ts(y_hist, frequency = 24)

y_future <- hourly |> filter(time > split_time) |> slice_head(n = 24)
# the test series must start where the training series ends
y_te <- ts(y_future$temp_fill, frequency = 24, start = tsp(y_tr)[2] + 1 / 24)

lambda <- BoxCox.lambda(y_tr, method = "guerrero")
lambda
nsdiffs(BoxCox(y_tr, lambda))   # seasonal differences needed (lag 24)
ndiffs(BoxCox(y_tr, lambda))    # ordinary differences needed

# -----------------------------------------------------------------------------
# Module 10  Choosing a model: 24-hour-ahead forecasts
# -----------------------------------------------------------------------------

fc_snaive <- snaive(y_tr, h = 24)
fc_ets    <- forecast(ets(y_tr), h = 24)
fit_arima <- auto.arima(y_tr, lambda = lambda, biasadj = TRUE)
fc_arima  <- forecast(fit_arima, h = 24)

# Dynamic harmonic regression with a weather input.
# NOTE: future rh is taken from the test data here for teaching only.
# In real use it must come from a weather forecast (otherwise it is leakage).
rh_hist <- hourly |>
  filter(time <= split_time, time > split_time - days(56)) |> pull(rh)
y_ms <- msts(y_hist, seasonal.periods = c(24, 24 * 7))
X_tr <- cbind(fourier(y_ms, K = c(4, 2)), rh = rh_hist)
fit_dhr <- auto.arima(y_ms, xreg = X_tr, seasonal = FALSE)
X_te <- cbind(fourier(y_ms, K = c(4, 2), h = 24), rh = y_future$rh)
fc_dhr <- forecast(fit_dhr, xreg = X_te)

# Random forest on lag features (one-hour-ahead, whole test set)
feats <- c("temp_fill_l1", "temp_fill_l24", "temp_ma24",
           "rh_l1", "vpd_l1", "hr_sin", "hr_cos")
fit_rf <- ranger(
  x = train[feats], y = train$temp_fill,
  num.trees = 500, importance = "permutation", seed = 2569)
pred_rf <- predict(fit_rf, data = test[feats])$predictions
sort(fit_rf$variable.importance, decreasing = TRUE)

# -----------------------------------------------------------------------------
# Evaluate fairly
# -----------------------------------------------------------------------------
# MASE: error relative to the in-sample seasonal naive (lag 24) error
scale_snaive <- mean(abs(diff(y_hist, lag = 24)))
acc <- function(pred, truth, name, horizon = "24 h ahead") {
  tibble(model = name, horizon = horizon,
         MAE  = mae(pred, truth),
         RMSE = rmse(pred, truth),
         MASE = mae(pred, truth) / scale_snaive)
}
truth24 <- y_future$temp_fill
comparison <- bind_rows(
  acc(as.numeric(fc_snaive$mean), truth24, "Seasonal naive"),
  acc(as.numeric(fc_ets$mean),    truth24, "ETS"),
  acc(as.numeric(fc_arima$mean),  truth24, "ARIMA (Box-Cox)"),
  acc(as.numeric(fc_dhr$mean),    truth24, "Fourier + ARIMA + rh"),
  acc(pred_rf, test$temp_fill, "Random forest", "1 h ahead")
)
# accuracy() from forecast gives the same MAE/RMSE when the test ts is aligned:
accuracy(fc_arima, y_te)
comparison
write_csv(comparison, "outputs/lab3_model_comparison.csv")
# ข้อสังเกต: Random forest ทำนาย 1 ชั่วโมงข้างหน้า ส่วนแบบอื่นพยากรณ์ 24 ชั่วโมง
# จึงเทียบกันตรง ๆ ไม่ได้ ให้ลองเขียน recursive forecast 24 ชั่วโมงสำหรับ RF เป็นแบบฝึกหัด

# Residual diagnostics
checkresiduals(fit_arima)
res <- test$temp_fill - pred_rf
acf(res, lag.max = 48, na.action = na.pass)
tibble(hour = test$hour, err = abs(res)) |>
  group_by(hour) |> summarise(mae = mean(err))

# Plot the 24-hour forecasts against the truth
autoplot(y_te, series = "Observed") +
  autolayer(fc_snaive$mean, series = "Seasonal naive") +
  autolayer(fc_arima$mean,  series = "ARIMA") +
  autolayer(fc_dhr$mean,    series = "Fourier + ARIMA") +
  labs(x = "day (frequency 24)", y = "°C", colour = NULL)

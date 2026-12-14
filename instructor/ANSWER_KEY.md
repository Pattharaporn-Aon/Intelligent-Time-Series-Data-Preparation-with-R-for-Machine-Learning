# Instructor answer key  |  เฉลยปัญหาที่ใส่ไว้ในข้อมูล

> โฟลเดอร์ `instructor/` อยู่ใน `.gitignore` แล้ว จะไม่ถูกอัปโหลดขึ้น GitHub ถ้าใช้ `git add .`
> เก็บไว้ใช้เองหรือแชร์เฉพาะผู้ช่วยสอน

## `orchard_hourly.csv`

| Problem | Where | Expected detection |
|---|---|---|
| Missing-value codes | 60 cells: blank, `NA`, `-999`, `#N/A` across all four variables | `read_csv(na = ...)` |
| Mixed date format | 10–11 Feb 2026 written as `dd/mm/YYYY HH:MM` | `parse_date_time(orders = c("Ymd HMS", "dmY HM"))` |
| Clock drift | 14 readings at hh:59 or hh:01 | `table(minute(time))`, fix with `round_date()` |
| Exact duplicates | 12 rows re-sent | `count(time) |> filter(n > 1)` |
| Conflicting duplicates | 4 rows, same time, temperature differs by 0.5–0.6 °C | `n_distinct()` check |
| Out-of-order rows | one block of 10 rows uploaded late | `arrange(time)` |
| Gap 2 h | 2026-03-04 05:00–06:00 | `count_gaps()` |
| Gap 10 h | 2026-03-09 10:00–19:00 | `count_gaps()`, seasonal imputation |
| Gap 40 h | 2026-03-14 18:00 – 2026-03-16 09:00 | stays NA with `maxgap = 24` |
| Gap 6 h | 2026-05-12 13:00–18:00 | seasonal imputation |
| Short gaps | 22 random gaps of 1–2 h | linear interpolation |
| Temperature spikes | +9.4 °C 2026-02-17 13:00; +8.7 °C 2026-03-28 15:00; +10.1 °C 2026-05-08 12:00 | rate of change, Hampel, `tsoutliers()` |
| Temperature drops | −8.2 °C 2026-01-23 21:00; −7.9 °C 2026-04-11 03:00 | same as spikes |
| Impossible RH | 103.5 % 2026-02-02 05:00; 101.2 % 2026-04-02 04:00; −2.0 % 2026-05-30 02:00 | limits table |
| Temperature flatline | 8 h from 2026-04-22 01:00 | `consecutive_id()` run ≥ 6 |
| Soil flatline | 30 h from 2026-02-24 10:00 | `consecutive_id()` run ≥ 6 |
| Soil level shift | +4 % from 2026-05-20 09:00 (sensor replaced) | visual audit; keep and note, or add a step indicator |

Note: the limits table (temp 5–45 °C) does **not** catch the spikes, which stay inside 45 °C. This is intentional: it shows why statistical layers are needed.

Checked with the lab scripts: 14 temperature values flagged in total (Hampel + STL + flatline); hottest hour is 14:00.

## Group files

| File | Problem | Solution |
|---|---|---|
| group1 (station B) | Times recorded in UTC; daily maximum appears near 07:00 | parse with `tz = "UTC"`, then `with_tz(time, "Asia/Bangkok")`; ~30 rows missing |
| group2 (station C) | `dd/mm/BBBB` Buddhist year + separate `hour` | `dmy()` after subtracting 543 from the year, then `+ hours(hour)`; ~25 rows missing |
| group3 (station D) | 8 temperature spikes/drops (±7–11 °C), 5 RH values > 100 %, three temperature flatlines (12, 20, 9 h), RH flatline (31 h), soil level shift −6 % from row 901 | four-layer detection; level shift: flag, do not delete |
| group4 (station E) | 5-minute data with ±40 s jitter, ~8 % random dropouts, 10 dropout blocks of 30 min – 4 h, rainfall | `round_date(time, "5 mins")`, then aggregate to hourly: mean for temp/rh, **sum** for rain, `n_obs` rule |

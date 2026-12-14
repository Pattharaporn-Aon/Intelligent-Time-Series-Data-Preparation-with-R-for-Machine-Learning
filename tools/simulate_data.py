"""
Simulate the workshop datasets.

The data are SIMULATED. They imitate hourly microclimate sensors in a durian
orchard in Chanthaburi (dry season Nov-Apr, rainy season May-Oct) and contain
deliberately injected quality problems that match the workshop slides.

Run from the repository root:  python tools/simulate_data.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(2569)
OUT = Path("data")
(OUT / "group").mkdir(parents=True, exist_ok=True)


def es(t):
    """Saturation vapour pressure (kPa), Tetens."""
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def ar1(n, phi, sd, rng):
    e = rng.normal(0, sd, n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def climate(times, rng, temp_shift=0.0, rh_shift=0.0):
    """Clean hourly temp, rh, vpd, soil for the given timestamps."""
    n = len(times)
    doy = times.dayofyear.values + times.hour.values / 24
    hour = times.hour.values + times.minute.values / 60
    rainy = (times.month.values >= 5).astype(float)
    # seasonal mean temperature: warms toward April, slightly cooler in rainy season
    t_mean = 26.5 + 3.2 * np.sin(np.pi * np.clip(doy - 1, 0, 150) / 150) - 0.8 * rainy + temp_shift
    amp = 5.0 - 1.5 * rainy
    t = t_mean + amp * np.cos(2 * np.pi * (hour - 14) / 24) + ar1(n, 0.85, 0.35, rng)
    rh_mean = 72 - 3 * np.sin(np.pi * np.clip(doy - 1, 0, 120) / 120) + 11 * rainy + rh_shift
    rh = rh_mean - 2.6 * (t - t_mean) + ar1(n, 0.8, 1.5, rng)
    rh = np.clip(rh, 35, 99)
    vpd = es(t) * (1 - rh / 100) + rng.normal(0, 0.02, n)
    vpd = np.clip(vpd, 0, None)
    # soil volumetric water content (%): dry-down, irrigation every 3 days (dry season), rain events
    soil = np.zeros(n)
    s = 33.0
    for i, ts in enumerate(times):
        if ts.month < 5:
            s -= 0.11
            if ts.dayofyear % 3 == 0 and ts.hour == 6 and ts.minute == 0:
                s += 7.0
        else:
            s -= 0.05
            if ts.minute == 0 and rng.random() < 0.012:
                s += rng.uniform(2, 6)
        s = min(max(s, 16), 44)
        soil[i] = s
    soil = soil + rng.normal(0, 0.15, n)
    return t, rh, vpd, soil


def climate_full(times, rng):
    """Hourly weather for a full year cycle with rain and solar radiation.

    Dry season Nov-Apr, rainy season May-Oct (eastern Thailand).
    Rain cools the air, raises humidity and lowers VPD for several hours,
    which gives the series non-linear, event-driven behaviour.
    """
    n = len(times)
    doy = times.dayofyear.values + times.hour.values / 24
    hour = times.hour.values
    month = times.month.values
    rainy = ((month >= 5) & (month <= 10)).astype(float)

    # rain: events start mostly in the afternoon of the rainy season
    rain = np.zeros(n)
    i = 0
    while i < n:
        p = 0.003 + rainy[i] * (0.05 if 13 <= hour[i] <= 18 else 0.012)
        if rng.random() < p:
            L = int(rng.integers(1, 5))
            rain[i:i + L] += rng.gamma(0.9, 5.0, min(L, n - i))
            i += L
        else:
            i += 1
    # "rain memory": decays over about 4 hours
    wet = np.zeros(n)
    for j in range(1, n):
        wet[j] = 0.75 * wet[j - 1] + min(rain[j], 30) / 10

    # solar radiation (W/m2): clear-sky arc x daily cloudiness x rain
    arc = np.clip(np.sin(np.pi * (hour + 0.5 - 6) / 12), 0, None)
    day_idx = (times.normalize() - times.normalize()[0]).days.values
    cloud_day = np.clip(rng.normal(0.85 - 0.25, 0.12, day_idx.max() + 1), 0.25, 1.0)
    cloud_dry = np.clip(rng.normal(0.85, 0.08, day_idx.max() + 1), 0.4, 1.0)
    cloud = np.where(rainy == 1, cloud_day[day_idx], cloud_dry[day_idx])
    solar = 1000 * arc * cloud * np.exp(-0.6 * wet) * (1 + rng.normal(0, 0.05, n))
    solar = np.clip(solar, 0, 1150)

    t_mean = 27.8 + 1.8 * np.cos(2 * np.pi * (doy - 105) / 365.25) - 0.8 * rainy
    amp = 4.0 + 2.0 * cloud
    t = t_mean + amp * np.cos(2 * np.pi * (hour - 14) / 24) - 1.8 * np.tanh(wet) \
        + ar1(n, 0.85, 0.30, rng)
    rh_mean = 72 + 10 * rainy - 4 * np.cos(2 * np.pi * (doy - 105) / 365.25)
    rh = rh_mean - 2.6 * (t - t_mean) + 14 * np.tanh(wet) + ar1(n, 0.8, 1.5, rng)
    rh = np.clip(rh, 35, 99.5)
    vpd = np.clip(es(t) * (1 - rh / 100) + rng.normal(0, 0.02, n), 0, None)

    # soil water (%): drainage + evapotranspiration, irrigation in dry season, rain
    soil = np.zeros(n)
    s = 30.0
    for j in range(n):
        s -= 0.06 + 0.00018 * solar[j]
        if rainy[j] == 0 and times[j].dayofyear % 3 == 0 and hour[j] == 6:
            s += 7.5
        s += 0.6 * rain[j]
        s = min(max(s, 15), 45)
        soil[j] = s
    soil = soil + rng.normal(0, 0.15, n)
    return t, rh, vpd, soil, rain, solar


def fmt(df, cols_round):
    for c, d in cols_round.items():
        df[c] = df[c].round(d)
    return df


# ---------------------------------------------------------------- main file
times = pd.date_range("2024-01-01 00:00", "2026-06-30 23:00", freq="h")
temp, rh, vpd, soil, rain, solar = climate_full(times, RNG)
df = pd.DataFrame({"time": times, "temp": temp, "rh": rh, "vpd": vpd, "soil": soil,
                   "rain": rain, "solar": solar})
df = fmt(df, {"temp": 2, "rh": 1, "vpd": 3, "soil": 1, "rain": 1, "solar": 0})

def idx(ts):
    return df.index[df["time"] == pd.Timestamp(ts)][0]

# anomalies (values) ---------------------------------------------------------
for ts, d in [("2024-09-03 14:00", 9.1), ("2025-03-12 13:00", 8.8), ("2026-02-17 13:00", 9.4), ("2026-03-28 15:00", 8.7), ("2026-05-08 12:00", 10.1)]:
    df.loc[idx(ts), "temp"] += d                                   # spikes
for ts, d in [("2026-01-23 21:00", -8.2), ("2026-04-11 03:00", -7.9)]:
    df.loc[idx(ts), "temp"] += d                                   # drops
for ts, v in [("2026-02-02 05:00", 103.5), ("2026-04-02 04:00", 101.2), ("2026-05-30 02:00", -2.0)]:
    df.loc[idx(ts), "rh"] = v                                      # impossible RH
i0 = idx("2026-04-22 01:00")
df.loc[i0:i0 + 7, "temp"] = df.loc[i0, "temp"]                     # 8-hour temperature flatline
i0 = idx("2026-02-24 10:00")
df.loc[i0:i0 + 29, "soil"] = df.loc[i0, "soil"]                    # 30-hour soil flatline
i0 = idx("2026-05-20 09:00")
df.loc[i0:, "soil"] = df.loc[i0:, "soil"] + 4.0                     # level shift: soil sensor replaced

# missing values coded in different ways ----------------------------------------
df = df.astype({"temp": object, "rh": object, "vpd": object, "soil": object})
df["solar"] = df["solar"].astype(int)
protect_na = set(range(idx("2026-04-21 22:00"), idx("2026-04-22 11:00") + 1)) | \
    set(range(idx("2026-02-24 08:00"), idx("2026-02-25 18:00") + 1))
cand = RNG.choice([i for i in range(len(df)) if i not in protect_na], 150, replace=False)
for k, i in enumerate(cand):
    col = ["temp", "rh", "vpd", "soil"][k % 4]
    df.at[i, col] = ["", "NA", "-999", "#N/A"][k % 4]

# rows removed (gaps) -------------------------------------------------------------
drop = []
def span(a, b):
    return list(range(idx(a), idx(b) + 1))
drop += span("2026-03-04 05:00", "2026-03-04 06:00")     # 2 h
drop += span("2026-03-09 10:00", "2026-03-09 19:00")     # 10 h
drop += span("2026-03-14 18:00", "2026-03-16 09:00")     # 40 h
drop += span("2026-05-12 13:00", "2026-05-12 18:00")     # 6 h
drop += span("2024-08-12 09:00", "2024-08-12 11:00")     # 3 h
drop += span("2025-02-03 20:00", "2025-02-05 01:00")     # 30 h (power cut)
drop += span("2025-10-08 04:00", "2025-10-08 15:00")     # 12 h
protect = set(span("2026-04-21 22:00", "2026-04-22 11:00")) | set(span("2026-02-24 08:00", "2026-02-25 18:00"))
pool = np.array([i for i in range(48, len(df) - 50) if i not in protect and i + 1 not in protect])
singles = RNG.choice(pool, 60, replace=False)
for s in singles:
    drop += [s] if RNG.random() < 0.7 else [s, s + 1]
df = df.drop(index=sorted(set(drop))).reset_index(drop=True)

# timestamps as text, with problems --------------------------------------------------
df["time_txt"] = df["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
# clock drift: a few readings 1 minute early or late
for i in RNG.choice(len(df), 30, replace=False):
    shift = pd.Timedelta(minutes=int(RNG.choice([-1, 1])))
    df.at[i, "time_txt"] = (df.at[i, "time"] + shift).strftime("%Y-%m-%d %H:%M:%S")
# firmware period that wrote dd/mm/YYYY HH:MM
m = (df["time"] >= "2026-02-10 00:00") & (df["time"] <= "2026-02-11 23:00")
df.loc[m, "time_txt"] = df.loc[m, "time"].dt.strftime("%d/%m/%Y %H:%M")

out = df[["time_txt", "temp", "rh", "vpd", "soil", "rain", "solar"]].rename(columns={"time_txt": "time"})
# duplicates: exact re-sends and conflicting re-sends
dups = out.iloc[RNG.choice(len(out), 25, replace=False)]
conf = out.iloc[RNG.choice(len(out), 4, replace=False)].copy()
for j in conf.index:
    v = conf.at[j, "temp"]
    try:
        conf.at[j, "temp"] = round(float(v) + RNG.choice([-0.6, 0.5]), 2)
    except ValueError:
        pass
out = pd.concat([out, dups, conf])
# logger upload order: mostly chronological with a few out-of-order blocks
out = out.sort_index(kind="stable").reset_index(drop=True)
blk = out.iloc[12000:12010].copy()
rest = out.drop(index=range(12000, 12010))
out = pd.concat([rest.iloc[:12300], blk, rest.iloc[12300:]]).reset_index(drop=True)
out.to_csv(OUT / "orchard_hourly.csv", index=False)

# ---------------------------------------------------------------- 5-minute sample
t5 = pd.date_range("2026-05-01 00:00", "2026-05-07 23:55", freq="5min")
rng5 = np.random.default_rng(7)
tt, rr, _, _ = climate(t5, rng5)
rain = np.zeros(len(t5))
for start in rng5.choice(len(t5) - 30, 7, replace=False):
    L = int(rng5.integers(4, 24))
    rain[start:start + L] = rng5.gamma(0.8, 1.2, L)
d5 = pd.DataFrame({"time": t5.strftime("%Y-%m-%d %H:%M:%S"), "temp": tt.round(2), "rh": rr.round(1), "rain": rain.round(1)})
# an hour with only six readings (should become NA after aggregation) and a few dropped readings
drop5 = list(range(12 * 30 + 2, 12 * 30 + 8)) + list(rng5.choice(len(d5), 40, replace=False))
d5 = d5.drop(index=sorted(set(drop5)))
d5.to_csv(OUT / "orchard_5min_sample.csv", index=False)

# ---------------------------------------------------------------- group datasets
tg = pd.date_range("2026-03-01 00:00", "2026-04-26 23:00", freq="h")

# group 1: logger clock in UTC
g = np.random.default_rng(11)
t, r, v, s = climate(tg, g, temp_shift=0.4)
utc = tg - pd.Timedelta(hours=7)
g1 = pd.DataFrame({"time": utc.strftime("%Y-%m-%d %H:%M:%S"), "temp": t.round(2), "rh": r.round(1), "vpd": v.round(3), "soil": s.round(1)})
g1 = g1.drop(index=g.choice(len(g1), 30, replace=False))
g1.to_csv(OUT / "group" / "group1_station_B_utc.csv", index=False)

# group 2: Thai date column in Buddhist year (dd/mm/BBBB) and a separate hour column
g = np.random.default_rng(12)
t, r, v, s = climate(tg, g, temp_shift=-0.3, rh_shift=3)
g2 = pd.DataFrame({
    "date": [f"{x.day:02d}/{x.month:02d}/{x.year + 543}" for x in tg],
    "hour": tg.hour,
    "temp": t.round(2), "rh": r.round(1), "vpd": v.round(3), "soil": s.round(1)})
g2 = g2.drop(index=g.choice(len(g2), 25, replace=False))
g2.to_csv(OUT / "group" / "group2_station_C_thai_date.csv", index=False)

# group 3: sensor faults (flatlines, level shift, spikes, impossible values)
g = np.random.default_rng(13)
t, r, v, s = climate(tg, g)
g3 = pd.DataFrame({"time": tg.strftime("%Y-%m-%d %H:%M:%S"), "temp": t.round(2), "rh": r.round(1), "vpd": v.round(3), "soil": s.round(1)})
for i in g.choice(len(g3), 8, replace=False):
    g3.at[i, "temp"] = round(g3.at[i, "temp"] + g.choice([-1, 1]) * g.uniform(7, 11), 2)
for i in g.choice(len(g3), 5, replace=False):
    g3.at[i, "rh"] = round(g.uniform(100.5, 108), 1)
for a, L in [(300, 12), (700, 20), (1100, 9)]:
    g3.loc[a:a + L - 1, "temp"] = g3.at[a, "temp"]
g3.loc[900:, "soil"] = (g3.loc[900:, "soil"] - 6).round(1)
g3.loc[1200:1230, "rh"] = g3.at[1200, "rh"]
g3.to_csv(OUT / "group" / "group3_station_D_sensor_faults.csv", index=False)

# group 4: 5-minute, irregular, many short gaps, with rainfall
g = np.random.default_rng(14)
t4 = pd.date_range("2026-04-20 00:00", "2026-05-10 23:55", freq="5min")
t, r, _, _ = climate(t4, g)
jit = pd.to_timedelta(g.integers(-40, 41, len(t4)), unit="s")
rain = np.zeros(len(t4))
for start in g.choice(len(t4) - 40, 14, replace=False):
    L = int(g.integers(4, 36))
    rain[start:start + L] = g.gamma(0.7, 1.4, L)
g4 = pd.DataFrame({"time": (t4 + jit).strftime("%Y-%m-%d %H:%M:%S"), "temp": t.round(2), "rh": r.round(1), "rain": rain.round(1)})
keep = g.random(len(g4)) > 0.08
for a in g.choice(len(g4) - 60, 10, replace=False):
    keep[a:a + int(g.integers(6, 48))] = False
g4 = g4[keep]
g4.to_csv(OUT / "group" / "group4_station_E_5min_irregular.csv", index=False)

print("written:", [p.name for p in sorted(OUT.rglob("*.csv"))])

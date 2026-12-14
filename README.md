# Intelligent Time-Series Data Preparation with R for Machine Learning

**การเตรียมข้อมูลอนุกรมเวลาด้วย R สำหรับการเรียนรู้ของเครื่อง**

Workshop materials · Department of Mathematics, Faculty of Science, Burapha University
Thursday 17 December 2026, 13:00–16:30, Room MA106
Instructor: Assoc. Prof. Dr. Pattharaporn Thongnim (pattharaporn@buu.ac.th) ผู้ช่วยวิจัยและทีมงาน

---

## About  |  เกี่ยวกับ

เวิร์กช็อปนี้สำหรับนิสิตที่ใช้ R และต้องการเตรียมข้อมูลอนุกรมเวลาจากเซนเซอร์ให้เป็นระบบ
ตั้งแต่ข้อมูลดิบจนได้ชุดข้อมูลที่พร้อมใช้กับแบบจำลองการเรียนรู้ของเครื่อง โดยไม่เกิด data leakage

The workshop follows an eight-step pipeline:

| Step | Module | Script |
|---|---|---|
| 1 Import & parse time | 2 | `R/lab1_import_audit_regularise.R` |
| 2 Audit data quality | 3 | `R/lab1_import_audit_regularise.R` |
| 3 Regularise the time index | 4 | `R/lab1_import_audit_regularise.R` |
| 4 Impute missing values | 5 | `R/lab2_repair_engineer_split.R` |
| 5 Detect & treat outliers | 6 | `R/lab2_repair_engineer_split.R` |
| 6 Engineer features | 7 | `R/lab2_repair_engineer_split.R` |
| 7 Split without leaking | 8 | `R/lab2_repair_engineer_split.R` |
| 8 Transform & scale | 9 | `R/lab3_transform_and_models.R` |
| Choosing a model: baseline, random forest, LSTM, TCN | 10 | `R/lab3_transform_and_models.R` |

## Repository structure  |  โครงสร้าง

```
.
├── README.md
├── time-series-workshop.Rproj     # open this in RStudio
├── R/
│   ├── 00_setup.R                  # install and check packages (run once)
│   ├── functions.R                 # audit_ts(), es(), rmse(), mae(), mask_blocks()
│   ├── workshop_full_walkthrough.R # every module in one script, with 25 plots
│   ├── lab1_import_audit_regularise.R
│   ├── lab2_repair_engineer_split.R
│   └── lab3_transform_and_models.R # take-home: VPD forecasts with RF, LSTM, TCN (torch)
├── data/
│   ├── README.md                   # data dictionary (คำอธิบายตัวแปร)
│   ├── orchard_hourly.csv          # main workshop file
│   ├── orchard_5min_sample.csv     # five-minute sample with rainfall
│   └── group/                      # four datasets for group work + README
├── slides/                         # lecture slides (PPTX and PDF)
├── tools/simulate_data.py          # how the simulated data were generated
└── outputs/                        # created by the scripts (not tracked)
```

## Getting started  |  เริ่มต้นใช้งาน

1. Install **R ≥ 4.1** and **RStudio** (or Positron).
2. Download this repository: green **Code** button → **Download ZIP**, or
   ```bash
   git clone https://github.com/Pattharaporn-Aon/<repository-name>.git
   ```
3. Open `time-series-workshop.Rproj`. The working directory is then the repository root, which the scripts expect.
4. Run `R/00_setup.R` once to install the packages.
5. Run the labs in order: Lab 1 → Lab 2 → Lab 3. Each lab saves its result in `outputs/` for the next one.
   Or run `R/workshop_full_walkthrough.R`, which goes through Modules 1–10 in one file and saves every plot in `outputs/figures/`.

Packages: `tidyverse`, `lubridate`, `tsibble`, `imputeTS`, `slider`, `forecast`, `rsample`, `recipes`, `ranger`, `torch` (`dplyr ≥ 1.1.0`).
`torch` downloads its LibTorch backend once with `torch::install_torch()` (no Python needed). LSTM and TCN training takes a few minutes on a laptop CPU.

## Data  |  ข้อมูล

All data in `data/` are **simulated** to resemble hourly microclimate sensors in a durian orchard in Chanthaburi, Thailand,
with data-quality problems added on purpose for teaching. They are not real measurements.
See [`data/README.md`](data/README.md) for every variable, its unit and meaning.

ข้อมูลทั้งหมดเป็นข้อมูลจำลอง สร้างให้คล้ายข้อมูลเซนเซอร์ในสวนทุเรียน จังหวัดจันทบุรี และใส่ปัญหาคุณภาพข้อมูลไว้เพื่อการฝึก
ไม่ใช่ค่าวัดจริง

| Variable | Meaning | Unit |
|---|---|---|
| `time` | timestamp, Asia/Bangkok (UTC+7) | — |
| `temp` | air temperature | °C |
| `rh` | relative humidity | % |
| `vpd` | vapour pressure deficit | kPa |
| `soil` | volumetric soil water content | % |
| `rain` | rainfall in the hour | mm |
| `solar` | global solar radiation | W/m² |

Hourly, January 2024 – June 2026 (about 21,700 rows). Module 10 forecasts **VPD for the next 24 hours**.

## Labs  |  ปฏิบัติการ

| Lab | When | You will produce |
|---|---|---|
| Lab 1: Import, Audit, Regularise | 13:40–14:30 | quality report, audit plot, regular hourly tsibble |
| Lab 2: Repair, Engineer, Split | 14:45–15:35 | imputation comparison, outlier decisions, train/test sets |
| Lab 3: Forecast VPD 24 h ahead (take-home) | after the workshop | seasonal naive vs random forest vs LSTM vs TCN, error by horizon |
| Group work | 16:00–16:30 | see [`data/group/README.md`](data/group/README.md) |

## Further reading  |  อ่านเพิ่ม

- atspR R package, *SoftwareX* (2026). https://doi.org/10.1016/j.softx.2026.102777
- Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed.). https://otexts.com/fpp3/
- Moritz, S., & Bartz-Beielstein, T. (2017). imputeTS: Time Series Missing Value Imputation in R. *The R Journal*, 9(1), 207–218.

## Evaluation  |  แบบประเมิน

Please complete the workshop evaluation form (QR code on the last slide):
https://docs.google.com/forms/d/e/1FAIpQLSd1EydYlNjabxzygVXHkznu83Xy8akv37X3I3ECCjNldTiC7g/viewform

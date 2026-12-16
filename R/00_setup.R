ํ# =============================================================================
# 00_setup.R  —  run once before the workshop
# ติดตั้งแพ็กเกจทั้งหมดที่ใช้ในอบรม (รันครั้งเดียว)
# =============================================================================

pkgs <- c("tidyverse", "lubridate", "tsibble", "imputeTS", "slider",
          "forecast", "rsample", "recipes", "ranger", "torch")

missing <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(missing) > 0) install.packages(missing)

# check versions: dplyr >= 1.1.0 is needed for consecutive_id()
invisible(lapply(pkgs, library, character.only = TRUE))

# torch needs its LibTorch backend downloaded once (about 200–300 MB):
if (!torch::torch_is_installed()) torch::install_torch()
stopifnot(packageVersion("dplyr") >= "1.1.0")
cat("All packages loaded. R version:", R.version.string, "\n")

# =============================================================================
# 01_install_and_test_torch.R
# ติดตั้งและทดสอบ torch สำหรับ LSTM / TCN (Module 10)
# รันครั้งเดียวก่อนวันอบรม ใช้เวลาประมาณ 5–15 นาที ขึ้นกับความเร็วอินเทอร์เน็ต
# ไม่ต้องติดตั้ง Python
# =============================================================================

# ---- ขั้นที่ 1: ติดตั้งแพ็กเกจ torch -----------------------------------------
if (!requireNamespace("torch", quietly = TRUE)) {
  install.packages("torch")
}

# ---- ขั้นที่ 2: ดาวน์โหลด LibTorch (ประมาณ 200–300 MB, ทำครั้งเดียว) ---------
options(timeout = 1200)            # เผื่อเน็ตช้า ไม่ให้ดาวน์โหลดหมดเวลา
library(torch)
if (!torch_is_installed()) {
  install_torch()
}

# ---- ขั้นที่ 3: ทดสอบว่า torch ทำงาน ---------------------------------------
x <- torch_randn(2, 3)
print(x)                           # ควรเห็นตารางตัวเลข 2 x 3
cat("torch works. CUDA (GPU) available:", cuda_is_available(), "\n")

# ---- ขั้นที่ 4: ทดสอบ LSTM เล็ก ๆ และจับเวลา --------------------------------
# ข้อมูลปลอม: 512 หน้าต่าง, ยาว 72 ชั่วโมง, 8 ตัวแปร -> พยากรณ์ 24 ค่า
torch_manual_seed(1)
xb <- torch_randn(512, 72, 8)
yb <- torch_randn(512, 24)

net <- nn_module(
  initialize = function() {
    self$lstm <- nn_lstm(input_size = 8, hidden_size = 64, batch_first = TRUE)
    self$head <- nn_linear(64, 24)
  },
  forward = function(x) {
    out <- self$lstm(x)[[1]]
    self$head(out[, out$size(2), ])
  }
)
model <- net()
opt <- optim_adam(model$parameters, lr = 1e-3)

t0 <- Sys.time()
for (i in 1:20) {
  opt$zero_grad()
  loss <- nnf_mse_loss(model(xb), yb)
  loss$backward()
  opt$step()
}
sec <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat(sprintf("20 training steps took %.1f seconds. Final loss %.3f\n", sec, loss$item()))
cat("If this took under ~30 seconds, Module 10 will train in a few minutes.\n")

# ---- ขั้นที่ 5: รัน LSTM / TCN จริงในเวิร์กช็อป -------------------------------
# เปิด time-series-workshop.Rproj แล้วรันอย่างใดอย่างหนึ่ง:
#   source("R/workshop_full_walkthrough.R")      # ทุกโมดูล 1–10
#   หรือ Lab 1 -> Lab 2 -> source("R/lab3_transform_and_models.R")
# เครื่องช้า: ลดรอบฝึก โดยแก้ train_net(..., epochs = 10)

# ---- ถ้าติดตั้งไม่ผ่าน -----------------------------------------------------------
# 1) ดาวน์โหลดค้าง/หมดเวลา: รันใหม่ หรือใช้เน็ตที่เร็วกว่า
#    แล้วสั่ง  torch::install_torch(reinstall = TRUE)
# 2) Windows แจ้ง error เกี่ยวกับ DLL / "lantern":
#    ติดตั้ง Microsoft Visual C++ Redistributable (x64) ล่าสุด แล้วเปิด RStudio ใหม่
# 3) ติดตั้งไม่ได้จริง ๆ: ยังเรียน Module 1–9 และ Random Forest ได้ครบ
#    ขาดเฉพาะ LSTM / TCN

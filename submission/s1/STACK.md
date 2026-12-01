# S1 Stack & Baseline Profile Analysis

## 1. Môi trường thực thi (`results/env.json`)

- **Nền tảng:** Google Colab (Linux `6.6.159+`, `x86_64`, `2 vCPU`).
- **GPU:** NVIDIA **Tesla T4** (15,360 MiB VRAM, kiến trúc Turing — compute capability `7.5`).
- **Software stack:** Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`, PyTorch `2.14.1+cu130`.

## 2. Đường đi của dữ liệu (Data & Compute Stack)

1. **Storage / RAM:** Tập `data/cifar10k.npz` (34.0 MB) được nạp vào RAM dưới dạng mảng `uint8`.
2. **CPU Preprocessing (`DataLoader`):** Ở baseline (`NUM_WORKERS=0`, `BATCH_SIZE=16`), main thread CPU chuyển từng ảnh sang `PIL.Image`, resize lên `64×64` (`Image.BILINEAR`), rồi chạy `ToTensor()` và `Normalize()`.
3. **Host-to-Device (PCIe):** Tensor `float32` được copy từ CPU RAM sang GPU VRAM qua `x.to(device)`.
4. **GPU Execution:** PyTorch gọi CUDA kernels / cuDNN cho forward, backward và `SGD.step()`.

## 3. Phân tích Profile Baseline (`profile_baseline_summary.json`)

- **Mất cân bằng CPU vs GPU:** `Self CPU time total = 1.074s` cao hơn gấp đôi `Self CUDA time total = 460.049ms`. GPU thường xuyên phải chờ CPU chuẩn bị xong batch tiếp theo.
- **Phân rã thời gian mỗi step (median):**
  - `waiting for data`: **5.7 ms** (~25% thời gian step) — do `num_workers=0` và `PIL.resize` tuần tự trên CPU.
  - `move + compute`: **16.9 ms** (~75% thời gian step) — bao gồm copy dữ liệu và thực thi 625 batch nhỏ (`batch_size=16`), gây overhead launch kernel lớn.
- **Các CUDA kernel tốn thời gian nhất:**
  - `aten::convolution_backward`: **47.82%** (`220.003 ms`)
  - `aten::cudnn_convolution`: **26.11%** (`120.117 ms`)
  - `Optimizer.step#SGD.step`: **15.73%** (`72.389 ms`)
  - `volta_sgemm_64x64_nt`: **10.39%** (`47.784 ms`) — đang chạy phép nhân ma trận FP32 thuần, chưa tận dụng Tensor Core FP16 của Tesla T4.

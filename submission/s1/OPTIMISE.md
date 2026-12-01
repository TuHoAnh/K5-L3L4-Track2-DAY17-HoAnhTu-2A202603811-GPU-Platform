# S1 Optimisation Log & Analysis

## 1. Tổng hợp kết quả đo (`python run.py s1 report`)

| Tag           | Thay đổi chính                                              |    Train (img/s) | Epoch (s) |     Infer (img/s) | p50 (ms) | p95 (ms) | Cold (s) | Agreement |
| ------------- | ----------------------------------------------------------- | ---------------: | --------: | ----------------: | -------: | -------: | -------: | --------: |
| `baseline`    | `bs=16`, `workers=0`, PIL CPU, FP32                         |      854 (1.00×) |      11.7 |      1940 (1.00×) |     3.28 |     3.61 |      0.2 |     1.000 |
| `workers`     | `NUM_WORKERS=2`, `pin_memory`, `persistent_workers`         |      913 (1.07×) |      11.0 |      1640 (0.85×) |     6.95 |    15.45 |      0.4 |     1.000 |
| `batch`       | `BATCH_SIZE=128`, `INFER_BATCH=128`                         |     2191 (2.57×) |       4.6 |      2022 (1.04×) |    15.20 |    24.36 |      0.6 |     1.000 |
| `amp`         | Bật `autocast(fp16)` + `GradScaler` _(không giúp ích)_      |     2105 (2.47×) |       4.7 |      1793 (0.92×) |    17.14 |    27.26 |      0.5 |     1.000 |
| `gpu_preproc` | Đẩy `uint8` lên GPU, `F.interpolate` + normalize theo batch | **4190 (4.91×)** |   **2.4** | **14904 (7.68×)** |     6.22 |    10.18 | **0.25** | **0.997** |

## 2. Phân tích từng lượt tối ưu

1. **`workers` (`NUM_WORKERS=2`, `pin_memory=True`, `persistent_workers=True`):**
   - **Nút thắt nhắm tới:** `waiting for data = 5.7 ms/step` ở baseline.
   - **Kết quả & giải thích:** Train tăng nhẹ (`854 → 913 img/s`) nhờ prefetch song song. Tuy nhiên Infer lại **giảm** (`1940 → 1640 img/s`, `p95` tăng lên `15.45 ms`, `cold` tăng `0.4s`) vì với `INFER_BATCH=16` quá nhỏ, chi phí IPC/pickle gửi từng batch 16 ảnh giữa 2 worker process trên 2 vCPU lớn hơn lợi ích prefetch.

2. **`batch` (`BATCH_SIZE=128`, `INFER_BATCH=128`):**
   - **Nút thắt nhắm tới:** Batch size 16 tạo ra 625 step/epoch, gây overhead Python loop, DataLoader IPC và CUDA kernel launch.
   - **Kết quả & giải thích:** Giảm số step đi 8× (còn ~79 step/epoch), train nhảy vọt lên `2191 img/s` (**2.57×**). Infer tăng nhẹ lên `2022 img/s` nhưng `p95` batch latency tăng lên `24.36 ms` do mỗi batch xử lý 128 ảnh thay vì 16 ảnh (đánh đổi throughput vs latency).

3. **`amp` (`torch.amp.autocast("cuda", float16)` + `GradScaler`) — Thay đổi KHÔNG giúp ích:**
   - **Kỳ vọng:** Tận dụng Tensor Core FP16 trên Tesla T4.
   - **Thực tế & giải thích:** Cả train (`2105 img/s`) và infer (`1793 img/s`) đều **chậm hơn nhẹ** so với `batch` FP32. Nguyên nhân là với ResNet-18 và ảnh `64×64` trên máy chỉ có 2 vCPU, pipeline vẫn đang bị **CPU preprocessing-bound** (`Image.fromarray().resize()` + `ToTensor()` từng ảnh một trên CPU). Khi GPU đang đói dữ liệu, thêm `autocast` và `GradScaler` chỉ tăng overhead cast/Python.

4. **`gpu_preproc` (Chuyển resize & normalize lên GPU) — Lượt tốt nhất:**
   - **Nút thắt nhắm tới:** Nút thắt CPU preprocessing trong `ParcelImages.__getitem__`.
   - **Kết quả & giải thích:** `DataLoader` chỉ trả tensor `uint8` gốc (`32×32×3`), đẩy lên GPU với `non_blocking=True` rồi mới ép `float/255`, `F.interpolate(..., 64×64)` và normalize cả batch 128 ảnh song song trên GPU. Nhờ gỡ bỏ nút thắt CPU, cả GPU và AMP cùng phát huy hiệu quả: train đạt **4190 img/s (4.91×)**, infer đạt **14904 img/s (7.68×)**, `p95 = 10.18 ms`, `cold = 0.248s`, và `agreement = 0.997` (đạt ngưỡng `≥ 0.98`).

## 3. Số liệu xuất sang S2 & S3 (`results/s1.json`)

- `X_gpu_img_s`: **14,904.4 img/s**
- `p95_ms`: **10.18 ms** (batch 128)
- `T_cold_s`: **0.248 s**

# Parcel Classification at Sorting Station (LogiX-VN)

Các giả định vận hành và phép tính cho hai tầng được ghi trong [design.yaml](design.yaml).

## 1. Ứng dụng và tải

Camera gửi ảnh crop của kiện kèm mã kiện, mã camera và mã khung hình. Gateway kiểm tra dữ liệu và gom ảnh, ResNet-18 dự đoán nhãn, rồi bộ điều khiển băng chuyền dùng nhãn để chọn tuyến. Bộ điều khiển chấp nhận một quyết định cho mỗi mã kiện. Kiện thiếu kết quả đúng hạn được chuyển sang làn kiểm tra thủ công.

Giả định mở rộng từ 1 lên 100 trạm. Mỗi trạm có 2 camera, mỗi camera có thể gửi tối đa 60 ảnh crop/s khi có kiện. Mỗi request chứa một ảnh, nên tải đỉnh là **12.000 request/s**. Giả định mức trung bình là **4.000 request/s**, với khoảng trống giữa các kiện và giữa các ca, cho tỷ lệ đỉnh/trung bình **3×**. SLO đề xuất là **p95 từ lúc chụp đến khi bộ điều khiển nhận tuyến ≤ 100 ms**. Dùng thời điểm kiện đi qua điểm chuyển hướng để kiểm chứng ngân sách này tại kho. Theo dõi riêng tỷ lệ kiện được chuyển sang làn thủ công.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

- **CPU và I/O.** Gateway kiểm tra kích thước ảnh, mã kiện và loại request lặp. Camera crop ảnh ở biên. Payload RGB 32 × 32 của S1 tương đương khoảng 36,9 MB/s ở đỉnh, trước overhead giao thức. Theo dõi CPU gateway, băng thông và thời gian ghi/đọc hàng đợi để xác định tầng nghẽn khi chạy thử.
- **Đường suy luận.** S1 trên Tesla T4 đạt **14.904,4 ảnh/s**, **p95 mỗi batch 10,18 ms** và **cold start 0,25 s** với batch 128. Sau khi chuyển tiền xử lý lên thiết bị, throughput tăng từ 1.793,5 lên 14.904,4 ảnh/s so với lần chạy AMP liền trước. Số p95 này đo một batch trong benchmark, còn SLO của trạm bao gồm mạng, hàng đợi và bộ điều khiển. [Kết quả S1](../../results/s1.json) · [Benchmark AMP](../../results/s1/bench_amp.json)
- **Chờ hàng đợi.** Trên cùng trace mô phỏng S2, policy theo hàng đợi giảm p95 wait từ **229,0 s** (CPU) xuống **3,0 s**, dùng **755 worker-giây** so với 315 worker-giây. Kết quả cho thấy lợi ích của phản ứng theo backlog và chi phí tăng thêm. Mốc 3,0 s thuộc mô phỏng S2. Độ trễ ở trạm cần được đo lại bằng tải ảnh và ngân sách 100 ms. [Kết quả S2](../../results/s2.json)

## 3. Sizing

Cả hai tầng nhận toàn bộ tải. Dùng `replicas_peak = ceil(λ / (X × ρ))` với `ρ = 0,70`. Định luật Little dùng thời gian **trung bình** giả định của mỗi tầng để tính `L = λ × W`.

| Tầng | X mỗi replica | Replica tối thiểu / đỉnh | W trung bình | L tại đỉnh |
|---|---:|---:|---:|---:|
| Gateway CPU | 4.000 request/s | 2 / 5 | 5 ms | 60 |
| Suy luận GPU | 10.000 ảnh/s | 1 / 2 | 30 ms | 360 |

4.000 request/s cho gateway là giả định cho kiểm tra payload nhẹ. Mức 10.000 ảnh/s cho GPU bằng khoảng 67% throughput S1 để dự trù batch không đầy và overhead phục vụ. Tại đỉnh, gateway cần `ceil(12000 / 2800) = 5` và suy luận cần `ceil(12000 / 7000) = 2`. Ở mức trung bình 4.000 request/s, cùng công thức cho 2 gateway và 1 GPU. Kiểm chứng lại `X` và `W` bằng tải ảnh thật, kể cả batch nhỏ.

Trong 0,248 s cold start của model, khoảng **2.978 ảnh** tới ở tải đỉnh. Nếu đã có một T4 ấm phục vụ ở mức kế hoạch 7.000 ảnh/s, phần đến vượt công suất trong thời gian đó vẫn khoảng **1.241 ảnh**. Với cold start gateway giả định 1 s, lượng đến trong lúc một replica khởi động là 12.000 request. Làm nóng replica trước giờ cao điểm và giới hạn tuổi mục trong hàng đợi để giữ deadline. Khi vận hành, dùng thời gian từ lúc yêu cầu pod đến lúc pod Ready để tính khoảng làm nóng, gồm cả scheduling và tải image.

## 4. Kiến trúc (vẽ đi)

```mermaid
flowchart LR
    C["Camera tại trạm"] --> G["Gateway CPU"]
    G --> Q["Hàng đợi ảnh chung có deadline"]
    Q --> B["Dispatcher gom batch"]
    B --> S["Service nội bộ"]
    S --> I["Pod suy luận Tesla T4"]
    I --> B --> G
    G --> R["Bộ điều khiển tuyến"]
    Q --> A["Autoscaler theo độ sâu hàng đợi"]
    A --> I
    G --> M["Làn kiểm tra thủ công"]
```

Gateway và worker suy luận là hai Deployment. Gateway scale theo CPU vì kiểm tra và đóng gói request tiêu tốn CPU. Dispatcher thuộc tầng gateway và gom tối đa 128 ảnh, với thời gian gom tối đa 12 ms để batch nhỏ đi tiếp khi tải thấp. Hàng đợi đặt trước suy luận, có deadline theo thời điểm camera chụp và giới hạn số mục. Khi hàng đợi đầy hoặc xử lý dự kiến quá hạn, gateway trả trạng thái quá tải để trạm dùng làn thủ công.

Worker GPU scale theo độ sâu hàng đợi, với 1–2 replica trong kịch bản này. Theo dõi tuổi mục cũ nhất để cảnh báo ngay cả khi số mục thấp. Policy S2 là điểm xuất phát cho controller, bao gồm cửa sổ giữ replica trước khi giảm. Mức CPU của pod GPU có thể thấp trong lúc ảnh vẫn xếp hàng chờ suy luận. Với đợt tăng đột ngột lên 36.000 ảnh/s, sizing cần 6 GPU theo cùng công thức. Với giới hạn 2 GPU, ưu tiên deadline và chuyển phần vượt công suất sang làn thủ công.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

Mỗi pod dùng riêng **1 Tesla T4**, cùng loại GPU với benchmark S1. Cần 1 T4 ở mức tối thiểu và 2 T4 vào cao điểm. Dành GPU riêng để giảm tranh chấp bộ nhớ và dao động p95. Chừa thêm 1 slot T4 trong lúc rolling update để pod mới có thể warm-up trước khi pod cũ rời Service.

Nếu hạ tầng dùng chung với nhóm huấn luyện, dành pool phục vụ cho 2 slot và 1 slot rollout. Các job huấn luyện dùng pool riêng với quota GPU theo team trong Kueue ClusterQueue. [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [Kueue ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)

## 6. Manifest (đặt trong manifests/)

- Deployment khởi chạy 1 replica, giới hạn `nvidia.com/gpu: 1` mỗi pod và chọn node có nhãn `accelerator=nvidia-tesla-t4`. Cluster cần NVIDIA device plugin. Image mẫu cần được thay bằng image chứa model, lắng nghe cổng 8080 và trả thành công ở `/readyz` sau khi tải weights và hoàn tất CUDA warm-up. [deployment.yaml](manifests/deployment.yaml) · [Kubernetes readiness probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/)
- Service ClusterIP đưa các batch từ dispatcher đến pod đã Ready. Hai manifest mô tả tầng suy luận. Gateway, hàng đợi và controller autoscale theo độ sâu là các thành phần dự kiến của thiết kế. [service.yaml](manifests/service.yaml)

## 7. Khi nó hỏng

| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Nhiều làn cùng tăng tốc | Tuổi mục cũ nhất tăng, tỷ lệ quá hạn tăng theo trạm | Đưa GPU thứ hai vào phục vụ và chuyển kiện có nguy cơ trễ sang làn thủ công. |
| Pod chờ T4, lỗi CUDA OOM hoặc warm-up hỏng | Pod Pending, bộ đếm CUDA OOM, `/readyz` lỗi | Giữ pod lỗi ngoài Service. Với OOM, giảm batch và kiểm tra lại throughput. Chuyển tải dư sang làn thủ công. |
| Camera lệch góc hoặc thiếu sáng | Ảnh kém nét và tỷ lệ nhãn dưới ngưỡng tin cậy tăng ở một camera | Chuyển kiện từ camera đó sang làn thủ công, hiệu chỉnh camera và đối chiếu lại trên ảnh mẫu. |
| Camera gửi lại khung hình | Bộ đếm trùng tổ hợp `parcel_id / camera_id / frame_id` tăng | Trả kết quả đã lưu cho request lặp. Dùng mã kiện làm khóa khi ghi quyết định định tuyến. |

## 8. Chi phí và một phương án rẻ hơn

Đơn giá giả định là **0,35 USD/GPU-giờ**. Mức tối thiểu là **24 GPU-giờ/ngày** (8,40 USD) và giữ hai GPU cả ngày là **48 GPU-giờ/ngày** (16,80 USD). Nếu hai GPU chạy trong 4 giờ cao điểm và một GPU chạy trong 20 giờ còn lại, chi phí là **28 GPU-giờ/ngày**, tương đương **9,80 USD**. Với 12.000 request/s trong 4 giờ và 2.400 request/s trong 20 giờ, tổng là 345,6 triệu request/ngày. Chi phí GPU phục vụ là khoảng **0,00002836 USD/1.000 request**. Phép tính dùng thời gian GPU phân bổ cho replica và chưa tính CPU, mạng, lưu trữ hoặc slot dự phòng phải trả riêng.

Phương án rẻ hơn là chọn khung hình rõ nhất cho mỗi kiện ở trạm trước khi gửi. Muốn dùng một T4 ở đỉnh theo mức kế hoạch 7.000 ảnh/s, cần giảm ít nhất 41,7% ảnh gửi đi. Giả sử giảm 50%, tải đỉnh còn 6.000 ảnh/s và chi phí còn 24 GPU-giờ/ngày, tiết kiệm 1,40 USD/ngày trong kịch bản trên. Đổi lại, ít góc nhìn hơn có thể làm giảm độ chính xác với kiện bị che khuất. So sánh tỷ lệ phân loại đúng và số kiện phải chuyển thủ công trên ảnh thực tế trước khi dùng phương án này.

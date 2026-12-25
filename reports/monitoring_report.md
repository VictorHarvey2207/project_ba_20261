# Báo cáo giám sát mô hình (Module 7)

Số liệu lấy từ `reports/monitoring/summary.json`, `performance.csv` và `rolling.csv`, mô hình 1.0.0.

## 1. Cách làm

- Replay 352 lượt dự đoán qua API từ 212 căn giữ riêng. Đây là mô phỏng trên dữ liệu lịch sử, không phải giao dịch mới.
- `normal_1`, `normal_2`: 212 căn chia theo thời gian. `shift_1`, `shift_2`: 140 căn lớn nhất trong số đó, dùng lại để tạo kịch bản lệch dữ liệu.
- Giá thật được đưa vào sau khi đã lưu dự đoán, theo các đợt mô phỏng mỗi ngày (ngày trong biểu đồ là giả lập).
- Độ lệch dữ liệu đo bằng PSI so với tập huấn luyện. Sai số đo bằng MAE, RMSE, MAPE và độ phủ của khoảng giá.

## 2. Điều kiện xem xét huấn luyện lại

- PSI từ 0,25 trên đặc trưng chính trong hai đợt liên tiếp.
- MAE hoặc RMSE cao hơn mức tham chiếu 20% (tham chiếu: MAE 16.778, RMSE 23.417 USD).
- Độ phủ khoảng giá dưới 85%, hoặc tỷ lệ yêu cầu không hợp lệ trên 5%.

Chi tiết ở `docs/retraining_policy.md`.

## 3. Kết quả theo đợt

| Đợt | Số căn | MAE (USD) | RMSE (USD) | MAPE | Độ phủ | Trạng thái |
|---|---|---|---|---|---|---|
| normal_1 | 106 | 16.788 | 26.848 | 10,75% | 95,3% | ok |
| normal_2 | 106 | 16.433 | 25.459 | 10,00% | 90,6% | ok |
| shift_1 | 70 | 19.143 | 30.604 | 9,57% | 94,3% | review_retraining |
| shift_2 | 70 | 19.845 | 29.817 | 9,34% | 87,1% | review_retraining |

Hai đợt `shift` có PSI của `GrLivArea` khoảng 0,77 và 0,79.

50 nhãn về gần nhất: MAE 20.085, RMSE 30.626 USD, độ phủ 86%. RMSE vượt ngưỡng 28.101 USD.

## 4. Nhận xét

- Cảnh báo lệch dữ liệu bật đúng với kịch bản đã tạo: nhà trong hai đợt `shift` lớn hơn hẳn dữ liệu huấn luyện.
- RMSE của hai đợt `shift` vượt ngưỡng, nhưng MAPE không tăng. Nhà lớn thường đắt hơn nên sai số tính bằng USD lớn hơn; chưa đủ để kết luận mô hình kém đi.
- RMSE trên cửa sổ 50 nhãn dao động mạnh, có lúc vượt ngưỡng cả ở giai đoạn `normal`. Cần đối chiếu với kết quả theo đợt.

**Đề xuất:** xem lại mô hình khi có dữ liệu mới thật, chưa tự động huấn luyện lại từ kết quả mô phỏng này.

## 5. Hạn chế

- Không có giao dịch mới; thời điểm nhận giá là giả lập.
- Các đợt `shift` dùng lại căn của các đợt `normal`, không phải bằng chứng độc lập.
- Trang Monitoring hiển thị báo cáo đã lưu, không tự cập nhật theo lượt dự đoán mới.
- Gói hosting miễn phí có thể mất log khi khởi động lại.

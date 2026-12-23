# T029 — Lựa chọn mô hình

So sánh tám cấu hình dự đoán trên cùng năm fold của 874 dòng development train, seed 42. Imputation, mã hóa, scale và lựa chọn biến nằm trong từng fold. Chọn theo RMSE trung bình, sau đó MAE và tên khi bằng nhau. Các dự đoán được chặn dưới tại 0 trước khi tính metric.

| Cấu hình | RMSE CV trung bình (USD) | MAE CV trung bình (USD) |
|---|---:|---:|
| XGBoost | 30.696 | 18.041 |
| Random Forest | 34.827 | 19.977 |
| Ridge alpha 1 | 40.958 | 21.618 |
| Baseline median | 82.541 | 55.643 |

Các cấu hình còn lại và độ lệch chuẩn có trong [bảng so sánh](../reports/model_comparison.csv). XGBoost được chọn và fit lại trên 874 dòng train, sau đó commit lựa chọn `66c526c20d87023bf369f5fe0dbe150d3d7cc038` trước calibration và test.

Ablation A/B/C được thực hiện sau lần đánh giá test để mô tả đóng góp của các nhóm đầu vào. Trên cùng CV, RMSE của A chỉ dùng thuộc tính gốc là 29.907 USD, B thêm synthetic là 30.526 USD và C thêm engineered là 30.696 USD. Đây là kết quả thăm dò được thực hiện sau đánh giá test, không dùng để thay mô hình đã chọn hoặc điều chỉnh kết quả test. Không diễn giải synthetic theo quan hệ nhân quả. [Bảng ablation](../reports/ablation.csv).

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

## Đánh giá thiết kế thí nghiệm

- Cùng split và cùng năm fold cho mọi cấu hình giúp so sánh công bằng. Fold huấn luyện có 699 hoặc 700 dòng. Fold validation có 175 hoặc 174 dòng. Median imputation và one-hot được fit trong fold. Nhóm tuyến tính scale và lọc biến dư thừa. Hai mô hình cây giữ biến đầu vào, tắt scale và tắt loại biến theo VIF.
- Nhóm dùng 21 trường đầu vào theo schema của Module 4 và tạo thêm 9 đặc trưng. Mô hình XGBoost đã fit nhận 58 cột sau biến đổi. [Schema và đơn vị](feature_dictionary.md) · [Metadata](../models/model_metadata.json).
- XGBoost có RMSE CV **30.696 ± 3.953 USD** trong các cấu hình đã thử. Số cấu hình của Random Forest và XGBoost còn hẹp, mỗi họ thử một cấu hình. Mức RMSE đạt trên test thấp hơn CV và chỉ mô tả 187 giao dịch giữ lại.
- Ablation train-only cho thấy A dùng thuộc tính gốc có RMSE thấp hơn C có synthetic và engineered khoảng **789 USD**. Ưu thế này chưa đủ để kết luận tác động thật vì chênh lệch nhỏ hơn độ biến động qua các fold. Thí nghiệm hoàn tất sau khi khóa và đánh giá mô hình. Nếu nhóm chọn cấu hình khác từ thông tin này, cần đánh giá lại bằng một tập độc lập phù hợp.
- Kết quả phản ánh nhà ở Ames trong giai đoạn dữ liệu lịch sử. Năm và tháng bán là proxy cho mốc tham chiếu. Khoảng cách, thông tin cải tạo bổ sung và lãi suất là kịch bản giả lập. CV trộn giao dịch theo fold và không kiểm chứng hiệu năng tương lai. Replay được giữ riêng cho kiểm tra dịch chuyển. Nhãn giữ lại từng có thể truy cập công khai và chưa được dùng để chọn hoặc chỉnh mô hình theo quy ước T012 của nhóm.

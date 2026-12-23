# T033 — Model card v1.0.0

Mô hình XGBoost dự đoán giá bán lịch sử nhà ở Ames bằng USD. Pipeline gồm biến đổi đặc trưng, điền thiếu, mã hóa và mô hình. Dữ liệu train 874 dòng, split v1.0.0 và seed 42. Schema là Module 4 v1.0, xem [từ điển đặc trưng](feature_dictionary.md). Tháng bán là proxy lịch sử, không phải thời điểm listing thực.

Lựa chọn được khóa tại commit `66c526c20d87023bf369f5fe0dbe150d3d7cc038`. File mô hình [model_pipeline.joblib](../models/model_pipeline.joblib) có SHA-256 `19ee470ecd2ab5272719b7686f2236cb5d02b525f978873388936df0468ffa61`. Chỉ load joblib từ nguồn tin cậy. Phiên bản thư viện và hash dữ liệu trong [metadata](../models/model_metadata.json).

Calibration dùng 187 dòng riêng. Split conformal với alpha 0,1, k=170 và q=43.202,125 USD. Giá dự đoán phải chặn dưới bằng 0. Khoảng giá tính từ `max(0, prediction-q)` đến `prediction+q`. Mục tiêu 90% là coverage biên theo giả định exchangeability, không phải xác suất riêng của từng căn nhà. [Thông tin calibration](../models/interval_calibration.json).

Trên 187 dòng test đã khóa, MAE 16.777,63 USD, RMSE 23.417,19 USD, MAPE 9,13%, R² 0,8995, 81,28% dự đoán trong ±15% và coverage 93,58%. Kết quả là đánh giá lịch sử trên mẫu giữ lại, không bảo đảm kết quả cho thời điểm hoặc thị trường khác. Dữ liệu synthetic chỉ là kịch bản, không chứng minh tác động nhân quả. [Báo cáo test](../reports/final_evaluation.md).

Ablation được chạy sau test để mô tả, không làm thay đổi mô hình đã khóa. Ghi chú rủi ro theo T012: nhãn giữ lại từng có thể truy cập trên repo; nhóm không sử dụng chúng để lựa chọn hay điều chỉnh mô hình.

Nhóm giá dự đoán cao nhất có MAE 32.137 USD trên 37 quan sát. Coverage 93,58% đi cùng độ rộng khoảng trung bình 86.404 USD. Xem [chẩn đoán residual và phân khúc giá](../reports/final_evaluation.md#chẩn-đoán-residual-và-so-sánh-baseline).
